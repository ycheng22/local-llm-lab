"""
Generation jobs, one process per GPU, same row format for both engines (scored later by a CPU notebook):
    python -m lab2.gen_job config.json
config: {"engine": "hf"|"vllm", "model": dir, "out": dir, "deadline": unix time, "delete_model_after", "delete_also",
         "jobs": [{"name", "req_file" (jsonl: id, messages), "think", "n", "greedy", "cap", "max_rows"}]}
"""
import hashlib
import json
import os
import sys
import time

from .generate import SAMPLING, TOKEN_CAP, final_answer, is_looping, render

CHUNK = 100


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def request_seed(rid, seed=1234):
    return int.from_bytes(hashlib.sha256(json.dumps([seed, str(rid)]).encode()).digest()[:4], "big") >> 1


def vllm_setup(cfg):
    from vllm import LLM, SamplingParams
    llm = LLM(model=cfg["model"], dtype="half", max_model_len=6144, gpu_memory_utilization=0.85, enforce_eager=True,
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()

    def gen(reqs, think, n, greedy, cap, max_rows):
        texts = [render(tok, r["messages"], enable_thinking=think) for r in reqs]
        kw = {"temperature": 0.0} if greedy else dict(SAMPLING)
        sp = [SamplingParams(n=n, max_tokens=cap, seed=request_seed(r["id"]), skip_special_tokens=True, **kw) for r in reqs]
        rows = []
        for r, o in zip(reqs, llm.generate(texts, sp, use_tqdm=False)):
            for k, c in enumerate(o.outputs):
                ids = list(c.token_ids)
                ans, closed = final_answer(c.text, enable_thinking=think)
                cut = c.finish_reason != "stop"
                rows.append({"id": r["id"], "sample": k, "text": c.text, "answer": ans, "enable_thinking": think, "n_prompt": len(o.prompt_token_ids),
                             "n_tokens": len(ids), "truncated": cut, "looping": cut and is_looping(ids), "think_closed": closed})
        return rows
    return gen


def hf_setup(cfg):
    import torch

    from .generate import generate, load_model
    model, tok = load_model(cfg["model"], adapter=cfg.get("adapter"))

    def gen(reqs, think, n, greedy, cap, max_rows):
        rows, _ = generate(model, tok, reqs, enable_thinking=think, n=n, greedy=greedy, max_new_tokens=cap, max_rows=max_rows, log_every=0)
        gen.peak = torch.cuda.max_memory_allocated() / 2**30
        return rows
    return gen


def main(cfg):
    os.makedirs(cfg["out"], exist_ok=True)
    t0 = time.time()
    gen = (vllm_setup if cfg["engine"] == "vllm" else hf_setup)(cfg)
    load_s = time.time() - t0
    print(f"[job] loaded in {load_s:.0f} s", flush=True)
    for j in cfg["jobs"]:
        reqs, t, rows, skipped = load_jsonl(j["req_file"]), time.time(), [], []
        cap = j.get("cap") or TOKEN_CAP[j["think"]]
        with open(f"{cfg['out']}/{j['name']}.jsonl", "w", encoding="utf-8") as f:
            for i in range(0, len(reqs), CHUNK):
                part = reqs[i:i + CHUNK]
                if time.time() > cfg["deadline"]:
                    skipped += [r["id"] for r in part]
                    continue
                rs = gen(part, j["think"], j["n"], j.get("greedy", False), cap, j.get("max_rows", 64))
                f.writelines(json.dumps(r) + "\n" for r in rs)
                f.flush()
                rows += rs
                print(f"[job {j['name']}] {i + len(part)}/{len(reqs)} requests, {(time.time() - t) / 60:.1f} min", flush=True)
        m, dt = max(len(rows), 1), time.time() - t
        st = {"job": j, "engine": cfg["engine"], "model": cfg["model"], "cap": cap, "sampling": "greedy" if j.get("greedy") else SAMPLING,
              "seed": 1234, "load_s": load_s, "n_rows": len(rows), "unfinished": skipped, "seconds": dt, "seconds_per_sample": dt / m,
              "mean_tokens": sum(r["n_tokens"] for r in rows) / m, "tokens_per_s": sum(r["n_tokens"] for r in rows) / dt,
              "truncated_rate": sum(r["truncated"] for r in rows) / m, "loop_rate": sum(r["looping"] for r in rows) / m,
              "think_unclosed_rate": sum(not r["think_closed"] for r in rows) / m, "peak_vram_gb_hf": getattr(gen, "peak", None)}
        st["adapter"] = cfg.get("adapter")
        json.dump(st, open(f"{cfg['out']}/{j['name']}.stats.json", "w"), indent=1)
        print("[job done]", json.dumps({k: v for k, v in st.items() if k not in ("job", "unfinished")}), flush=True)
    if cfg.get("delete_model_after"):
        import shutil
        for p in [cfg["model"], *cfg.get("delete_also", [])]:      # delete_also: intermediate merges (C1's D1 base)
            assert p.startswith("/tmp/merged/"), p
            shutil.rmtree(p)


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])))
