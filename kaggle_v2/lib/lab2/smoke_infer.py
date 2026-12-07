"""G-00 inference smoke (one GPU): G0 batching parity and throughput. Every stage writes its result before the next starts."""
import gc
import json
import os
import sys
import time
import traceback

from .generate import code_messages, extract_code, generate, load_model
from .train import load_jsonl
from .verifier import Verifier


def main(cfg):
    import torch
    out, R = cfg["out"], {}
    os.makedirs(out, exist_ok=True)
    dev = load_jsonl(cfg["dev_file"])
    by = {t["id"]: t for t in dev}
    req = [{"id": t["id"], "messages": code_messages(t)} for t in dev]
    ver = Verifier(workers=2)
    t_start = time.time()

    def save():
        R["elapsed_min"] = round((time.time() - t_start) / 60, 2)
        json.dump(R, open(f"{out}/smoke_infer.json", "w"), indent=1)

    def stage(name, fn):
        t = time.time()
        try:
            R[name] = fn()
        except Exception as e:
            R[name] = {"error": f"{type(e).__name__}: {e}"[:500]}
            traceback.print_exc()
            torch.cuda.empty_cache()
        R[name]["stage_min"] = round((time.time() - t) / 60, 2)
        print(name, json.dumps(R[name])[:1200], flush=True)
        save()

    def passes(rows):
        r = ver.verify_many([(by[x["id"]], extract_code(x["answer"], by[x["id"]]["entry_point"])) for x in rows])
        return [x["passed"] for x in r]

    t = time.time()
    model, tok = load_model(cfg["m2b"])
    R["load_2b_s"] = round(time.time() - t, 1)
    prompts = req[:50]
    texts = {}

    def parity():
        kw = dict(enable_thinking=False, greedy=True, max_new_tokens=256, log_every=0)
        res = {}
        for name, k in (("single", dict(max_rows=1)), ("single_again", dict(max_rows=1)), ("padded16", dict(max_rows=16)),
                        ("padded8", dict(max_rows=8)), ("equal_length16", dict(max_rows=16, batch_mode="equal_length"))):
            if name == "single_again":
                rows, st = generate(model, tok, prompts[:15], **kw, **k)
            else:
                rows, st = generate(model, tok, prompts, **kw, **k)
            texts[name] = {r["id"]: r for r in rows}
            p = passes(rows)
            res[name] = {"passed": sum(p), "n": len(p), "tok_per_s": round(st["tokens_per_s"], 1)}
            if name != "single":
                same = [texts["single"][i]["text"] == r["text"] for i, r in texts[name].items()]
                ps = {r["id"]: v for r, v in zip(rows, p)}
                res[name].update(identical_text=sum(same), of=len(same),
                                 same_pass=sum(ps[i] == base_pass[i] for i in ps))
                diff = [i for i, r in texts[name].items() if texts["single"][i]["text"] != r["text"]]
                res[name]["first_diff_char"] = sorted(next((j for j, (a, b) in enumerate(zip(texts["single"][i]["text"], texts[name][i]["text"]))
                                                            if a != b), -1) for i in diff)[:20]
            else:
                base_pass = {r["id"]: v for r, v in zip(rows, p)}
        # Same prompt replicated: a batch with no padding at all, so any difference is numeric noise of batching itself.
        n_same = 0
        for r in prompts[:15]:
            rows, _ = generate(model, tok, [{"id": r["id"] + f"_{j}", "messages": r["messages"]} for j in range(8)], **kw, max_rows=8)
            n_same += rows[0]["text"] == texts["single"][r["id"]]["text"]
        res["replicated_no_padding"] = {"identical_text": n_same, "of": 15}
        # First-token logit error caused by padding, independent of greedy divergence.
        errs = []
        for r in prompts[:10]:
            s = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok(s, add_special_tokens=False).input_ids
            with torch.inference_mode():
                a = model(input_ids=torch.tensor([ids], device="cuda:0")).logits[0, -1].float()
                for pad in (8, 64):
                    b = model(input_ids=torch.tensor([[tok.pad_token_id] * pad + ids], device="cuda:0"),
                              attention_mask=torch.tensor([[0] * pad + [1] * len(ids)], device="cuda:0")).logits[0, -1].float()
                    errs.append([pad, (a - b).abs().max().item(), bool(a.argmax() == b.argmax())])
        res["first_token_padding"] = {str(p): {"max_abs_logit_diff": round(max(e[1] for e in errs if e[0] == p), 3),
                                               "same_argmax": sum(e[2] for e in errs if e[0] == p), "of": 10} for p in (8, 64)}
        return res
    stage("parity", parity)

    def throughput(n, k, **g):
        def f():
            torch.cuda.reset_peak_memory_stats()
            rows, st = generate(model, tok, req[50:50 + k], n=n, log_every=0, **g)
            tv = time.time()
            p = passes(rows)
            keep = ("seconds_per_sample", "tokens_per_s", "mean_tokens", "truncated_rate", "loop_rate", "think_unclosed_rate", "n_rows", "max_new_tokens", "max_rows")
            return {**{x: st[x] for x in keep}, "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30, "pass_rate_smoke": sum(p) / len(p),
                    "verify_s_per_sample": (time.time() - tv) / len(p)}
        return f
    for mr in (32, 64, 96):
        stage(f"2b_nothink_rows{mr}", throughput(8, 24, enable_thinking=False, max_rows=mr))
    stage("2b_nothink_equal_length64", throughput(8, 24, enable_thinking=False, max_rows=64, batch_mode="equal_length"))
    stage("2b_think_rows16", throughput(2, 16, enable_thinking=True, max_rows=16))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    t = time.time()
    model, tok = load_model(cfg["m4b"])
    R["load_4b_s"] = round(time.time() - t, 1)
    stage("4b_nothink_rows32", throughput(4, 16, enable_thinking=False, max_rows=32))
    stage("4b_think_rows8", throughput(1, 16, enable_thinking=True, max_rows=8))
    save()


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])))
