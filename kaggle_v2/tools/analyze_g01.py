"""G-01 analysis: python analyze_g01.py <gen output dir> <score output dir> -> reports/g01.json. Applies the vLLM rule (PLAN 12) and gate G1."""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

K = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(K / "lib"))
from lab2.stats import load_scores, paired, pass_at_k  # noqa: E402

gen, sco = Path(sys.argv[1]), Path(sys.argv[2]) / "scores"
rows = {p.stem: [json.loads(x) for x in open(p, encoding="utf-8")] for p in sorted(sco.glob("*.jsonl"))}
S = {n: load_scores(sco / f"{n}.jsonl") for n in rows}
sub = set(S["vllm_2b_think"])
assert len(sub) == 120 and sub == set(S["hf_2b_think"]) == set(S["vllm_4b_think"])
on_sub = lambda n: {t: v for t, v in S[n].items() if t in sub}
src = {}
for x in open(K / "data/code_dev.jsonl", encoding="utf-8"):
    x = json.loads(x); src[x["id"]] = x.get("source") or x["id"].split("/")[0]
out = {"runs": {}, "comparisons": {}}
for n, r in rows.items():
    st = json.load(open(gen / "gen" / f"{n}.stats.json"))
    d = {"n_tasks": len(S[n]), "n_rows": len(r), **{f"pass@{k}": pass_at_k(S[n], k) for k in (1, 2, 4, 8)}}
    if "2b_think" not in n and "4b_think" not in n and "nothink" in n:
        d["sub120_pass@1"] = pass_at_k(on_sub(n), 1); d["sub120_pass@4"] = pass_at_k(on_sub(n), 4)
        for s in sorted(set(src.values())):
            d[f"pass@1_{s}"] = pass_at_k({t: v for t, v in S[n].items() if src[t] == s}, 1)
    d.update({k: st[k] for k in ("seconds_per_sample", "mean_tokens", "truncated_rate", "loop_rate", "think_unclosed_rate", "load_s", "seconds")})
    if "status" in r[0]:
        d["status"] = dict(Counter(x["status"] for x in r).most_common())
    if "no_answer_line" in r[0]:
        d["no_answer_line"] = sum(x["no_answer_line"] for x in r) / len(r)
    d["pass_rate_if_not_truncated"] = sum(x["passed"] for x in r if not x["truncated"]) / max(1, sum(not x["truncated"] for x in r))
    out["runs"][n] = d
C = out["comparisons"]
C["engine_nothink (vllm - hf)"] = paired(S["hf_2b_nothink"], S["vllm_2b_nothink"])
C["engine_think (vllm - hf)"] = paired(S["hf_2b_think"], S["vllm_2b_think"])
a, b = C["engine_nothink (vllm - hf)"], C["engine_think (vllm - hf)"]
inc0 = lambda c: c["ci95"][0] <= 0 <= c["ci95"][1]
out["vllm_accepted"] = bool(abs(a["diff"]) <= .03 and abs(b["diff"]) <= .08 and inc0(a) and inc0(b))
E = "vllm" if out["vllm_accepted"] else "hf"
if out["vllm_accepted"]:
    B = "vllm_2b_nothink"
    C["G1 4B nothink - 2B nothink (dev200)"] = paired(S[B], S["vllm_4b_nothink"])
    C["G1 4B think - 2B nothink (dev120)"] = paired(on_sub(B), S["vllm_4b_think"])
    C["2B think - 2B nothink (dev120)"] = paired(on_sub(B), S["vllm_2b_think"])
    C["4B think - 4B nothink (dev120)"] = paired(on_sub("vllm_4b_nothink"), S["vllm_4b_think"])
    C["F0 4B - 2B FinQA dev n=4"] = paired(S["vllm_2b_fin"], S["vllm_4b_fin"])
    C["F0 4B - 2B FinQA dev greedy"] = paired(S["vllm_2b_fin_greedy"], S["vllm_4b_fin_greedy"])
    g = lambda c: bool(C[c]["diff"] >= .08 and C[c]["ci95"][0] > 0)
    out["G1"] = {"nothink": g("G1 4B nothink - 2B nothink (dev200)"), "think": g("G1 4B think - 2B nothink (dev120)")}
out["summary"] = {k: v for k, v in json.load(open(gen / "summary.json")).items() if k in ("processes", "peak_vram_mb_nvidia_smi", "peak_ram_gb_system", "session_hours")}
(K / "reports").mkdir(exist_ok=True)
p = K / "reports/g01.json"
assert not p.exists(), f"{p} exists, artifacts are never overwritten"
json.dump(out, open(p, "w"), indent=1)
for n, d in out["runs"].items():
    print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
for n, c in C.items():
    print(n, {k: ([round(x, 4) for x in v] if isinstance(v, list) else round(v, 4)) for k, v in c.items()})
print("vLLM accepted:", out["vllm_accepted"], "| G1:", out.get("G1"), "| engine", E)
