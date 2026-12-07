"""Training sets from verified G-02 samples. Text only, nothing is executed.
    python build_sets.py <G-02 gen output dir> <G-02 score output dir>   -> kaggle_v2/train_sets/ (new, never overwritten)
Rules (PLAN section 12, fixed before verification): one answer per prompt, the verified and untruncated sample with the lowest index;
S1, S2 and D1 share exactly the same prompts; prompt + completion at most MAX_LEN tokens for all three."""
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
K = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(K / "lib"))
from transformers import AutoTokenizer  # noqa: E402

from lab2.fin import fin_messages  # noqa: E402
from lab2.generate import code_messages, render  # noqa: E402

MAX_LEN = 1024
gen, sco = Path(sys.argv[1]) / "gen", Path(sys.argv[2]) / "scores"
OUT = K / "train_sets"
assert not OUT.exists(), f"{OUT} exists, artifacts are never overwritten"
L = lambda p: [json.loads(x) for x in open(p, encoding="utf-8")]
tok = AutoTokenizer.from_pretrained(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c*"))[0])
code = {t["id"]: t for t in L(K / "data/code_train.jsonl")}
fint = {t["id"]: t for t in L(K / "data/fin_train.jsonl")}


def samples(*names):
    d = defaultdict(list)
    for n in names:
        g = {(r["id"], r["sample"]): r for r in L(gen / f"{n}.jsonl")}
        for s in L(sco / f"{n}.jsonl"):
            d[s["id"]].append({**g[(s["id"], s["sample"])], "passed": s["passed"], "passed_fn": s.get("passed_fn"), "status": s.get("status")})
    return {k: sorted(v, key=lambda r: r["sample"]) for k, v in d.items()}


def first(rows, ok):
    return next((r["answer"] for r in rows if not r["truncated"] and r["answer"] and r["passed"] == ok), None)


def n_tokens(msgs, completion):
    return len(tok(render(tok, msgs, enable_thinking=False), add_special_tokens=False).input_ids) + len(tok(completion, add_special_tokens=False).input_ids) + 1


S, T, TF = samples("s2b_code"), samples("t4b_code"), samples("t4b_fin_a", "t4b_fin_b")
assert set(S) <= set(code) and set(T) <= set(code) and set(TF) <= set(fint), "a sample is not from a training split"
assert all(len(v) == 8 for v in S.values()) and all(len(v) == 4 for v in T.values())
cover = {"reference": len(code), "self": sum(first(v, True) is not None for v in S.values()), "teacher": sum(first(v, True) is not None for v in T.values())}
arms = {"s1": [], "s2": [], "d1": []}
too_long = 0
for i in sorted(code):
    a = {"s1": f"```python\n{code[i]['reference'].strip()}\n```", "s2": first(S.get(i, []), True), "d1": first(T.get(i, []), True)}
    if not all(a.values()):
        continue
    m = code_messages(code[i])
    if any(n_tokens(m, c) > MAX_LEN for c in a.values()):
        too_long += 1
        continue
    for k, c in a.items():
        arms[k].append({"id": i, "messages": m, "completion": c})
p1 = []
for i in sorted(S):
    a, b, m = first(S[i], True), first(S[i], False), code_messages(code[i])
    if a and b and max(n_tokens(m, a), n_tokens(m, b)) <= MAX_LEN:
        p1.append({"id": i, "messages": m, "chosen": a, "rejected": b})
counts = {i: sum(r["passed"] for r in S[i]) for i in sorted(S)}
m1 = [code[i] for i in sorted(code) if 1 <= counts.get(i, 0) <= 7]
f2, f2_long = [], 0
for i in sorted(TF):
    c = first(TF[i], True)
    if c:
        if n_tokens(fin_messages(fint[i]), c) > 2048:
            f2_long += 1
        else:
            f2.append({"id": i, "messages": fin_messages(fint[i]), "completion": c})
OUT.mkdir()
info = {"max_len": MAX_LEN, "full_coverage": cover, "shared_prompts": len(arms["s1"]), "shared_too_long": too_long, "p1_pairs": len(p1), "m1_tasks": len(m1), "f2_rows": len(f2),
        "f2_too_long": f2_long, "base_pass_count_histogram": {k: sum(v == k for v in counts.values()) for k in range(9)}, "sha256": {},
        "mean_completion_tokens": {k: sum(len(tok(r["completion"], add_special_tokens=False).input_ids) for r in v) / max(1, len(v)) for k, v in arms.items()},
        "source_mix_shared": {s: sum(code[r["id"]]["source"] == s for r in arms["s1"]) for s in ("mbpp", "oci")}}
for n, rows in {**arms, "p1": p1, "m1_tasks": m1, "f2": f2}.items():
    p = OUT / f"{n}.jsonl"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    info["sha256"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
json.dump(counts, open(OUT / "base_pass_counts.json", "w"))
json.dump(info, open(OUT / "sets_info.json", "w"), indent=1)
json.dump({"title": "llm-lab-v2-train-sets", "id": "ycheng22/llm-lab-v2-train-sets", "licenses": [{"name": "other"}]}, open(OUT / "dataset-metadata.json", "w"), indent=1)
print(json.dumps({k: v for k, v in info.items() if k != "sha256"}, indent=1))
print("G3 (at least 600 shared prompts):", len(arms["s1"]) >= 600)
