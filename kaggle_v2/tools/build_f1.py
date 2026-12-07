"""F1 training set: FinQA rationales built from the gold programs, on the same prompts as f2.jsonl (so F1 and F2 differ only in who wrote
the answer). Each completion: the evidence sentences, each program step computed, then 'Answer: ...'. Every row must pass fin.score.
Writes train_sets/f1.jsonl and train_sets/f1_info.json (sets_info.json is left as it is).  Run from the repo root."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, "kaggle_v2/lib")
from lab2.fin import fin_messages, parse_number, score  # noqa: E402

ROOT = Path("kaggle_v2")
OUT, INFO = ROOT / "train_sets/f1.jsonl", ROOT / "train_sets/f1_info.json"
assert not OUT.exists(), f"{OUT} exists; never overwritten"
tasks = {t["id"]: t for t in map(json.loads, open(ROOT / "data/fin_train.jsonl", encoding="utf-8"))}
f2_ids = [json.loads(x)["id"] for x in open(ROOT / "train_sets/f2.jsonl", encoding="utf-8")]
SYM = {"add": "+", "subtract": "-", "multiply": "x", "divide": "/", "exp": "^"}
TAB = {"table_sum": ("sum", sum), "table_average": ("average", lambda v: sum(v) / len(v)), "table_max": ("maximum", max), "table_min": ("minimum", min)}


def fmt(v):
    if abs(v) >= 1e15 or (v and abs(v) < 1e-4):
        return f"{v:.6g}"
    return f"{round(v, 4):,.4f}".rstrip("0").rstrip(".")


def table_rows(prompt):
    m = re.search(r"\nTable:\n(.*?)(?:\n\n|$)", prompt, re.S)
    return {r.split(" | ")[0].strip().lower(): r.split(" | ")[1:] for r in m.group(1).splitlines()} if m else {}


def run(task):
    steps, vals, lines = re.findall(r"(\w+)\(([^)]*)\)", task["program"]), [], []
    rows = table_rows(task["prompt"])

    def arg(a):
        a = a.strip()
        if a.startswith("#"):
            return vals[int(a[1:])]
        if a.startswith("const_"):
            return -1.0 if a == "const_m1" else float(a[6:])
        pct = a.endswith("%")
        return float(a.rstrip("%").replace(",", "")) / (100 if pct else 1)

    for k, (op, args) in enumerate(steps, 1):
        a = [x.strip() for x in args.split(",")]
        if op in TAB:
            cells = rows.get(a[0].lower())
            nums = [p[0] for p in (parse_number(c) for c in cells or []) if p]
            if not nums:
                return None
            name, f = TAB[op]
            v = f(nums)
            lines.append(f"Step {k}: {name} of the '{a[0]}' row ({', '.join(fmt(x) for x in nums)}) = {fmt(v)}")
        elif op == "greater":
            x, y = arg(a[0]), arg(a[1])
            v = "yes" if x > y else "no"
            lines.append(f"Step {k}: is {fmt(x)} greater than {fmt(y)}? {v}")
        elif op in SYM:
            x, y = arg(a[0]), arg(a[1])
            if op == "divide" and y == 0:
                return None
            v = {"add": lambda: x + y, "subtract": lambda: x - y, "multiply": lambda: x * y, "divide": lambda: x / y, "exp": lambda: x ** y}[op]()
            lines.append(f"Step {k}: {fmt(x)} {SYM[op]} {fmt(y)} = {fmt(v)}")
        else:
            return None
        vals.append(v)
    g = task["gold"]
    ans = g["value"] if g["kind"] == "bool" else fmt(g["value"] * 100) + "%" if g["kind"] == "pct" else fmt(g["value"])
    ev = " ".join(e.strip() for e in task["evidence"]) if isinstance(task["evidence"], list) else str(task["evidence"])
    return f"From the report: {ev}\n\n" + "\n".join(lines) + f"\n\nAnswer: {ans}"


rows, dropped = [], {}
for i in f2_ids:
    try:
        c = run(tasks[i])
    except Exception as e:      # malformed program
        c, dropped[i] = None, f"error {type(e).__name__}"
    if c is None:
        dropped.setdefault(i, "cannot execute")
    elif not score(tasks[i], c):
        dropped[i] = "answer does not score"
    else:
        rows.append({"id": i, "messages": fin_messages(tasks[i]), "completion": c})
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
info = {"source": "fin_train.jsonl gold programs, prompts of f2.jsonl", "f2_prompts": len(f2_ids), "f1_rows": len(rows), "dropped": dropped,
        "sha256": {"f1.jsonl": hashlib.sha256(OUT.read_bytes()).hexdigest()}}
json.dump(info, open(INFO, "w", encoding="utf-8"), indent=1)
print({k: v for k, v in info.items() if k != "dropped"}, "dropped", len(dropped))
print(rows[0]["completion"])
