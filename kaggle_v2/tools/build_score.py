"""CPU scoring notebook for one generation session: python build_score.py <gen-slug> <score-slug> "<title>" """
import sys

from nb import BOOTSTRAP, CACHE, DATA_DS, USER, UTILS_DS, code, md, write_kernel

gen_slug, slug, title = sys.argv[1:4]
write_kernel(slug, title, [
    md(f"# Scores for `{gen_slug}` (CPU, internet OFF)\n\nRuns candidate code in the sandbox (verifier v2) or the FinQA scorer. No GPU time."),
    code(BOOTSTRAP),
    code(f'GEN_SLUG = "{gen_slug}"\n' + '''
from lab2.setup_env import setup
ENV = setup()
from lab2 import fin
from lab2.generate import extract_code, function_only
from lab2.verifier import Verifier
DATA = os.path.dirname(glob.glob("/kaggle/input/**/code_train.jsonl", recursive=True)[0])
TASKS = {}
for f in glob.glob(f"{DATA}/*.jsonl"):
    if os.path.basename(f).startswith(("code_", "fin_")):
        for x in (json.loads(l) for l in open(f, encoding="utf-8")): TASKS[x["id"]] = x
ver = Verifier(workers=4); W = "/kaggle/working"; os.makedirs(f"{W}/scores", exist_ok=True); SUM = {}
files = sorted(p for p in glob.glob("/kaggle/input/**/gen/*.jsonl", recursive=True) if GEN_SLUG in p); assert files, "no generations mounted"
for p in files:
    name = os.path.basename(p)[:-6]; rows = [json.loads(l) for l in open(p, encoding="utf-8")]; t = time.time(); out = []
    if not rows or rows[0]["id"].startswith("kq_"): continue      # K track questions: scored by tools/score_k.py
    if rows[0]["id"].startswith(("finqa", "tatqa")):
        for r in rows: out.append({"passed": bool(fin.score(TASKS[r["id"]], r["answer"])), "no_answer_line": fin.answer_line(r["answer"]) is None})
    else:
        items = [(TASKS[r["id"]], extract_code(r["answer"], TASKS[r["id"]]["entry_point"])) for r in rows]
        for i in range(0, len(items), 400):
            out += [{k: v for k, v in x.items() if isinstance(v, (str, int, float, bool)) and k != "detail"} for x in ver.verify_many(items[i:i + 400])]
            print(name, i, round(time.time() - t), flush=True)
        # Secondary score: failing answers again without top-level self-tests and usage code
        again = [(j, function_only(items[j][1])) for j in range(len(items)) if not out[j]["passed"]]; again = [(j, c) for j, c in again if c]
        for o in out: o["passed_fn"] = o["passed"]
        for i in range(0, len(again), 400):
            part = again[i:i + 400]
            for (j, _), x in zip(part, ver.verify_many([(items[j][0], c) for j, c in part])): out[j]["passed_fn"] = bool(x["passed"])
    keep = ("id", "sample", "n_tokens", "n_prompt", "truncated", "looping", "think_closed")
    with open(f"{W}/scores/{name}.jsonl", "w", encoding="utf-8") as f: f.writelines(json.dumps({**{k: r[k] for k in keep}, **o}) + "\\n" for r, o in zip(rows, out))
    SUM[name] = {"n": len(out), "pass_rate": sum(o["passed"] for o in out) / len(out), "pass_rate_fn": sum(o.get("passed_fn", o["passed"]) for o in out) / len(out), "seconds": round(time.time() - t)}
    print(name, SUM[name], flush=True); json.dump(SUM, open(f"{W}/score_summary.json", "w"), indent=1)
'''),
], gpu=False, internet=False, datasets=(UTILS_DS, DATA_DS), kernels=(CACHE, f"{USER}/{gen_slug}"))
