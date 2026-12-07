"""v2-data-audit (CPU, internet off): convert, run references in the sandbox, audit leakage, split, hash."""
import json
import os

from nb import BOOTSTRAP, CACHE, USER, code, md, write_kernel

V1 = os.path.join(os.path.dirname(__file__), "..", "..", "kaggle", "datasets", "llm-lab-data")
v1_ids = sorted({int(json.loads(line)["id"].split("_")[1]) for f in ("mbpp_v2_eval", "mbpp_v2_dev")
                 for line in open(os.path.join(V1, f + ".jsonl"), encoding="utf-8")})
assert len(v1_ids) == 150

write_kernel("v2-data-audit", "v2 Data Audit", [
    md("""
# v2 data audit (CPU, internet OFF)

PLAN section 4. Every reference runs in the verifier sandbox; expected values for MBPP+ and HumanEval+ are the reference outputs.
Split seed 42. Frozen sets are written once and hashed; matches against a test set are removed from **train**.
"""),
    code(BOOTSTRAP),
    code("from lab2.setup_env import setup\nENV = setup()\n"),
    code(f"V1_IDS = set({v1_ids})\n" + '''
import collections, hashlib, random, ast, re
import pandas as pd
from lab2.verifier import Verifier
from lab2 import data_code as dc, fin
RAW = os.path.dirname([p for p in glob.glob("/kaggle/input/**/MbppPlus.jsonl.gz", recursive=True)][0])
OUT = "/kaggle/working/data"; os.makedirs(OUT, exist_ok=True)
AUDIT = {"raw_manifest": json.load(open(glob.glob("/kaggle/input/**/RAW_MANIFEST.json", recursive=True)[0]))}
for n, f in AUDIT["raw_manifest"]["files"].items():
    h = hashlib.sha256(open(f"{RAW}/{n}", "rb").read()).hexdigest(); assert h == f["sha256"], n
V = Verifier(timeout=20.0)
def write(name, rows):
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\\n")
    AUDIT.setdefault("counts", {})[name] = len(rows); print(name, len(rows))
'''),
    md("## 1. Frozen code tests: MBPP+ and HumanEval+"),
    code('''
from concurrent.futures import ThreadPoolExecutor
DROPPED = {}
def build(loader, path):
    tasks, probs = [], []
    with ThreadPoolExecutor(4) as ex:
        for t, dr, p in ex.map(lambda t: dc.build_evalplus(t, V), loader(path)):
            (tasks if t else probs).append(t or p)
            if dr: DROPPED[(t or p)["id"]] = dr
    # second run: the reference must pass its own expected values (determinism), and gives the per-task timeout
    for t in tasks: t["timeout"] = 120.0
    res = V.verify_many([(t, t["reference"]) for t in tasks])
    keep = []
    for t, r in zip(tasks, res):
        if r["passed"]:
            t["ref_seconds"] = r["seconds"]; t["timeout"] = min(20.0, max(6.0, round(4 * r["seconds"] + 2, 1))); keep.append(t)
        else: probs.append({"id": t["id"], "why": "reference fails its own outputs", "status": r["status"], "error": r["error"], "n_passed": r["n_passed"], "n": r["n_calls"]})
    return keep, probs
t0 = time.time()
mbpp_test, p1 = build(dc.load_mbpp_plus, f"{RAW}/MbppPlus.jsonl.gz"); print("mbpp+", len(mbpp_test), p1, round(time.time() - t0))
t0 = time.time()
he_test, p2 = build(dc.load_humaneval_plus, f"{RAW}/HumanEvalPlus.jsonl.gz"); print("humaneval+", len(he_test), p2, round(time.time() - t0))
AUDIT["evalplus_problems"] = p1 + p2; AUDIT["evalplus_dropped_inputs"] = DROPPED
print("dropped inputs:", {k: (len(v), collections.Counter(d["why"] for d in v).most_common(2)) for k, v in DROPPED.items()})
assert len(mbpp_test) == 378 and len(he_test) == 164, (p1, p2)
for n, ts in (("mbpp+", mbpp_test), ("humaneval+", he_test)):
    s = sorted(t["ref_seconds"] for t in ts); AUDIT[f"ref_seconds_{n}"] = {"sum": round(sum(s), 1), "p50": s[len(s)//2], "max": s[-1]}
    print(n, AUDIT[f"ref_seconds_{n}"], "JSON MB", round(sum(len(json.dumps(t)) for t in ts) / 1e6, 1))
# a trivially wrong solution must fail every task
wrong = V.verify_many([(t, f"def {t['entry_point']}(*a, **k):\\n    return '__wrong__'\\n") for t in mbpp_test + he_test])
AUDIT["passes_constant_wrong_answer"] = [t["id"] for t, r in zip(mbpp_test + he_test, wrong) if r["passed"]]; print("pass with a constant string:", AUDIT["passes_constant_wrong_answer"])
'''),
    md("## 2. Code train candidates"),
    code('''
rej = collections.Counter()
ids_plus = {int(t["id"].split("_")[1]) for t in mbpp_test} | {int(p["id"].split("_")[1]) for p in p1}
frames = {s: pd.read_parquet(f"{RAW}/mbpp_{s}.parquet") for s in ("train", "test", "validation", "prompt")}
rows = [r for f in frames.values() for r in f.to_dict("records")]
pool = [r for r in rows if int(r["task_id"]) not in ids_plus and int(r["task_id"]) not in V1_IDS]
AUDIT["mbpp_pool"] = len(pool); print("MBPP pool", len(pool))
cand_a = []
for r in pool:
    if (r["test_setup_code"] or "").strip(): rej["mbpp: setup code"] += 1; continue
    t, why = dc.assert_task(f"mbpp_{int(r['task_id'])}", "mbpp", r["text"].strip(), list(r["test_list"]), r["code"].replace("\\r", "").replace("\\t", "    "))
    if t: cand_a.append(t)
    else: rej["mbpp: " + why] += 1
df = pd.read_parquet(f"{RAW}/oci_00000.parquet").sample(frac=1, random_state=42)
BAD_IMPORT = re.compile(r"\\b(open|input)\\s*\\(|\\.(csv|json|txt)\\b|import\\s+(pandas|requests|sqlite3|torch|tensorflow|sklearn|matplotlib|os|sys|subprocess|threading|asyncio|random|time|datetime)")
cand_b, names = [], set()
for r in df.itertuples():
    if len(cand_b) >= 4500: break
    if float(r.average_test_score) < 1.0: rej["oci: upstream score < 1"] += 1; continue
    if len(r.input) > 1800: rej["oci: long prompt"] += 1; continue
    c = dc_code = re.findall(r"```python\\n(.*?)```", r.output, re.S)
    if len(c) != 1: rej["oci: not one code block"] += 1; continue
    if BAD_IMPORT.search(c[0]): rej["oci: files, randomness or third-party"] += 1; continue
    t, why = dc.assert_task(f"oci_{r.id}", "oci", r.input.strip(), json.loads(r.unit_tests), c[0])
    if not t: rej["oci: " + why] += 1; continue
    if t["entry_point"] not in r.input: rej["oci: function not named in prompt"] += 1; continue
    if t["entry_point"] in names: rej["oci: duplicate function name"] += 1; continue
    names.add(t["entry_point"]); cand_b.append(t)
print(len(cand_a), len(cand_b)); print(rej)
def ref_ok(ts, tag):
    res = V.verify_many([(t, t["reference"]) for t in ts]); out = []
    for t, r in zip(ts, res):
        if r["passed"]: out.append(t)
        else: rej[f"{tag}: reference {r['status']}"] += 1
    return out
t0 = time.time(); cand_a = ref_ok(cand_a, "mbpp"); cand_b = ref_ok(cand_b, "oci"); print("references pass:", len(cand_a), len(cand_b), round(time.time() - t0), "s")
'''),
    md("## 3. Leakage, split"),
    code('''
tests = mbpp_test + he_test
T_HASH = {hashlib.sha256(t["text"].encode()).hexdigest() for t in tests}; T_NORM = {dc.norm_text(t["text"]) for t in tests}
T_GRAM = set().union(*(dc.grams(t["text"]) for t in tests)); T_NAME = {t["entry_point"] for t in tests}
leak = collections.Counter(); collisions = []
def clean(ts):
    out = []
    for t in ts:
        why = ("exact" if hashlib.sha256(t["text"].encode()).hexdigest() in T_HASH else "normalised text" if dc.norm_text(t["text"]) in T_NORM
               else "13-gram" if dc.grams(t["text"]) & T_GRAM else "function name" if t["entry_point"] in T_NAME else None)
        if why:
            leak[f"{t['source']}: {why}"] += 1
            if why == "function name": collisions.append([t["id"], t["entry_point"], t["text"][:150]])
        else: out.append(t)
    return out
cand_a, cand_b = clean(cand_a), clean(cand_b); print(dict(leak), len(cand_a), len(cand_b))
AUDIT["leakage_removed"] = dict(leak); AUDIT["function_name_collisions_removed"] = collisions
rng = random.Random(42); rng.shuffle(cand_a); rng.shuffle(cand_b)
dev = cand_a[:90] + cand_b[:110]
D_NAME, D_NORM, D_GRAM = {t["entry_point"] for t in dev}, {dc.norm_text(t["text"]) for t in dev}, set().union(*(dc.grams(t["text"]) for t in dev))
def vs_dev(ts):
    out = []
    for t in ts:
        if t["entry_point"] in D_NAME or dc.norm_text(t["text"]) in D_NORM or dc.grams(t["text"]) & D_GRAM: rej[f"{t['source']}: overlaps dev"] += 1
        else: out.append(t)
    return out
train = vs_dev(cand_a[90:]) + vs_dev(cand_b[110:])[:2000]
AUDIT["rejected"] = dict(rej); print(dict(rej))
for t in tests + dev + train: t["split"] = "test" if t in tests else "dev" if t in dev else "train"
write("code_test_mbppplus", mbpp_test); write("code_test_humanevalplus", he_test); write("code_dev", dev); write("code_train", train)
print(collections.Counter(t["source"] for t in train), collections.Counter(t["source"] for t in dev))
'''),
    md("## 4. Fintech"),
    code('''
F = {s: json.load(open(f"{RAW}/finqa_{s}.json", encoding="utf-8")) for s in ("train", "dev", "test")}
rep = lambda x: "/".join(x["filename"].split("/")[:2])
R_T = {rep(x) for x in F["test"]}; R_D = {rep(x) for x in F["dev"] if rep(x) not in R_T}
frej = collections.Counter(); S = {}
for s, rows in F.items():
    out = []
    for x in rows:
        if s != "test" and rep(x) in R_T: frej[f"{s}: report in test"] += 1; continue
        if s == "train" and rep(x) in R_D: frej["train: report in dev"] += 1; continue
        g, why = fin.finqa_gold(x["qa"])
        if not g: frej[f"{s}: {why}"] += 1; continue
        p = fin.finqa_prompt(x)
        if len(p) > 9000: frej[f"{s}: longer than 9000 characters"] += 1; continue
        out.append({"id": "finqa_" + x["id"], "source": "finqa", "split": s, "report": rep(x), "prompt": p, "question": x["qa"]["question"], "gold": g, "program": x["qa"]["program"],
                    "printed_answer": x["qa"]["answer"], "evidence": list(x["qa"]["gold_inds"].values())})
    S[s] = out
qh = {dc.norm_text(t["prompt"]) for t in S["test"] + S["dev"]}; S["train"] = [t for t in S["train"] if dc.norm_text(t["prompt"]) not in qh]
random.Random(42).shuffle(S["test"]); fin_test = S["test"][:400]
gold_text = lambda g: g["value"] if g["kind"] == "bool" else f"{g['value']*100:.6f}%" if g["kind"] == "pct" else f"{g['value']:.8f}"
allf = [t for ts in S.values() for t in ts]
selfok = sum(fin.score(t, "x\\nAnswer: " + gold_text(t["gold"])) for t in allf)
prt = [t for t in allf if t["gold"]["kind"] != "bool"]; prtok = sum(fin.score(t, "Answer: " + str(t["printed_answer"])) for t in prt)
pert = {}
for nm, f in {"x1.05": lambda v: v * 1.05, "sign": lambda v: -v, "x10": lambda v: v * 10}.items():
    nz = [t for t in prt if abs(t["gold"]["value"]) > 1e-3]
    pert[nm] = [sum(fin.score_value(t["gold"], gold_text({**t["gold"], "value": f(t["gold"]["value"])})) for t in nz), len(nz)]
AUDIT["normaliser"] = {"gold_vs_itself": [selfok, len(allf)], "printed_answer": [prtok, len(prt)], "perturbed_accepted": pert}; print(AUDIT["normaliser"])
assert selfok / len(allf) >= 0.99 and prtok / len(prt) >= 0.99
tat = [{"id": "tatqa_" + q["uid"], "source": "tatqa", "split": "test", "prompt": fin.tatqa_prompt(c, q), "question": q["question"], "gold": fin.tatqa_gold(q)}
       for c in json.load(open(f"{RAW}/tatqa_test_gold.json", encoding="utf-8")) for q in c["questions"] if q["answer_type"] == "arithmetic"]
tat = [t for t in tat if t["gold"] and len(t["prompt"]) <= 9000]; random.Random(42).shuffle(tat); tat = tat[:200]
tg = set().union(*(dc.grams(t["question"]) for t in fin_test + tat)); before = len(S["train"])
S["train"] = [t for t in S["train"] if not dc.grams(t["question"]) & tg]; frej["train: question 13-gram in a test set"] = before - len(S["train"])
AUDIT["fin_rejected"] = dict(frej); print(dict(frej))
AUDIT["fin_report_overlap_after"] = {"train_test": len({t["report"] for t in S["train"]} & R_T), "train_dev": len({t["report"] for t in S["train"]} & {t["report"] for t in S["dev"]}), "dev_test": len({t["report"] for t in S["dev"]} & R_T)}
assert not any(AUDIT["fin_report_overlap_after"].values())
write("fin_train", S["train"]); write("fin_dev", S["dev"]); write("fin_test_finqa", fin_test); write("fin_test_tatqa", tat)
sec = [s for p in (1002, 1022, 1026) for s in fin.cfr_sections(f"{RAW}/cfr_12_{p}.xml", p)]
psg = []
for s in sec:
    cur = []
    for para in s["paragraphs"]:
        if cur and sum(len(x.split()) for x in cur) + len(para.split()) > 300: psg.append((s, cur)); cur = []
        cur.append(para)
    if cur: psg.append((s, cur))
psg = [{"id": f"{s['id']}#{i}", "section": s["id"], "part": s["part"], "title": s["title"], "text": "\\n".join(c)} for i, (s, c) in enumerate(psg)]
write("reg_sections", sec); write("reg_passages", psg)
bm = fin.BM25([p["title"] + " " + p["text"] for p in psg])
for q in ("How long must a creditor retain records of a credit application?", "What is the rescission period for a home equity loan?"):
    print(q, [(psg[i]["id"], psg[i]["title"]) for i in bm.top(q)])
'''),
    md("## 5. Hash and save"),
    code('''
lines = []
for f in sorted(os.listdir(OUT)):
    if f.endswith(".jsonl"): lines.append(f"{hashlib.sha256(open(f'{OUT}/{f}', 'rb').read()).hexdigest()}  {f}")
open(f"{OUT}/MANIFEST.sha256", "w").write("\\n".join(lines) + "\\n"); print("\\n".join(lines))
AUDIT["wall_minutes"] = round((time.time() - T0) / 60, 1); AUDIT["env"] = {k: ENV[k] for k in ("versions", "timings", "checks")}
json.dump(AUDIT, open(f"{OUT}/audit.json", "w"), indent=1); print(json.dumps(AUDIT["counts"]), AUDIT["wall_minutes"], "min")
'''),
], gpu=False, internet=False, kernels=(CACHE, f"{USER}/v2-data-fetch"))
