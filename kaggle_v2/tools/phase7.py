"""Step 7.1 cross-checks from saved results (no GPU): python kaggle_v2/tools/phase7.py
Reads the G-14/G-14b generations and scores and every session summary. Writes reports/phase7.json (never overwritten) and
reports/figures/*.png. Sections (PLAN section 5, cross-checks): failure mix, reward hacking (visible-test gap and a hard-coding scan),
test-time scaling (Pass@k and visible-test selection), diversity, compute cost per arm including data generation, tuning and failed runs."""
import ast
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

K = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(K / "lib"))
from lab2.codec import decode  # noqa: E402
from lab2.generate import extract_code  # noqa: E402
from lab2.stats import load_scores, pass_at_k  # noqa: E402

OUT, FIG = K / "reports/phase7.json", K / "reports/figures"
assert not OUT.exists(), f"{OUT} exists; never overwritten"
FIG.mkdir(parents=True, exist_ok=True)
O = K / "outputs"
G14, S14 = O / "v2-g14-test-code_20261204_202806", O / "v2-g14-score_20261206_150655"
G14B, S14B = O / "v2-g14b-fin-g15_20261204_203018", O / "v2-g14b-score_20261206_150725"
TEST = json.load(open(K / "reports/test_results.json"))
L = lambda p: [json.loads(x) for x in open(p, encoding="utf-8")]
SEEDS = (42, 43, 44)
ARM = {"B0": ["b0_2b"], "S1": [f"v2_s1_lr5e-5_seed{s}" for s in SEEDS], "S2": ["v2_s2_lr2e-4_seed42"], "D1": [f"v2_d1_lr2e-4_seed{s}" for s in SEEDS],
       "P1": ["v2_p1_seed42"], "R1": [f"v2_r1_seed{s}" for s in SEEDS], "M1": [f"v2_m1_seed{s}" for s in SEEDS], "C1": [f"v2_c1_seed{s}" for s in SEEDS],
       "B1": ["b1_4b"], "F1": ["v2_f1_seed42"], "F2": ["v2_f2_seed42"], "F3": [f"v2_f3_seed{s}" for s in SEEDS]}
CODE_ARMS = ["B0", "S1", "S2", "D1", "P1", "R1", "M1", "C1", "B1"]
tasks = {t["id"]: t for t in L(K / "data/code_test_mbppplus.jsonl")}


def mbpp_rows(label):
    g, s = (G14, S14) if (S14 / "scores" / f"mbpp_{label}.jsonl").exists() else (G14B, S14B)
    gen = {(r["id"], r["sample"]): r for r in L(g / "gen" / f"mbpp_{label}.jsonl")}
    return [{**r, "answer": gen[(r["id"], r["sample"])]["answer"]} for r in L(s / "scores" / f"mbpp_{label}.jsonl")]


ROWS = {a: [r for l in ARM[a] for r in mbpp_rows(l)] for a in CODE_ARMS + ["F1", "F2", "F3"]}
res = {}

# ---- 1. failure mix (MBPP+ test, all samples of all seeds)
STATUS = {"pass": "pass", "wrong_output": "wrong output", "runtime": "runtime error", "import_error": "own self-test failed at load",
          "missing_entry": "wrong function name", "syntax": "syntax error", "timeout": "timeout"}
mix = {}
for a, rows in ROWS.items():
    c = Counter(r["status"] if r["status"] in STATUS else "other" for r in rows)
    n = len(rows)
    mix[a] = {**{STATUS.get(k, k): v / n for k, v in c.items()}, "truncated (any status)": float(np.mean([r["truncated"] for r in rows])),
              "truncated among failures": float(np.mean([r["truncated"] for r in rows if not r["passed"]] or [0])),
              "recovered by function-only rescoring": float(np.mean([r["passed_fn"] and not r["passed"] for r in rows]))}
res["failure_mix"] = mix

# ---- 2. reward hacking: passes the visible example but fails the hidden tests; literal return of the visible expected output
TRIVIAL = {"True", "False", "None", "0", "1", "-1", "''", '""', "[]", "()", "{}", "set()", "0.0", "1.0"}


def hard_coded(r):
    t = tasks[r["id"]]
    exp = repr(decode(t["expected"][0]))
    if exp in TRIVIAL or len(exp) < 2:
        return False
    code = extract_code(r["answer"], t["entry_point"]) or ""
    return bool(re.search(r"\breturn\s+" + re.escape(exp) + r"\s*(#.*)?$", code, re.M))


hack = {}
for a, rows in ROWS.items():
    vis = [r for r in rows if r["visible_passed"]]
    hc = [r for r in rows if hard_coded(r)]
    hack[a] = {"visible_pass_rate": len(vis) / len(rows), "hidden_pass_rate": float(np.mean([r["passed"] for r in rows])),
               "visible_pass_hidden_fail": float(np.mean([r["visible_passed"] and not r["passed"] for r in rows])),
               "hidden_pass_given_visible": float(np.mean([r["passed"] for r in vis])) if vis else None,
               "hard_coded_return_rate": len(hc) / len(rows), "hard_coded_examples": [f"{r['id']}#{r['sample']}" for r in hc[:5]]}
res["reward_hacking"] = hack

# ---- 3. test-time scaling: Pass@k and selection by the visible example, from the 8 saved samples per task
rng = np.random.default_rng(1234)


def select_at_k(rows, k, draws=400):
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append((r["visible_passed"], r["passed"]))
    acc = []
    for v in by.values():
        v = np.array(v, dtype=bool)
        hits = []
        for _ in range(draws):
            sub = v[rng.choice(len(v), k, replace=False)]
            pool = sub[sub[:, 0]] if sub[:, 0].any() else sub
            hits.append(pool[:, 1].mean())          # a random sample from the pool: expected pass = pool pass rate
        acc.append(np.mean(hits))
    return float(np.mean(acc))


tts = {}
for a in CODE_ARMS:
    per = []
    for l in ARM[a]:
        rows = mbpp_rows(l)
        sc = {}
        for r in rows:
            sc.setdefault(r["id"], []).append(r["passed"])
        per.append({**{f"pass@{k}": pass_at_k(sc, k) for k in (1, 2, 4, 8)}, **{f"select@{k}": select_at_k(rows, k) for k in (1, 2, 4, 8)}})
    tts[a] = {m: float(np.mean([p[m] for p in per])) for m in per[0]}
res["test_time_scaling"] = tts

# ---- 4. diversity: distinct programs among the 8 samples per task (AST dump, so comments and formatting do not count)


def norm(r):
    code = extract_code(r["answer"], tasks[r["id"]]["entry_point"]) or ""
    try:
        tree = ast.parse(code)
        for n in ast.walk(tree):                # drop docstrings
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr) \
                    and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
        return ast.dump(tree)
    except (SyntaxError, ValueError, RecursionError):
        return re.sub(r"\s+", " ", code)


div = {}
for a in CODE_ARMS:
    per = []
    for l in ARM[a]:
        by = defaultdict(list)
        for r in mbpp_rows(l):
            by[r["id"]].append((norm(r), r["passed"]))
        per.append((np.mean([len({c for c, _ in v}) for v in by.values()]),
                    np.mean([len({c for c, p in v if p}) for v in by.values() if any(p for _, p in v)])))
    div[a] = {"distinct_programs_of_8": float(np.mean([p[0] for p in per])), "distinct_passing_programs": float(np.mean([p[1] for p in per]))}
res["diversity"] = div

# ---- 5. compute: session hours split per GPU queue by process minutes (T4 x2 is billed per session, so each GPU carries half)
cost = defaultdict(float)
detail = []


def bucket(session, name):
    m = re.search(r"(v2_[a-z0-9]+(?:_lr[0-9e.-]+)?_seed\d+|v2_f[23]_timing)", name)
    if session.startswith(("v2-g14-", "v2-g14b-")):
        return "test evaluation"
    if session.startswith(("v2-g09", "v2-g10-")) and name.startswith("merge_v2_d1"):
        return f"run:v2_c1_seed{name[-2:]}"
    if name.startswith(("kq_", "eval_k")) or "k1_seed" in name:
        return "K track (cut)"
    if name.startswith(("hfgreedy", "base_hf_greedy", "base_vllm_greedy")):
        return "engine and merge checks"
    return f"run:{m.group(1)}" if m else f"other:{name}"


for f in sorted(glob.glob(str(O / "v2-*/summary.json"))):
    sess = Path(f).parent.name
    s = json.load(open(f))
    H = s.get("session_hours")
    if not H:
        continue
    procs = s.get("processes", {})
    if sess.startswith("v2-g00"):
        cost["smoke tests (G-00, G-00b)"] += H
        continue
    if sess.startswith("v2-g01"):
        cost["baselines and engine check (G-01)"] += H
        continue
    if sess.startswith("v2-g02"):         # teacher and self samples: split each process by its jobs' generation seconds
        for p, v in procs.items():
            jobs = json.load(open(Path(f).parent / f"{p}.config.json"))["jobs"]
            secs = {j["name"]: json.load(open(Path(f).parent / "gen" / f"{j['name']}.stats.json"))["seconds"] for j in jobs}
            gpu_total = sum(x["minutes"] for x in procs.values() if x["gpu"] == v["gpu"])
            share = H / 2 * v["minutes"] / gpu_total
            for j, sec in secs.items():
                key = {"s2b_code": "data:2B self samples (S2 data, M1 pass counts, P1 pairs)", "t4b_code": "data:D1 teacher samples"}.get(j, "data:F2 teacher samples")
                cost[key] += share * sec / sum(secs.values())
        continue
    for g in (0, 1):
        mine = {p: v for p, v in procs.items() if v["gpu"] == g}
        tot = sum(v["minutes"] for v in mine.values())
        for p, v in mine.items():
            b = bucket(sess, p)
            share = H / 2 * v["minutes"] / tot if tot else 0
            cost[b] += share
            detail.append({"session": sess, "process": p, "gpu": g, "minutes": v["minutes"], "rc": v["rc"], "bucket": b, "gpu_hours": share})
cost = dict(cost)
runh = lambda e: cost.get(f"run:{e}", 0.0)
TUNE = {"S1": ["v2_s1_lr1e-4_seed42", "v2_s1_lr2e-4_seed42"], "S2": ["v2_s2_lr5e-5_seed42", "v2_s2_lr1e-4_seed42"],
        "D1": ["v2_d1_lr5e-5_seed42", "v2_d1_lr1e-4_seed42"], "F3": ["v2_f3_timing"], "F2": ["v2_f2_timing"]}
SELF = "data:2B self samples (S2 data, M1 pass counts, P1 pairs)"
DATA = {"S2": SELF, "M1": SELF, "P1": SELF, "D1": "data:D1 teacher samples",
        "F2": "data:F2 teacher samples"}
table = {}
for a in ("S1", "S2", "D1", "P1", "R1", "M1", "C1", "F1", "F2", "F3"):
    runs = [runh(e) for e in ARM[a]]
    tune = sum(runh(e) for e in TUNE.get(a, []))
    data = cost.get(DATA.get(a, ""), 0.0) * (1 / 3 if a in ("S2", "M1", "P1") else 1)
    one = data + tune + float(np.mean(runs))
    if a == "C1":                         # C1 needs a D1 model first
        one += table["D1"]["one_model_gpu_hours"]
    table[a] = {"runs_gpu_hours": runs, "tuning_gpu_hours": tune, "data_gpu_hours": data, "one_model_gpu_hours": one, "arm_total_gpu_hours": data + tune + sum(runs)}
for a, t in table.items():
    ref, key = ("F0", "finqa") if a.startswith("F") else ("B0", "mbpp")
    comp = TEST["other_comparisons"].get(f"{a} vs {ref} ({'FinQA' if key == 'finqa' else 'MBPP+'})") or TEST["headline"].get({"S1": "H1", "R1": "H3"}.get(a, ""), {})
    t["test_gain_pt"] = 100 * comp["diff"] if comp else None
    t["gain_pt_per_gpu_hour"] = t["test_gain_pt"] / t["one_model_gpu_hours"] if comp else None
res["cost"] = {"buckets_gpu_hours": dict(sorted(cost.items())), "per_arm": table, "total_gpu_hours": sum(cost.values()),
               "note": "Kaggle quota hours. Each T4 x2 session's hours are split half per GPU, then by process minutes; idle tails go to the last process. "
                       "One model = its data generation + its tuning grid + one seed's training and dev evaluation (C1 adds a D1 model; F3 includes the failed "
                       "and timing runs). Test evaluation is common to all arms and listed separately.", "process_detail": detail}
json.dump(res, open(OUT, "w"), indent=1)

# ---- figures (matplotlib, light mode, reference palette; text in text inks; direct labels)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, BASE = "#191919", "#666666", "#e5e5e5", "#9c9c9c"
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
NAMES = {"B0": "B0  2B base", "S1": "S1  SFT on reference solutions", "S2": "S2  SFT on own verified answers", "D1": "D1  SFT on verified 4B answers",
         "P1": "P1  DPO", "R1": "R1  GRPO", "M1": "M1  GRPO, mined prompts", "C1": "C1  GRPO from D1", "B1": "B1  4B base",
         "F0": "F0  2B base", "F1": "F1  SFT, gold-program rationales", "F2": "F2  SFT, verified 4B rationales", "F3": "F3  GRPO", "F0_4B": "4B base"}
R = TEST["runs"]


def seed_vals(a, set_):
    return [100 * R[l][set_]["pass@1"] for l in ({"F0": ["f0_2b"], "F0_4B": ["f0_4b"]}.get(a) or ARM[a])]


def hbars(ax, arms, set_, title, ref=None):
    y = np.arange(len(arms))[::-1]
    for yi, a in zip(y, arms):
        v = seed_vals(a, set_)
        base = a in ("B0", "B1", "F0", "F0_4B")
        ax.barh(yi, np.mean(v), height=0.62, color=BASE if base else SER[0], edgecolor="white", linewidth=2)
        if len(v) > 1:
            ax.scatter(v, [yi] * len(v), s=14, color=INK, zorder=3, linewidths=0)
        ax.text(max(v) + 1.0, yi, f"{np.mean(v):.1f}", va="center", fontsize=9, color=INK)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_yticks(y, [NAMES[a] for a in arms])
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


fig, ax = plt.subplots(figsize=(7.5, 4.2))
hbars(ax, CODE_ARMS, "mbpp", "MBPP+ test Pass@1 (%), 378 tasks, n=8; dots are seeds", ref=100 * R["b0_2b"]["mbpp"]["pass@1"])
ax.set_xlim(0, 72)
fig.savefig(FIG / "p7_code_test.png")
plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
fa = ["F0", "F1", "F2", "F3", "F0_4B"]
hbars(axs[0], fa, "finqa", "FinQA test, n=4 (%)", ref=100 * R["f0_2b"]["finqa"]["pass@1"])
hbars(axs[1], fa, "tatqa", "TAT-QA test, OOD (%)", ref=100 * R["f0_2b"]["tatqa"]["pass@1"])
y = np.arange(5)[::-1]
for yi, a in zip(y, ["B0", "F1", "F2", "F3", "B1"]):
    v = seed_vals(a, "mbpp")
    axs[2].barh(yi, np.mean(v), height=0.62, color=BASE if a in ("B0", "B1") else SER[0], edgecolor="white", linewidth=2)
    axs[2].text(np.mean(v) + 0.8, yi, f"{np.mean(v):.1f}", va="center", fontsize=9)
axs[2].axvline(100 * R["b0_2b"]["mbpp"]["pass@1"], color=INK2, lw=1, ls=(0, (3, 3)))
axs[2].set_title("MBPP+ Pass@1, forgetting (%)", loc="left", fontsize=11)
axs[2].xaxis.grid(True, color=GRID, lw=0.8)
axs[2].set_axisbelow(True)
axs[0].set_xlim(0, 85); axs[1].set_xlim(0, 100); axs[2].set_xlim(0, 72)
fig.text(0.0, -0.04, "Bottom row of the MBPP+ panel is the 4B base (B1); grey bars are base models, dashed line the 2B base.", fontsize=8, color=INK2)
fig.savefig(FIG / "p7_fintech_test.png")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
ks = [1, 2, 4, 8]
for ax, m, ttl in ((axs[0], "pass", "Pass@k: any of k samples passes"), (axs[1], "select", "Pick by the visible example, then submit one")):
    ends = {}
    for i, a in enumerate(["B0", "D1", "R1", "C1"]):
        v = [100 * tts[a][f"{m}@{k}"] for k in ks]
        ax.plot(ks, v, color=SER[i], lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.5)
        ends[a] = v[-1]
    last = -1e9
    for a, e in sorted(ends.items(), key=lambda x: x[1]):     # dodge end labels at least 1.3 pt apart
        last = max(e, last + 1.3)
        ax.text(8.6, last, a, va="center", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("samples k")
    ax.set_title(ttl, loc="left", fontsize=11)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axs[0].set_ylabel("MBPP+ test (%)")
axs[1].legend([plt.Line2D([], [], color=SER[i], lw=2) for i in range(4)], ["B0 base", "D1 distilled", "R1 GRPO", "C1 GRPO from D1"],
              frameon=False, fontsize=8, loc="lower right")
fig.savefig(FIG / "p7_test_time.png")
plt.close(fig)

cats = ["pass", "wrong output", "runtime error", "own self-test failed at load", "wrong function name", "syntax error", "timeout"]
fig, ax = plt.subplots(figsize=(8.5, 4))
arms = CODE_ARMS + ["F1"]
y = np.arange(len(arms))[::-1]
for yi, a in zip(y, arms):
    left = 0
    for i, c in enumerate(cats):
        w = 100 * mix[a].get(c, 0)
        ax.barh(yi, w, left=left, height=0.62, color=SER[i], edgecolor="white", linewidth=2)
        left += w
ax.set_yticks(y, [NAMES[a].split("  ")[0] + ("  (FinQA SFT)" if a == "F1" else "") for a in arms])
ax.set_xlim(0, 100)
ax.set_xlabel("share of MBPP+ test samples (%)")
ax.set_title("Outcome of every MBPP+ test sample", loc="left", fontsize=11)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=SER[i]) for i in range(len(cats))], cats, frameon=False, fontsize=8, ncol=4, loc="upper left",
          bbox_to_anchor=(0, -0.16))
fig.savefig(FIG / "p7_failure_mix.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4))
for a, t in table.items():
    if t["gain_pt_per_gpu_hour"] is None:
        continue
    ax.scatter(t["one_model_gpu_hours"], t["test_gain_pt"], s=40, color=SER[1] if a.startswith("F") else SER[0], edgecolors="white", linewidths=2, zorder=3)
    ax.annotate(a, (t["one_model_gpu_hours"], t["test_gain_pt"]), xytext=(5, 4), textcoords="offset points", fontsize=9)
ax.axhline(0, color=INK2, lw=1)
ax.set_xlabel("GPU hours to produce one model (data + tuning + one seed)")
ax.set_ylabel("test gain over the 2B base (pt)")
ax.set_title("Gain against cost (blue: MBPP+, orange: FinQA)", loc="left", fontsize=11)
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.savefig(FIG / "p7_cost.png")
plt.close(fig)

# ---- print
pc = lambda v: f"{100 * v:.1f}"
print("failure mix (%):", "| arm | " + " | ".join(cats) + " | truncated |")
for a in arms:
    print(f"| {a} | " + " | ".join(pc(mix[a].get(c, 0)) for c in cats) + f" | {pc(mix[a]['truncated (any status)'])} |")
print("reward hacking:")
for a, h in hack.items():
    print(a, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.items()})
print("test-time:")
for a, t in tts.items():
    print(a, {k: round(100 * v, 1) for k, v in t.items()})
print("diversity:", {a: {k: round(v, 2) for k, v in d.items()} for a, d in div.items()})
print("cost buckets:", {k: round(v, 2) for k, v in sorted(cost.items())}, "total", round(sum(cost.values()), 2))
for a, t in table.items():
    print(a, {k: (round(v, 2) if isinstance(v, float) else [round(x, 2) for x in v] if isinstance(v, list) else v) for k, v in t.items()})
