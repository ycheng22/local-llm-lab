"""Phase 6 analysis: python kaggle_v2/tools/analyze_test.py <g14 gen dir> <g14 score dir> <g14b gen dir> <g14b score dir>
Writes reports/test_results.json (never overwritten) and prints the tables. Comparisons fixed in PLAN section 6 and reports/frozen_runs.json:
H1 S1 vs B0, H2 D1 vs S1, H3 R1 vs B0, H4 C1 vs R1 (MBPP+ Pass@1), H5 F3 vs F0 (FinQA n=4 accuracy). Three-seed arms are pooled per task
(mean over seeds); paired bootstrap over tasks (10,000, seed 1234); Holm over the five two-sided bootstrap p-values. A claim needs the Holm
p below 0.05 and the same sign in every seed."""
import json
import os
import sys
from pathlib import Path

import numpy as np

K = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(K / "lib"))
from lab2.stats import load_scores, paired, pass_at_k, task_means  # noqa: E402

OUTF = K / "reports/test_results.json"
assert not OUTF.exists(), f"{OUTF} exists; never overwritten"
g14, s14, g14b, s14b = map(Path, sys.argv[1:5])
PRE = ("mbpp_think", "finqa_greedy", "tatqa_greedy", "mbpp", "he", "finqa", "tatqa")
S, ST, ROWS = {}, {}, {}
for gen, sco in ((g14, s14), (g14b, s14b)):
    for p in sorted((sco / "scores").glob("*.jsonl")):
        set_ = next(x for x in PRE if p.stem.startswith(x + "_"))
        label = p.stem[len(set_) + 1:]
        S[(set_, label)] = load_scores(p)
        ROWS[(set_, label)] = [json.loads(x) for x in open(p, encoding="utf-8")]
        ST[(set_, label)] = json.load(open(gen / "gen" / f"{p.stem}.stats.json"))
N_TASKS = {"mbpp": 378, "he": 164, "mbpp_think": 120, "finqa": 400, "finqa_greedy": 400, "tatqa": 200, "tatqa_greedy": 200}
for (set_, label), d in S.items():
    assert len(d) == N_TASKS[set_] and not ST[(set_, label)]["unfinished"], (set_, label, len(d))

runs = {}
for (set_, label), d in sorted(S.items()):
    r = runs.setdefault(label, {})
    ks = (1, 4, 8) if set_ == "mbpp" else (1, 4) if set_ in ("he", "mbpp_think", "finqa", "tatqa") else (1,)
    rows = ROWS[(set_, label)]
    r[set_] = {**{f"pass@{k}": pass_at_k(d, k) for k in ks}, "mean_tokens": float(np.mean([x["n_tokens"] for x in rows])),
               "truncated": float(np.mean([x["truncated"] for x in rows])), "gen_minutes": ST[(set_, label)]["seconds"] / 60}

SEEDS = (42, 43, 44)
ARM = {"B0": ["b0_2b"], "B1": ["b1_4b"], "S1": [f"v2_s1_lr5e-5_seed{s}" for s in SEEDS], "D1": [f"v2_d1_lr2e-4_seed{s}" for s in SEEDS],
       "R1": [f"v2_r1_seed{s}" for s in SEEDS], "C1": [f"v2_c1_seed{s}" for s in SEEDS], "M1": [f"v2_m1_seed{s}" for s in SEEDS],
       "S2": ["v2_s2_lr2e-4_seed42"], "P1": ["v2_p1_seed42"], "F0": ["f0_2b"], "F0_4B": ["f0_4b"], "F3": [f"v2_f3_seed{s}" for s in SEEDS],
       "F1": ["v2_f1_seed42"], "F2": ["v2_f2_seed42"]}


def pooled(arm, set_):
    """Per-task Pass@1 averaged over the arm's seeds, as a {task: [mean]} dict usable by paired()."""
    ms = [task_means(S[(set_, l)]) for l in ARM[arm]]
    return {t: [float(np.mean([m[t] for m in ms]))] for t in ms[0]}


def boot(a, b, n_boot=10000, seed=1234):
    a, b = task_means(a), task_means(b)
    x = np.array([b[t] - a[t] for t in sorted(a)])
    bs = x[np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), [float(v) for v in np.percentile(bs, [2.5, 97.5])], float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))


def compare(a, b, set_):
    diff, ci, p = boot(pooled(a, set_), pooled(b, set_))
    per_seed = ([paired(S[(set_, ARM[a][0])], S[(set_, l)])["diff"] for l in ARM[b]] if len(ARM[a]) == 1
                else [paired(S[(set_, la)], S[(set_, lb)])["diff"] for la, lb in zip(ARM[a], ARM[b])])
    vals = [pass_at_k(S[(set_, l)], 1) for l in ARM[b]]
    return {"a": a, "b": b, "set": set_, "diff": diff, "ci95": ci, "p": p, "per_seed_diff": per_seed, "b_seed_values": vals,
            "b_seed_mean": float(np.mean(vals)), "b_seed_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None}


H = {"H1": compare("B0", "S1", "mbpp"), "H2": compare("S1", "D1", "mbpp"), "H3": compare("B0", "R1", "mbpp"), "H4": compare("R1", "C1", "mbpp"),
     "H5": compare("F0", "F3", "finqa")}
order = sorted(H, key=lambda h: H[h]["p"])
run_max = 0.0
for i, h in enumerate(order):                    # Holm step-down, monotone
    run_max = max(run_max, min(1.0, (len(H) - i) * H[h]["p"]))
    H[h]["p_holm"] = run_max
for h in H.values():
    same = all(d > 0 for d in h["per_seed_diff"]) or all(d < 0 for d in h["per_seed_diff"])
    h["same_sign_all_seeds"] = same
    h["claim"] = bool(h["p_holm"] < 0.05 and same)

others = {}
for a in ("B1", "S2", "P1", "M1", "D1", "C1"):
    others[f"{a} vs B0 (MBPP+)"] = compare("B0", a, "mbpp")
others["M1 vs R1 (MBPP+)"] = compare("R1", "M1", "mbpp")
for a in ("S1", "D1", "R1", "C1", "M1", "S2", "P1", "B1"):
    others[f"{a} vs B0 (HumanEval+, OOD)"] = compare("B0", a, "he")
for a in ("F1", "F2", "F3", "F0_4B"):
    others[f"{a} vs F0 (FinQA)"] = compare("F0", a, "finqa")
    others[f"{a} vs F0 (FinQA greedy)"] = compare("F0", a, "finqa_greedy")
    others[f"{a} vs F0 (TAT-QA, OOD)"] = compare("F0", a, "tatqa")
others["F1 vs F3 (FinQA)"] = compare("F3", "F1", "finqa")
for a in ("S1", "D1", "R1", "C1"):                # G-15 forgetting: code arms on FinQA
    others[f"{a} vs B0 (FinQA, forgetting)"] = compare("F0", a, "finqa")
for a in ("F1", "F2", "F3"):                      # G-15 forgetting: fintech arms on MBPP+
    others[f"{a} vs B0 (MBPP+, forgetting)"] = compare("B0", a, "mbpp")
sub = set(S[("mbpp_think", "b2_2b")])
on = lambda l: {t: v for t, v in S[("mbpp", l)].items() if t in sub}
think = {"B2 vs B0 (120 tasks)": paired(on("b0_2b"), S[("mbpp_think", "b2_2b")]), "B3 vs B1 (120 tasks)": paired(on("b1_4b"), S[("mbpp_think", "b3_4b")]),
         "D1 seed mean vs B2 (120 tasks)": None}
think["D1 seed mean vs B2 (120 tasks)"] = paired(S[("mbpp_think", "b2_2b")], {t: v for t, v in pooled("D1", "mbpp").items() if t in sub})

res = {"runs": runs, "headline": H, "other_comparisons": others, "thinking": think}
json.dump(res, open(OUTF, "w"), indent=1)
pct = lambda v: "-" if v is None else f"{100 * v:.1f}"
print("| Run | MBPP+ P@1 | P@4 | P@8 | HE+ P@1 | FinQA n=4 | greedy | TAT-QA n=4 | greedy | MBPP+ trunc |")
for l, r in runs.items():
    g = lambda s, k="pass@1": r.get(s, {}).get(k)
    print(f"| {l} | {pct(g('mbpp'))} | {pct(g('mbpp', 'pass@4'))} | {pct(g('mbpp', 'pass@8'))} | {pct(g('he'))} | {pct(g('finqa'))} | {pct(g('finqa_greedy'))} | "
          f"{pct(g('tatqa'))} | {pct(g('tatqa_greedy'))} | {pct(g('mbpp', 'truncated'))} |")
for h, c in {**H, **others}.items():
    print(h, f"{c['b']} - {c['a']} {c['set']}: {100 * c['diff']:+.1f} [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}] p={c['p']:.4f}",
          f"holm={c['p_holm']:.4f} claim={c['claim']}" if "p_holm" in c else "", "seeds", [round(100 * d, 1) for d in c["per_seed_diff"]])
for k, v in think.items():
    print(k, f"{100 * v['a']:.1f} -> {100 * v['b']:.1f}: {100 * v['diff']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]")
print("written", os.path.relpath(OUTF))
