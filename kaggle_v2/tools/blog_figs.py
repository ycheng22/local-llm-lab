"""Extra blog charts from saved results (no GPU): python kaggle_v2/tools/blog_figs.py -> kaggle_v2/blog/figures/*.png
Dev numbers come from the CPU score summaries of G-01 to G-10 (outputs/v2-g*-score_*/score_summary.json), test numbers from reports/test_results.json."""
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

K = Path(__file__).resolve().parents[1]
OUT = K / "blog/figures"
OUT.mkdir(parents=True, exist_ok=True)
DEV = {}
for f in glob.glob(str(K / "outputs/v2-g*-score_*/score_summary.json")):
    for k, v in json.load(open(f)).items():
        if k.startswith("dev_v2_"):
            DEV[k[4:]] = 100 * v["pass_rate"]
B0_DEV = 100 * json.load(open(K / "reports/g01.json"))["runs"]["vllm_2b_nothink"]["pass@1"]
T = json.load(open(K / "reports/test_results.json"))["runs"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SER = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})

# SFT learning-rate grid on dev (seed 42)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
lrs = ["5e-5", "1e-4", "2e-4"]
ends = {}
for i, (a, name) in enumerate((("s1", "S1 reference solutions"), ("s2", "S2 own verified answers"), ("d1", "D1 verified 4B answers"))):
    v = [DEV[f"v2_{a}_lr{lr}_seed42"] for lr in lrs]
    ax.plot(range(3), v, color=SER[i], lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5)
    ends[name] = v[-1]
last = -1e9
for name, e in sorted(ends.items(), key=lambda x: x[1]):
    last = max(e, last + 1.2)
    ax.text(2.1, last, name, va="center", fontsize=9)
ax.axhline(B0_DEV, color=INK2, lw=1, ls=(0, (3, 3)))
ax.text(0, B0_DEV + 0.4, f"base 2B {B0_DEV:.1f}", fontsize=8, color=INK2)
ax.set_xticks(range(3), lrs)
ax.set_xlim(-0.2, 3.2)
ax.set_xlabel("learning rate")
ax.set_ylabel("dev Pass@1 (%)")
ax.set_title("Same 1,754 prompts, three answer sources (dev, seed 42)", loc="left", fontsize=11)
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.savefig(OUT / "b3_sft_grid.png")
plt.close(fig)

# R1 vs M1 per seed, dev and test
fig, axs = plt.subplots(1, 2, figsize=(8, 3.0), sharey=False)
for ax, (where, get) in zip(axs, (("dev (200 tasks)", lambda e: DEV[e]), ("test, MBPP+ (378 tasks)", lambda e: 100 * T[e]["mbpp"]["pass@1"]))):
    for i, (a, name) in enumerate((("r1", "R1 all prompts"), ("m1", "M1 mined prompts"))):
        v = [get(f"v2_{a}_seed{s}") for s in (42, 43, 44)]
        y = 1 - i
        ax.scatter(v, [y] * 3, s=46, color=SER[i], edgecolors="white", linewidths=2, zorder=3)
        ax.plot([np.mean(v)] * 2, [y - 0.22, y + 0.22], color=INK, lw=2)
        ax.text(max(v) + 0.25, y, f"mean {np.mean(v):.1f}", va="center", fontsize=9)
    ax.set_yticks([1, 0], ["R1 all prompts", "M1 mined prompts"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_title(where, loc="left", fontsize=11)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Pass@1 (%), one dot per seed")
axs[0].set_xlim(52, 56.5)
axs[1].set_xlim(48.5, 52.5)
axs[1].set_yticklabels([])
fig.savefig(OUT / "b6_r1_m1_seeds.png")
plt.close(fig)

# dev vs test Pass@1 for every code run
fig, ax = plt.subplots(figsize=(5.6, 4.2))
pairs = {"S1": "v2_s1_lr5e-5_seed{}", "D1": "v2_d1_lr2e-4_seed{}", "R1": "v2_r1_seed{}", "M1": "v2_m1_seed{}", "C1": "v2_c1_seed{}"}
for i, (a, pat) in enumerate(pairs.items()):
    xs = [DEV[pat.format(s)] for s in (42, 43, 44)]
    ys = [100 * T[pat.format(s)]["mbpp"]["pass@1"] for s in (42, 43, 44)]
    ax.scatter(xs, ys, s=36, color=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"][i], edgecolors="white", linewidths=2, zorder=3)
    ax.annotate(a, (np.mean(xs), np.mean(ys)), xytext=(8, -3), textcoords="offset points", fontsize=9)
ax.scatter([B0_DEV], [100 * T["b0_2b"]["mbpp"]["pass@1"]], s=36, color="#9c9c9c", edgecolors="white", linewidths=2, zorder=3)
ax.annotate("base", (B0_DEV, 100 * T["b0_2b"]["mbpp"]["pass@1"]), xytext=(8, -3), textcoords="offset points", fontsize=9)
ax.set_xlabel("dev Pass@1 (%)")
ax.set_ylabel("MBPP+ test Pass@1 (%)")
ax.set_title("Dev ranks the arms the same way as test, except M1 vs R1", loc="left", fontsize=10)
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.savefig(OUT / "b8_dev_vs_test.png")
plt.close(fig)
print("written", sorted(p.name for p in OUT.glob("*.png")))
