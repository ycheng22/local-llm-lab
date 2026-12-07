# Kaggle v2: step-by-step plan

Order of work for [PLAN.md](PLAN.md). CPU steps use no quota. Each step lists its output and its done condition. Times are Eastern (UTC-5).

## Phase 0: Foundation (CPU, Dec 1)

- [x] **0.1 Scaffold.** `lib/`, `tools/`, `kernels/`, `data/`, `scripts/`, `reports/`, `blog/`; ignore rules for outputs and checkpoints; new Kaggle dataset names (`llm-lab-v2-*`), so v1 datasets stay untouched.
  *Done:* a hello notebook imports the library on Kaggle.
- [x] **0.2 Startup cache** (PLAN section 7a). One CPU notebook with internet on builds it once:
  - wheels: reuse the v1 pins, add only what is missing (a BM25 package, if plain Python is not enough);
  - weights: 2B and 4B at pinned revisions, about 14 GB, text-only load checked;
  - `setup.py` helper: one call installs wheels, sets offline flags, finds the mounts, copies weights to local disk only if that is measured to be faster, runs the verifier checks, prints versions and timings.
  *Done:* an internet-off notebook reaches "2B loaded, checks passed"; setup time is logged. The GPU part is measured in G-00.
- [x] **0.3 Verifier v2** (PLAN section 7), plus the check suite.
  *Done:* all attack cases fail and all reference cases pass on Kaggle CPU.
- [x] **0.4 Generation helper.** Explicit thinking flag, answer taken after `</think>` and from the last code block, cross-task batching, truncation and loop counters.
  *Done:* unit of work is ready for the G-00 parity check.

## Phase 1: Data (CPU, Dec 1)

- [x] **1.1 Code sets.** MBPP+ and HumanEval+ conversion; the MBPP train pool; OpenCodeInstruct sample from one pinned shard.
  *Done:* every reference passes verifier v2; counts and exclusions are in an audit file.
- [x] **1.2 Fintech sets.** FinQA, TAT-QA subset, answer normaliser (percent, scale, sign, yes/no).
  *Done:* the normaliser marks at least 99% of gold answers correct against themselves and rejects perturbed ones.
- [x] **1.3 Regulation corpus.** Pinned-date CFR text, split by section; BM25 index.
- [x] **1.4 Leakage audit, split, hash.** *Done:* `MANIFEST.sha256` written; frozen sets read-only from here.

## Phase 2: Smoke and baselines (window A, Dec 1-2)

- [x] **2.1 G-00 smoke.** Decide G0, G2, G5. vLLM spike in a separate virtual environment, 30 minutes at most; if it fails, use Hugging Face `generate`.
- [x] **2.2 G-01 baselines.** B0-B3 and F0. Decide G1.
  *Report:* the clean thinking-mode comparison for 2B and 4B.

## Phase 3: Imitation (window A, Dec 2-3)

- [x] **3.1 G-02 sampling.** Teacher and self samples on training prompts; verify; build the shared prompt set. Decide G3.
- [x] **3.2 G-03 tuning.** S1, S2, D1 on dev, at most 3 configs each; freeze the winners.
- [x] **3.3 G-04.** D2 (if G1 and G2 allow) and P1. D2 dropped (G2); P1 ran in G-03b.

## Phase 4: Reinforcement learning (window A, Dec 3-4)

- [x] **4.1 G-05, G-06.** R1 seeds 42, 43, 44; M1 seed 42.
- [x] **4.2 G-07.** M1 seeds 43, 44.
- [x] **4.3 Midpoint review.** Hours used against plan, gate outcomes, cut decisions written to PLAN section 12. Continues without waiting unless a headline arm has to change.

*Window A must finish by Dec 4, 7 pm. Unstarted sessions move to window B in the listed order.*

## Phase 5: Combination and fintech (window B, Dec 4-6)

- [x] **5.1 G-08.** Remaining S1 and D1 seeds.
- [x] **5.2 G-09, G-10.** C1 seeds 42, 43, 44.
- [x] **5.3 G-10, G-11.** F3 seeds 42, 43, 44.
- [x] **5.4 G-12.** F1, F2.
- [x] **5.5 G-13.** K0-K3, after the 50-item question check. Cut: 7 of 50 wrong (PLAN section 12).

## Phase 6: Frozen evaluation (window B, Dec 6-7)

- [x] **6.1 Freeze.** Write every config and adapter hash to `reports/frozen_runs.json` **before** the test sets are opened. (22 runs, 2026-12-03)
- [x] **6.2 G-14.** Test evaluation of all arms, headline arms first. (2026-12-06; H2-H5 hold, H1 not significant)
- [x] **6.3 G-15.** Transfer and forgetting. (2026-12-06)

## Phase 7: Analysis and writing (CPU, Dec 7-8)

- [x] **7.1** Statistics, Holm correction, failure mix, reward-hacking check, test-time curves, cost table. (`tools/phase7.py`, 2026-12-06)
- [x] **7.2** `REPORT.md`, figures, `docs/LOG.md`, root README headline update. (2026-12-06)
- [x] **7.3** Eight blog posts, with matplotlib charts and Archify diagrams. (2026-12-06)
- [x] **7.4** Adapter and model card prepared locally; ask before upload. (`release/qwen3.5-2b-code-c1/`; uploaded 2026-12-07 to the private HF repo `ycheng22/qwen3.5-2b-code-c1-lora`, weights hash verified)
- [x] **7.5** Pull and check every Kaggle output; ask before committing. (40 of 40 pulled and checked; committed on `kaggle-v2` as f9683e1 and f312c5d)

## After every GPU session

1. Pull outputs to a new folder; check `summary.json`, and that no arm failed silently.
2. Add hours and results to `docs/LOG.md`.
3. Apply gates, log any plan change, then start the next session.
