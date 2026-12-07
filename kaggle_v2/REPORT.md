# What improves a 2B model most on 60 free GPU hours? (Kaggle v2 report)

Qwen3.5-2B trained on free Kaggle T4 x2 sessions: 47.5 GPU quota hours, and 22 frozen runs evaluated once on held-out test sets. The plan is in [PLAN.md](PLAN.md), every session is logged in [docs/LOG.md](docs/LOG.md), and the numbers below come from [reports/test_results.json](reports/test_results.json) and [reports/phase7.json](reports/phase7.json).

## Summary

| | Comparison (test set) | Result [95% CI] | Holm p | Same sign, all 3 seeds | Verdict |
| :--- | :--- | :--- | ---: | :---: | :--- |
| H1 | SFT on the dataset's reference solutions (S1) vs base | -2.7 pt [-5.5, +0.1] | 0.062 | yes | not shown |
| H2 | SFT on verified 4B answers (D1) vs S1 | **+11.9 pt** [+8.9, +14.9] | <0.001 | yes | holds |
| H3 | GRPO with a unit-test reward (R1) vs base | **+7.7 pt** [+5.8, +9.6] | <0.001 | yes | holds |
| H4 | GRPO started from D1 (C1) vs R1 | **+2.8 pt** [+0.4, +5.3] | 0.040 | yes | holds |
| H5 | GRPO on FinQA (F3) vs base | **+3.0 pt** [+1.1, +4.8] | 0.005 | yes | holds |

H1–H4 are MBPP+ Pass@1 (378 tasks, 8 samples per task); H5 is FinQA accuracy (400 questions, 4 samples). Each of these arms has three seeds, pooled per task. The paired bootstrap runs over tasks, with Holm correction across the five comparisons. All five were fixed before any run.

1. **Whose answers you imitate matters more than whether you imitate.** Fine-tuning on MBPP's human reference solutions did not help (-2.7 pt, and -5.7 pt on HumanEval+). Fine-tuning on answers that passed the unit tests helped:
   - the 2B's own verified answers: +6.0 pt;
   - the 4B's verified answers: +9.2 pt.
2. **GRPO with a binary unit-test reward is the cheapest gain:** +7.7 pt for 1.3 GPU hours per model.
3. **Distillation and GRPO add up.** GRPO on top of the distilled model (C1) gives the best 2B result, 53.5%, against 43.0% for the base and 63.4% for the 4B teacher.
4. **On fintech, SFT beats GRPO.** SFT on FinQA rationales reached the 4B's level (+10.4 and +8.6 pt, one seed each), while GRPO gained +3.0 pt. The arm with the largest gain also forgot the most: -13.7 pt on code and -5.1 pt on TAT-QA.
5. **Some methods failed:**
   - One untuned DPO run collapsed into overlong answers.
   - Mining medium-difficulty prompts did not beat plain GRPO.
   - Thinking mode did not help the 2B.
   - The regulation-knowledge track was cut, because its model-written questions failed the quality check.

## Setup

| | |
| :--- | :--- |
| Student / teacher | Qwen3.5-2B (`15852e8c`), Qwen3.5-4B (`851bf6e8`), both non-thinking unless stated |
| Compute | Kaggle T4 x2 (2 x 15 GB, fp16 only), internet off; 30 GPU h per quota window |
| Training | LoRA r=16 on all linear layers. SFT is completion-only. GRPO uses G=8 and 150 steps (cut from 200 at gate G5), lr 2e-5, and a binary reward (all unit tests pass; FinQA within 1% of gold) |
| Code data | 2,434 training prompts (MBPP outside MBPP+, and an OpenCodeInstruct sample), deduplicated against both test sets. Dev: 200 tasks |
| Fintech data | FinQA. Reports that also appear in test were removed from train and dev, and items with inconsistent answers were dropped |
| Evaluation | vLLM 0.34, T=0.7, top-p 0.9, seed 1234, 512-token cap (2,048 thinking). Code runs in a sandboxed child process with uid drop and an audit hook; expected outputs never enter it |
| Test sets | MBPP+ (378), HumanEval+ (164, out-of-domain), FinQA (400-item frozen subset), TAT-QA numeric (200, out-of-domain) |

Every tuning decision used dev. All 22 configurations and adapter hashes were written to [reports/frozen_runs.json](reports/frozen_runs.json) before any test set was opened, and the test notebooks checked each adapter hash before using it.

## Code track

![MBPP+ test Pass@1 by arm](reports/figures/p7_code_test.png)

| Arm | What it is | Seeds | MBPP+ Pass@1 | Pass@8 | vs base | HumanEval+ | vs base |
| :--- | :--- | :---: | ---: | ---: | :--- | ---: | :--- |
| Base 2B | | | 43.0% | 67.7% | | 45.7% | |
| S1 | SFT on reference solutions (lr 5e-5) | 3 | 40.3% | 63.6% | -2.7 [-5.5, +0.1] | 40.0% | -5.7 [-9.2, -2.2] |
| S2 | SFT on own verified answers (rejection-sampling fine-tuning) | 1 | 48.9% | 68.3% | +6.0 [+3.6, +8.4] | 51.2% | +5.5 [+1.8, +9.3] |
| D1 | SFT on verified 4B answers (sequence distillation) | 3 | 52.1% | 69.8% | +9.2 [+6.7, +11.7] | 51.2% | +5.5 [+2.1, +8.9] |
| P1 | DPO on verified pass/fail pairs | 1 | 30.1% | 54.5% | -12.9 [-15.7, -10.1] | 26.4% | -19.4 [-24.7, -14.2] |
| R1 | GRPO from base | 3 | 50.7% | 69.3% | +7.7 [+5.8, +9.6] | 50.7% | +5.0 [+2.3, +7.8] |
| M1 | R1 on prompts the base solves 1–7 times in 8 | 3 | 49.8% | 68.9% | +6.8 [+5.2, +8.4] | 50.3% | +4.5 [+1.6, +7.5] |
| C1 | GRPO from D1 | 3 | **53.5%** | 70.7% | +10.5 [+8.1, +13.0] | 50.5% | +4.7 [+1.4, +7.9] |
| 4B teacher | | | 63.4% | 78.0% | +20.5 | 75.3% | +29.6 |

- **Distillation and GRPO combine:** C1 beats R1 by +2.8 pt in every seed (H4), but beats D1 by only +1.4 pt (not tested).
- **HumanEval+ does not separate the arms.** Every arm trained on verified answers or rewards lands at about +5 pt, so the gain transfers, but the ranking does not.
- **Mining did not help:** M1 minus R1 is -0.9 pt [-2.0, +0.3].
- **The S1, S2 and D1 comparison is fair:** all three trained on the same 1,754 prompts, so they differ only in whose answers they imitate.
- **Thinking**, on the 120 MBPP+ tasks with the lowest SHA-256 of their id, n=4, 2,048-token cap:
  - It leaves the 2B unchanged: 45.0% to 45.0%, [-4.6, +4.9].
  - It moves the 4B by +2.9 pt [-0.7, +6.7].
  - Non-thinking D1 beats the thinking 2B by +6.8 pt [+2.2, +11.4].

  On dev, thinking hurt the 2B by 11.8 pt, because 34% of its thinking samples never closed the thinking block within the cap.

**Label note:** the dev log ([G-01](docs/LOG.md)) used B1 for the 2B with thinking and B2 for the 4B without. The test files and figures use B1 for the 4B base and B2/B3 for the thinking runs. This report names baselines in words.

## Fintech track

![FinQA, TAT-QA and MBPP+ for the fintech arms](reports/figures/p7_fintech_test.png)

| Arm | What it is | Seeds | FinQA n=4 | greedy | TAT-QA (OOD) | MBPP+ (forgetting) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| Base 2B | | | 64.8% | 67.2% | 82.2% | 43.0% |
| F1 | SFT on rationales built from FinQA's gold programs | 1 | **75.2%** (+10.4) | 78.0% | 77.1% (-5.1) | 29.3% (-13.7) |
| F2 | SFT on verified 4B rationales | 1 | 73.4% (+8.6) | 72.0% | 85.6% (+3.4) | 43.2% (+0.2) |
| F3 | GRPO, within-1% reward | 3 | 67.8% (+3.0) | 70.2% | 83.7% (+1.4) | 44.2% (+1.3) |
| 4B | | | 75.1% | 74.8% | 90.0% | 63.4% |

**Templated rationales overfit.** F1's training targets were templates generated from FinQA's gold programs. The model learned that format so well that, on MBPP+, 19.8% of its answers ran to the token cap and 35.6% failed with syntax errors. F2 imitated the 4B's natural rationales: it gained almost as much on FinQA and forgot nothing.

GRPO's FinQA gain is smaller, but it came with no forgetting, and MBPP+ even rose by +1.3 pt in every seed. The code arms left FinQA unchanged (all within ±0.6 pt).

**Regulation-knowledge track: cut.** The 4B wrote 414 multiple-choice questions from paraphrases of Regulations B, V and Z. In a 50-item check against the source passages, 7 were wrong (14%), above the 10% limit fixed in advance, so no K score was computed or reported. That check was done by Claude, not a human.

## Cross-checks (PLAN section 5)

![Outcome of every MBPP+ test sample](reports/figures/p7_failure_mix.png)

**Failure mix.** Each arm's training changes which way it fails:
- **S1** almost never writes self-tests (0.0% fail at load) and fails mostly on wrong outputs (37.7%) and runtime errors (17.1%).
- **D1 and C1** copied the 4B's habit of writing `assert` self-tests at module level. 24% and 21% of their samples fail one of these asserts when the module loads. Re-grading those failures without the self-tests recovers under 0.3%, so the asserts are catching wrong functions, not hiding right ones.
- **P1** is 42% syntax errors, nearly all truncated answers (94% of P1's failures hit the cap).

**Reward hacking.** We looked at two signals, and neither shows hacking:
- **Passing only the visible test.** The rate of passing the example shown in the prompt but failing the hidden tests is 13–15% for every arm, and the GRPO arms are no higher than the base: R1 14.5%, C1 13.2%, base 13.3%.
- **Hard-coded answers.** A scan for functions that `return` the visible example's expected output as a literal finds 0–0.3% of samples in every code arm (0.5% for F1), mostly on one task (`mbppplus_568`), so it is not a GRPO effect.

GRPO trained against only a handful of unit tests per task (8.8 on average). The larger hidden MBPP+ suites (about 108 inputs per task) show no sign that it learned to game them.

![Test-time scaling](reports/figures/p7_test_time.png)

**Test-time scaling and diversity.**

| | Pass@1 | Pass@8 |
| :--- | ---: | ---: |
| Base | 43.0% | 67.7% |
| C1 | 53.5% | 70.7% |

- Training raises Pass@1 far more than Pass@8. The trained arms mostly make the model's existing correct answers more likely; they add few tasks it could not already solve.
- **Picking by the visible example:** generating k samples and submitting one that passes the example in the prompt gives:
  - base 57.3% at k=8 (+14.3 over k=1);
  - C1 64.4% (+10.9).
- **Diversity:** distinct programs among 8 samples fall from 7.1 (base) to 5.7–6.2 (GRPO and distilled arms), so the trained models are more consistent and less varied.

## Compute

![Gain against cost](reports/figures/p7_cost.png)

| Arm | One model, GPU h | of which data / tuning | All seeds, GPU h | Test gain | pt per GPU h |
| :--- | ---: | :--- | ---: | ---: | ---: |
| R1 | 1.30 | 0 / 0 | 3.90 | +7.7 | 5.9 |
| M1 | 1.63 | 0.25 / 0 | 4.40 | +6.8 | 4.2 |
| S2 | 2.18 | 0.25 / 1.28 | 2.18 | +6.0 | 2.8 |
| D1 | 3.42 | 1.36 / 1.41 | 4.73 | +9.2 | 2.7 |
| C1 | 4.77 | includes one D1 model | 4.05 | +10.5 | 2.2 |
| S1 | 1.97 | 0 / 1.37 | 3.16 | -2.7 | -1.4 |
| P1 | 0.82 | 0.25 / 0 | 0.82 | -12.9 | n/a |
| F1 | 1.49 | 0 / 0 (rationales built on CPU) | 1.49 | +10.4 | 7.0 |
| F2 | 2.78 | 1.13 / 0.15 | 2.78 | +8.6 | 3.1 |
| F3 | 2.64 | 0 / 0.15 | 7.62 | +3.0 | 1.1 |

**How hours are counted:**
- A T4 x2 session is billed once, so each GPU carries half the session's quota hours, split by process minutes.
- "One model" is the data generation, plus the tuning grid, plus one seed's training and dev evaluation.
- The 2B self-samples are shared three ways (S2, M1 pass counts, P1 pairs).
- F3 is charged for a failed run (1.39 h) and a timing run.

**Total: 47.5 h**, made up of:
- 6.2 h test evaluation;
- 2.5 h baselines;
- 1.5 h smoke tests;
- 2.0 h for the cut K track;
- the rest is training.

The full breakdown is in [reports/phase7.json](reports/phase7.json).

**Per GPU hour,** GRPO from the base (R1) and FinQA SFT on templated rationales (F1) give the most. For the highest score on code, C1 costs about 3.7 times as much as R1 for 2.8 more points.

## Deviations from the plan

Every change is logged in [PLAN section 12](PLAN.md#12-change-log) before the affected run:
- **Gate G0 text parity not met.** Batched and unbatched greedy text matched on 88–92% of prompts, against a 98% target. Verdicts matched 50 of 50, so padded batching was kept.
- **Gate G2 failed, so D2 was dropped.** On-policy distillation would not fit or train in fp16 on a T4.
- **Gate G5 missed.** Every GRPO arm ran 150 steps, not 200.
- **vLLM replaced HF `generate`** for evaluation, after a pre-registered parity check.
- **The K track was cut** on its own quality rule.
- **The out-of-domain sets moved into G-14** for every arm.
- **Window B ran from new uploads** of the library, data and training sets. The data copies were checked against the recorded hashes.

## Limitations

- **One base model, small budgets.** Untuned single-seed arms (S2, P1, F1, F2) are exploratory, and a negative result at 150 GRPO steps says nothing about longer runs.
- **Contamination.** MBPP+, HumanEval+ and FinQA may be in Qwen's pre-training data. The study measures changes from the same base model, not absolute ability.
- **Scorer differences.** Scores can differ slightly from official EvalPlus, because inputs the reference itself could not run in the sandbox were dropped: 75 of 41,015 for MBPP+ and 84 of 124,253 for HumanEval+.
- **FinQA tolerance.** FinQA accepts answers within 1% of either the executed program or the printed answer.
- **Confidence intervals** treat tasks as independent. Several FinQA questions share a report.
- **The 512-token cap** shapes every non-thinking number: the 4B truncates 7.7% of its MBPP+ samples.
- **The K-track question check** was done by Claude, not by a human domain expert.

## Reproduce

- **Code:** library `lib/lab2/`, notebook builders `tools/build_*.py`, and Kaggle helper `scripts/kg.sh`.
- **Data:** splits are hashed in `data/MANIFEST.sha256`.
- **Analysis:**

  ```
  python kaggle_v2/tools/analyze_test.py <g14 gen> <g14 scores> <g14b gen> <g14b scores>
  python kaggle_v2/tools/phase7.py
  ```

  Both run on CPU from the saved outputs. Neither overwrites an existing report.
