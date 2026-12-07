# Local LLM Lab

## Teaching a 2B model to write verified code on 47.5 free GPU hours

We post-trained **Qwen3.5-2B** with five methods: fine-tuning on reference solutions, fine-tuning on its own verified answers, distillation from a 4B teacher, preference learning and reinforcement learning from unit tests. Everything ran on free Kaggle T4 GPUs. Every configuration was frozen before the test sets were opened, and each one was then evaluated once. The best recipe, distillation followed by GRPO, lifts MBPP+ Pass@1 from **43.0% to 53.5%**. That closes about half of the gap to the 4B teacher (63.4%).

| Student | Teacher | Compute | Test sets | Result |
| :--- | :--- | :--- | :--- | :--- |
| Qwen3.5-2B, LoRA r16 | Qwen3.5-4B, non-thinking | 47.5 T4 GPU hours, free tier | MBPP+, HumanEval+, FinQA, TAT-QA | 22 frozen runs, 5 pre-registered claims |

![MBPP+ test Pass@1 by training method](kaggle_v2/reports/figures/p7_code_test.png)

## Highlights

- **Distillation, then GRPO, is the best 2B recipe.** C1 reaches 53.5% on MBPP+, +10.5 points over the base model. It beats GRPO alone in all three seeds.
- **Whose answers you imitate matters more than whether you imitate.** Fine-tuning on MBPP's human reference solutions did not help (-2.7 pt). Fine-tuning on the 4B's *verified* answers gained +9.2 pt.
- **GRPO with a pass/fail unit-test reward is the best buy:** +7.7 pt for 1.3 GPU hours, the most gain per GPU hour of any code method.
- **The gains transfer and cost nothing elsewhere.** Trained arms gain about +5 pt on HumanEval+, which was never trained on, and leave FinQA unchanged.
- **On fintech, SFT beats RL.** SFT on FinQA rationales reaches the 4B's level. Templated rationales, however, made the model forget how to code (-13.7 pt on MBPP+).
- **Negative results are reported too.** DPO collapsed, mining did not help, and thinking mode did not help the 2B. The regulation-knowledge track was cut by its own quality rule.

### Pre-registered comparisons

These five comparisons were fixed before any run. They use the test set, a paired bootstrap over tasks and Holm correction across the five.

| | Comparison | Gain [95% CI] | Holm p | Same sign in all 3 seeds | Verdict |
| :--- | :--- | :--- | ---: | :---: | :--- |
| H1 | SFT on reference solutions (S1) vs base | -2.7 pt [-5.5, +0.1] | 0.062 | yes | not shown |
| H2 | Distillation from verified 4B answers (D1) vs S1 | **+11.9 pt** [+8.9, +14.9] | <0.001 | yes | holds |
| H3 | GRPO from base (R1) vs base | **+7.7 pt** [+5.8, +9.6] | <0.001 | yes | holds |
| H4 | GRPO from D1 (C1) vs R1 | **+2.8 pt** [+0.4, +5.3] | 0.040 | yes | holds |
| H5 | GRPO on FinQA (F3) vs base | **+3.0 pt** [+1.1, +4.8] | 0.005 | yes | holds |

H1–H4 use MBPP+ Pass@1 (378 tasks, 8 samples each). H5 uses FinQA accuracy (400 questions, 4 samples each).

---

## Repository at a glance

```text
kaggle_v2/              The current study. Start here.
  README.md             Beginner's guide: concepts, code map, step-by-step learning path
  PLAN.md  STEPS.md     The plan (questions, arms, budget, gates) and its ordered steps
  REPORT.md             Full report
  lib/lab2/             Shared library: verifier, generation, SFT, DPO, GRPO, statistics
  tools/                Notebook generators (build_*.py) and analysis scripts
  kernels/              Generated Kaggle notebooks, one folder per session
  data/                 Frozen, hashed datasets (read-only)
  train_sets/           Training sets built from verified samples
  adapters/             Configs and hashes of the 22 frozen runs
  reports/              Result JSON files and figures
  docs/LOG.md           Session-by-session log with every metric
  blog/                 Eight-post write-up
  release/              Released adapter and model card
kaggle/                 v1 study (closed; kept as history)
src/llm_lab/            First local-GPU prototype
docs/                   v1 proposal, plans, experiment log and blog
reports/                v1 results and figures
AGENTS.md               Lab rules every experiment follows
```

`notebooks/`, `configs/`, `scripts/`, `tests/` and `scratch/` belong to the local prototype.

## Why there is a v2

The first study (v1) reported a +17.9 point gain from GRPO. An audit before v2 found five problems, and each one could change a conclusion. Each became a design rule for v2.

| v1 problem | v2 rule |
| :--- | :--- |
| The 4B ran in thinking mode and the 2B did not | `enable_thinking` has no default; every config and result records it |
| The model's code ran in the same process as its tests | Expected outputs never enter the candidate's process |
| 100 test tasks gave about ±6 pt intervals | 378 MBPP+ tasks, paired bootstrap, Holm correction |
| One seed per arm; the first GRPO seed was the luckiest | Three seeds for every headline arm; a claim needs the same sign in each |
| No transfer to HumanEval; a weak SFT baseline | HumanEval+ is a headline metric; completion-only SFT with a tuned learning rate |

Details: [What v1 got wrong](kaggle_v2/blog/01_what_v1_got_wrong.md) and the [v1 errata](docs/EXPERIMENT_LOG.md#v1-errata-logged-2026-11-30-found-while-designing-v2-v1-is-closed-and-was-not-re-run).

## How the lab works

![Kaggle v2 experiment flow](kaggle_v2/docs/diagrams/v2-flow.svg)

**One question, two domains.** *Given about 60 free GPU hours, what improves a 2B model most: imitating data, imitating its own verified answers, imitating a larger model, learning from preferences, or learning from rewards?* Code is the main track, where every method runs. Fintech tests whether the same methods carry over to a new domain.

**The rules every run follows.**

- **Frozen data.** Splits are made once, hashed in [`MANIFEST.sha256`](kaggle_v2/data/MANIFEST.sha256) and never edited. Training data is deduplicated against every test set.
- **Tune on dev, test once.** All 22 configurations and adapter hashes went into [`frozen_runs.json`](kaggle_v2/reports/frozen_runs.json) before any test set was opened.
- **A verifier that is hard to fool.** Generated code runs in a sandboxed child process that never sees the expected answers. Each notebook first runs 29 attack cases, such as fake success messages, early exits and reading the test file, and all of them must fail.
- **One reward term.** All unit tests pass (code), or the answer is within 1% of gold (FinQA). No reward shaping.
- **Gates.** Measured checks decide the plan before money is spent. For example, G1 required the teacher to beat the student by at least 8 points.

**One session, one loop.** Each GPU session is a Kaggle notebook. Its life cycle:

1. **Generate** the notebook from a Python builder: `tools/build_*.py` writes `kernels/<session>/`.
2. **Push** it with `scripts/kg.sh push`. It runs on 2 T4 GPUs with internet off, and each GPU works through its own queue of jobs (`lab2.session`).
3. **Pull** the outputs to a new folder; nothing is overwritten.
4. **Score** on CPU. A twin notebook (`*-score`, built by `tools/build_score.py`) runs every answer in the sandbox.
5. **Log** the hours and metrics in [docs/LOG.md](kaggle_v2/docs/LOG.md), apply the gate, and plan the next session.

## The workflow, notebook by notebook

![Kaggle v2 sessions in the order they ran](kaggle_v2/docs/diagrams/v2-sessions.svg)

The study ran as 18 GPU notebooks and a few CPU notebooks over six days (2026-12-01 to 12-06). Each row links to the generated notebooks.

| Stage | Notebooks | GPU h | What it did | What we learned or decided |
| :--- | :--- | ---: | :--- | :--- |
| **0. Cache** | [startup-cache](kaggle_v2/kernels/v2-startup-cache/), [hello](kaggle_v2/kernels/v2-hello/), [vllm-wheels](kaggle_v2/kernels/v2-vllm-wheels/) | CPU | Pinned packages and both models (about 14 GB) cached as Kaggle datasets | GPU notebooks can run offline |
| **1. Data** | [data-fetch](kaggle_v2/kernels/v2-data-fetch/), [data-audit](kaggle_v2/kernels/v2-data-audit/) | CPU | Pinned downloads; every reference solution run in the sandbox; leakage audit, splits and hashes | Test sets frozen and read-only |
| **G-00 Smoke** | [g00-smoke](kaggle_v2/kernels/v2-g00-smoke/), [g00b-smoke](kaggle_v2/kernels/v2-g00b-smoke/) | 1.5 | Verifier attacks, batching parity, distillation and GRPO timing, vLLM trial | 29 of 29 attacks blocked. On-policy distillation dropped (G2). GRPO cut to 150 steps (G5). vLLM about 6x faster |
| **G-01 Baselines** | [g01-baselines](kaggle_v2/kernels/v2-g01-baselines/) | 2.5 | 2B and 4B with thinking on and off, code and FinQA, on dev | 4B leads by +17.8 pt and becomes the teacher (G1). Thinking hurts the 2B (-11.8 pt) |
| **G-02 Samples** | [g02-samples](kaggle_v2/kernels/v2-g02-samples/) | 3.2 | 8 answers per training prompt from the 2B, 4 from the 4B; verified on CPU | 1,754 prompts shared by S1, S2 and D1 (G3); 1,263 DPO pairs; 1,565 FinQA rationales |
| **G-03 Imitation** | [g03-imitation](kaggle_v2/kernels/v2-g03-imitation/), [g03b-imitation](kaggle_v2/kernels/v2-g03b-imitation/) | 6.7 | S1, S2 and D1 at three learning rates each, plus DPO (P1) | Winners frozen by dev score. Training on the 4B's answers leads (+6.6 pt on dev) |
| **G-05 to G-07 GRPO** | [g05-r1](kaggle_v2/kernels/v2-g05-r1/), [g06-grpo](kaggle_v2/kernels/v2-g06-grpo/), [g07-m1](kaggle_v2/kernels/v2-g07-m1/) | 8.1 | GRPO from base (R1), and on prompts of medium difficulty (M1), 3 seeds each | Both gain; mining adds nothing over R1 |
| **G-08 to G-10 Seeds and C1** | [g08-seeds](kaggle_v2/kernels/v2-g08-seeds/), [g09-c1](kaggle_v2/kernels/v2-g09-c1/), [g10-grpo](kaggle_v2/kernels/v2-g10-grpo/) | 6.5 | Seeds 43 and 44 for S1 and D1; GRPO starting from D1 (C1) | C1 is the best arm on dev (57.1%, seed 42) |
| **G-10 to G-13 Fintech** | [g10t-timing](kaggle_v2/kernels/v2-g10t-timing/), [g11-f3](kaggle_v2/kernels/v2-g11-f3/), [g12-fin-sft](kaggle_v2/kernels/v2-g12-fin-sft/), [g13-f3-k](kaggle_v2/kernels/v2-g13-f3-k/) | 12.8 | FinQA GRPO (F3, 3 seeds), FinQA SFT (F1, F2), regulation-knowledge track | F3's first run ran out of memory, so the wrapper was fixed and the run repeated. K track cut: 7 of 50 questions were wrong |
| **Freeze** | [`tools/freeze.py`](kaggle_v2/tools/freeze.py) | CPU | 22 configs and adapter hashes recorded | Nothing can be retuned after this |
| **G-14, G-15 Test** | [g14-test-code](kaggle_v2/kernels/v2-g14-test-code/), [g14b-fin-g15](kaggle_v2/kernels/v2-g14b-fin-g15/) | 6.2 | Every arm, once, on MBPP+, HumanEval+, FinQA and TAT-QA | H2–H5 hold; H1 not shown |
| **Analysis** | [`analyze_test.py`](kaggle_v2/tools/analyze_test.py), [`phase7.py`](kaggle_v2/tools/phase7.py) | CPU | Statistics, cross-checks, figures | This report, the blog and the release |

Every GPU notebook has a CPU scoring twin with the same name and `-score` added (for example [g05-score](kaggle_v2/kernels/v2-g05-score/)). Plan changes were written to [PLAN section 12](kaggle_v2/PLAN.md#12-change-log) before the affected run.

---

## Report

### Code: what each method buys

| Arm | Method | Seeds | MBPP+ Pass@1 | Pass@8 | vs base | HumanEval+ (OOD) | vs base |
| :--- | :--- | :---: | ---: | ---: | :--- | ---: | :--- |
| Base 2B | | | 43.0% | 67.7% | | 45.7% | |
| S1 | SFT on human reference solutions | 3 | 40.3% | 63.6% | -2.7 | 40.0% | -5.7 |
| S2 | SFT on its own verified answers | 1 | 48.9% | 68.3% | +6.0 | 51.2% | +5.5 |
| D1 | SFT on verified 4B answers (distillation) | 3 | 52.1% | 69.8% | +9.2 | 51.2% | +5.5 |
| P1 | DPO on pass/fail pairs | 1 | 30.1% | 54.5% | -12.9 | 26.4% | -19.4 |
| R1 | GRPO from base, unit-test reward | 3 | 50.7% | 69.3% | +7.7 | 50.7% | +5.0 |
| M1 | R1 on medium-difficulty prompts | 3 | 49.8% | 68.9% | +6.8 | 50.3% | +4.5 |
| **C1** | **GRPO from D1** | 3 | **53.5%** | 70.7% | **+10.5** | 50.5% | +4.7 |
| 4B teacher | | | 63.4% | 78.0% | +20.5 | 75.3% | +29.6 |

- **The source of the answers matters.** S1, S2 and D1 trained on the same 1,754 prompts. The only difference is who wrote the answers: a human, the 2B itself (verified), or the 4B (verified).
- **Imitation and RL add up.** C1 beats R1 in every seed.
- **Gains transfer, rankings do not.** Every arm trained on verified answers or rewards gains about +5 pt on HumanEval+.
- **Mining did not help.** M1 minus R1 is -0.9 pt [-2.0, +0.3].
- **Thinking does not help the 2B.** On 120 tasks, the 2B scores 45.0% with thinking on and with it off. On dev, 34% of its thinking runs never finish thinking within 2,048 tokens.

### Fintech: skill transfers, and so can forgetting

![FinQA, TAT-QA and MBPP+ for the fintech arms](kaggle_v2/reports/figures/p7_fintech_test.png)

| Arm | Method | Seeds | FinQA | TAT-QA (OOD) | MBPP+ (forgetting) |
| :--- | :--- | :---: | ---: | ---: | ---: |
| Base 2B | | | 64.8% | 82.2% | 43.0% |
| F1 | SFT on templated rationales from FinQA's gold programs | 1 | **75.2%** (+10.4) | 77.1% (-5.1) | 29.3% (-13.7) |
| F2 | SFT on verified 4B rationales | 1 | 73.4% (+8.6) | 85.6% (+3.4) | 43.2% (+0.2) |
| F3 | GRPO, answer within 1% of gold | 3 | 67.8% (+3.0) | 83.7% (+1.4) | 44.2% (+1.3) |
| 4B | | | 75.1% | 90.0% | 63.4% |

F1 learned its template too well. On code, 36% of its answers had syntax errors and 20% ran to the token cap. F2 imitated the 4B's natural reasoning, gained almost as much and forgot nothing. GRPO gained less, but it never hurt another skill.

### Did the model cheat?

![Outcome of every MBPP+ test sample](kaggle_v2/reports/figures/p7_failure_mix.png)

- **No sign of reward hacking.** GRPO trained on about 9 unit tests per task. It was then graded on hidden suites of about 108 inputs per task. The share of answers that pass the example in the prompt but fail the hidden tests is the same for GRPO and base (13–15%). Hard-coded answers appear in at most 0.3% of code samples.
- **Training changes how a model fails.** D1 and C1 copied the 4B's habit of writing `assert` self-tests. Removing those asserts recovers under 0.3% of the failures they cause, so they catch wrong functions rather than hide right ones. DPO's failures are 94% truncated answers.
- **Dev predicted test.** The dev scores rank the arms in nearly the same order as the test scores ([figure](kaggle_v2/blog/figures/b8_dev_vs_test.png)).

### Train or sample?

![Test-time scaling](kaggle_v2/reports/figures/p7_test_time.png)

Training raises Pass@1 far more than Pass@8 (base 67.7%, C1 70.7%). The trained models mostly make answers they could already find more likely; they add few new solvable tasks. The two approaches combine: generating 8 answers and submitting one that passes the visible example gives 57.3% for the base and 64.4% for C1.

### What it cost

![Gain against cost](kaggle_v2/reports/figures/p7_cost.png)

| Arm | GPU h for one model, including data and tuning | Test gain | Points per GPU h |
| :--- | ---: | ---: | ---: |
| R1 GRPO | 1.30 | +7.7 | **5.9** |
| M1 mined GRPO | 1.63 | +6.8 | 4.2 |
| S2 self-imitation | 2.18 | +6.0 | 2.8 |
| D1 distillation | 3.42 | +9.2 | 2.7 |
| C1 distillation + GRPO | 4.77 | **+10.5** | 2.2 |
| F1 FinQA SFT | 1.49 | +10.4 | 7.0 |

The 47.5 GPU hours split into about 32 for training, 3.2 for sampling training answers, 6.2 for test evaluation, 2.6 for baselines and checks, 1.5 for smoke tests and 2.0 for the cut K track. If the budget is tight, use GRPO from the base. If you want the best score, add distillation first; it costs about 3.7 times as much for +2.8 pt.

### What did not work

- **DPO** (one untuned run) collapsed into overlong answers: -12.9 pt.
- **Mining** medium-difficulty prompts did not beat plain GRPO with three seeds.
- **On-policy distillation** did not fit or train in fp16 on a T4 (gate G2).
- **Regulation knowledge (K track)**: 14% of the 4B-written questions were wrong, above the 10% limit fixed in advance, so no score was reported.

### Released model

The best 2B configuration, C1 seed 42 (chosen on dev), is packaged as one rank-32 LoRA adapter with a model card: [`kaggle_v2/release/qwen3.5-2b-code-c1/`](kaggle_v2/release/qwen3.5-2b-code-c1/README.md).

### Limitations

- One base model family and small budgets. Single-seed arms (S2, P1, F1, F2) are exploratory.
- MBPP+, HumanEval+ and FinQA may be in Qwen's pre-training data. We measure changes from the same base model, not absolute ability.
- Every non-thinking score is under a 512-token cap; the 4B truncates 7.7% of its MBPP+ answers.
- Our sandboxed scorer can differ slightly from official EvalPlus.
- Confidence intervals treat tasks as independent, but some FinQA questions share a report.

The full analysis is in the [report](kaggle_v2/REPORT.md), with every session in the [log](kaggle_v2/docs/LOG.md).

---

## Learn from this lab

[kaggle_v2/README.md](kaggle_v2/README.md) is a beginner's guide. It explains each method in plain words and maps every stage to the code that runs it, the result it produced and the blog post that discusses it. The [blog series](kaggle_v2/blog/README.md) covers the same ground as eight short posts:

1. [What v1 got wrong](kaggle_v2/blog/01_what_v1_got_wrong.md)
2. [A verifier that is harder to fool](kaggle_v2/blog/02_a_verifier_harder_to_fool.md)
3. [SFT done properly](kaggle_v2/blog/03_sft_done_properly.md)
4. [Distillation](kaggle_v2/blog/04_distillation.md)
5. [DPO and GRPO](kaggle_v2/blog/05_dpo_and_grpo.md)
6. [Mining, with enough seeds](kaggle_v2/blog/06_mining_with_enough_seeds.md)
7. [Fintech: skill, knowledge, retrieval](kaggle_v2/blog/07_fintech_skill_knowledge_retrieval.md)
8. [What was worth the GPU hours](kaggle_v2/blog/08_what_was_worth_the_gpu_hours.md)

## Reproduce

The result files in [`kaggle_v2/reports/`](kaggle_v2/reports/) are the study's outputs, so you can read them directly. Rebuilding them runs on CPU, but it needs the pulled Kaggle outputs in `kaggle_v2/outputs/` (about 6 GB, not in git). The scripts refuse to overwrite an existing report:

```bash
python kaggle_v2/tools/analyze_test.py <g14 gen> <g14 scores> <g14b gen> <g14b scores>
python kaggle_v2/tools/phase7.py
```

To rerun a session on Kaggle, you need the Kaggle CLI and a phone-verified account:

```bash
bash kaggle_v2/scripts/kg.sh lib                      # upload the shared library
python kaggle_v2/tools/build_grpo.py v2-g05-r1 "v2 G05 R1" r1:42 r1:43
bash kaggle_v2/scripts/kg.sh push v2-g05-r1
bash kaggle_v2/scripts/kg.sh pull v2-g05-r1           # new timestamped folder
```

## History: v1 and the local prototype

v2 is the second pass at this question.

- **Local prototype** (`src/llm_lab/`, 8 GB RTX 2060 SUPER, 4-bit). It validated the pipeline, but its MBPP prompt was flawed.
- **v1** (`kaggle/`, 23.8 GPU hours). It reported GRPO +14.8 pt over three seeds on 100 MBPP tasks.

v1's 2B-vs-4B comparisons mixed model size with thinking mode, and its numbers are not comparable with v2: the data, verifier and prompts all differ. Its record is kept in [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md), [reports/final_results.md](reports/final_results.md) and the [v1 blog](docs/blog/README.md).

Lab rules: [AGENTS.md](AGENTS.md). License: [MIT](LICENSE).
