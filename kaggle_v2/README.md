# Kaggle v2: a beginner's guide to the lab

This folder is a complete, small-scale LLM post-training study. We took a 2B model, tried five ways to make it better at writing Python, measured each one honestly, and wrote everything down. This guide explains the lab step by step: the ideas, the code that runs each step, and what each step found.

**Who it is for:** you know Python and basic machine learning, but you have not post-trained a language model before.

**What you will learn:**
- how SFT, distillation, DPO and GRPO differ, and when each one is worth its GPU time;
- how to evaluate a model so the numbers can be trusted: a frozen test set, a sandboxed verifier, seeds and confidence intervals;
- how to run a multi-day study on free Kaggle GPUs with no internet in the notebooks.

The results are in the [root README](../README.md) and the [full report](REPORT.md).

## 1. The question in one minute

> Given about 60 free GPU hours, what improves a 2B model most: imitating data, imitating its own verified answers, imitating a larger model, learning from preferences, or learning from rewards? Do the gains combine, and do they transfer?

- **Student:** Qwen3.5-2B. **Teacher:** Qwen3.5-4B.
- **Main task:** write a Python function that passes hidden unit tests (MBPP+).
- **Second task:** answer numeric questions about financial reports (FinQA), to see whether the same methods carry over to another domain.

**Short answer:** imitate a stronger model's *verified* answers, then run GRPO on top. On a tight budget, GRPO alone gives the most per GPU hour.

## 2. Concepts you need

| Term | Plain meaning | Where in this lab |
| :--- | :--- | :--- |
| **Post-training** | Training a model that is already pre-trained, to improve one skill | Everything here |
| **LoRA** | Train small add-on matrices instead of all the weights. Cheap enough for a T4 GPU | r=16 on every linear layer |
| **SFT** (supervised fine-tuning) | Show the model a prompt and a good answer, and train it to reproduce the answer | S1, S2, D1, F1, F2 |
| **Completion-only loss** | During SFT, only the answer tokens count toward the loss, not the prompt | [`lib/lab2/sft.py`](lib/lab2/sft.py) |
| **RFT** (rejection-sampling fine-tuning) | Sample many answers from the model itself, keep only those that pass the tests, and train on them | S2 |
| **Sequence distillation** | The same, but the answers come from a bigger teacher model | D1 (code), F2 (FinQA) |
| **On-policy distillation** | The teacher scores the student's own tokens. It did not fit in fp16 on a T4, so it was dropped | D2 (dropped at gate G2) |
| **DPO** | Train on pairs of answers, one good and one bad, to prefer the good one | P1 |
| **GRPO** | RL without a value model. Sample a group of answers (G=8) for each prompt, reward each one (1 if all tests pass), and make the above-average answers more likely | R1, M1, C1, F3 |
| **Hard-example mining** | Train only on prompts the model sometimes solves. Those groups have mixed rewards, so they carry signal | M1 |
| **Thinking mode** | Qwen3.5 can write a long reasoning block before answering. We record it explicitly for every run | B1–B3 baselines |
| **Pass@k** | Chance that at least one of k sampled answers passes. Pass@1 is the headline | All code results |
| **Dev vs test** | Dev is used for every decision. Test is opened once, at the end | `data/code_dev.jsonl`, `data/code_test_*.jsonl` |
| **Paired bootstrap CI** | Resample tasks many times to get a 95% interval for "method A minus method B" | [`lib/lab2/stats.py`](lib/lab2/stats.py) |
| **Holm correction** | Testing five claims makes one lucky win likely; Holm tightens the bar to account for that | Headline claims H1–H5 |
| **Seeds** | Rerunning with a different random seed. One seed can be lucky, so headline arms get three | 42, 43, 44 |
| **Gate** | A measured go or no-go check that changes the plan before more money is spent | G0–G5 in [PLAN.md](PLAN.md#9-gates) |
| **OOD** (out of domain) | A test set from a different source, to check that a gain transfers | HumanEval+ (code), TAT-QA (fintech) |
| **Forgetting** | Training on one skill can damage another | MBPP+ score of the fintech arms |

## 3. Map of this folder

### 3.1 Folders

| Folder | What is inside | In git | Start with |
| :--- | :--- | :---: | :--- |
| *(top level)* | This guide, [PLAN.md](PLAN.md) (question, arms, budget, gates, change log), [STEPS.md](STEPS.md) (ordered checklist), [REPORT.md](REPORT.md) (full results) | yes | PLAN.md sections 1 and 5 |
| [lib/lab2/](lib/lab2/) | The shared Python library. Every notebook mounts it and imports it: verifier, generation, SFT, DPO, GRPO, statistics | yes | `verifier.py`, `generate.py` |
| [tools/](tools/) | `build_*.py` write the Kaggle notebooks. `freeze.py`, `analyze_test.py` and `phase7.py` do the analysis on CPU | yes | `nb.py`, `build_grpo.py` |
| [kernels/](kernels/) | 40 generated notebooks, one folder per Kaggle session (a `.ipynb` and its `kernel-metadata.json`). Never edited by hand; regenerated from `tools/` | yes | [table 3.2](#32-notebooks-in-kernels) |
| [scripts/](scripts/) | `kg.sh` uploads datasets, pushes notebooks, waits for and pulls runs. `showlog.py` prints the tail of a pulled log | yes | `kg.sh` header |
| [data/](data/) | Frozen datasets: code train, dev and test, FinQA, TAT-QA, regulation text, plus `audit.json` and `MANIFEST.sha256`. **Read-only** | yes | `audit.json` |
| [train_sets/](train_sets/) | Training files built from verified samples: `s1`, `s2`, `d1`, `p1` (pairs), `f1`, `f2`, and the base pass counts that define M1's pool | yes | one row of `d1.jsonl` |
| [adapters/](adapters/) | For each of the 22 frozen runs: the LoRA config and `experiment_meta.json` (parent checkpoint, hyperparameters, hashes). The weights are a Kaggle dataset | yes, without weights | `v2_c1_seed42/` |
| `outputs/` | Raw pulls of every Kaggle run: generations, scores, logs, summaries. One timestamped folder per pull, never overwritten | no (about 6 GB) | `summary.json` in any pull |
| [reports/](reports/) | Result files: `g01.json` (baselines), `frozen_runs.json` (the freeze), `test_results.json` (test), `phase7.json` (cross-checks), and `figures/` | yes | `test_results.json` |
| [docs/](docs/) | [LOG.md](docs/LOG.md), with one section per session (hours, metrics, surprises), and `diagrams/` (Archify sources, HTML and SVG) | yes | LOG.md Phase 2 |
| [blog/](blog/README.md) | Eight posts, plus `figures/` (matplotlib) and `diagrams/` (the verifier diagram) | yes | post 1 |
| [release/](release/qwen3.5-2b-code-c1/README.md) | The released rank-32 adapter: model card, config and provenance | yes, without weights | the model card |

### 3.2 Notebooks in kernels

Listed in the order they ran. "Built by" is the generator in `tools/`. Each GPU session generates text only; its **scoring twin** is a CPU notebook built by `build_score.py`, which runs every answer in the sandbox. All GPU notebooks run on 2 x T4 with internet off. GPU hours come from [docs/LOG.md](docs/LOG.md).

**Setup and data (CPU, no GPU quota)**

| Notebook | Built by | What it does | Result |
| :--- | :--- | :--- | :--- |
| [v2-startup-cache](kernels/v2-startup-cache/) | `build_phase0.py` | Internet on. Downloads the pinned wheels and the 2B and 4B weights (about 14 GB) once | A cache that every later notebook mounts |
| [v2-hello](kernels/v2-hello/) | `build_phase0.py` | Internet off. Imports the library, installs wheels offline, runs the verifier checks, loads the 2B | Phase 0 done |
| [v2-vllm-wheels](kernels/v2-vllm-wheels/) | `build_vllm_wheels.py` | Internet on. Downloads vLLM wheels for a separate virtual environment | Wheels for the vLLM trial |
| [v2-data-fetch](kernels/v2-data-fetch/) | `build_data_fetch.py` | Internet on. Downloads the raw sources at pinned versions and records their SHA-256. Executes nothing | Raw data with hashes |
| [v2-data-audit](kernels/v2-data-audit/) | `build_data_audit.py` | Internet off. Converts the sets, runs every reference solution in the sandbox, removes leakage, splits and hashes | `data/` and `MANIFEST.sha256` |
| [v2-mount-check](kernels/v2-mount-check/) | `build_mount_check.py` | Checks that the second Kaggle account can mount every input that window B needs. Not an experiment | All mounts found |

**GPU sessions**

| Session | Notebook | Built by | GPU h | What it does | Result | Scoring twin |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| G-00 | [v2-g00-smoke](kernels/v2-g00-smoke/) | `build_g00.py` | 1.07 | Verifier attacks, batching parity, on-policy distillation and GRPO timing, vLLM trial | Gates G0, G2 and G5 decided | none |
| G-00b | [v2-g00b-smoke](kernels/v2-g00b-smoke/) | `build_g00b.py` | 0.42 | Second vLLM attempt, fp16 gradient diagnostic, weight-loading speed | vLLM works, about 6x faster | none |
| G-01 | [v2-g01-baselines](kernels/v2-g01-baselines/) | `build_g01.py` | 2.52 | 2B and 4B, thinking on and off, code and FinQA, on dev; vLLM checked against HF `generate` | 4B chosen as teacher (G1); thinking hurts the 2B | [v2-g01-score](kernels/v2-g01-score/), [v2-g01-score-fn](kernels/v2-g01-score-fn/) (an independent second scoring; all verdicts agreed) |
| G-02 | [v2-g02-samples](kernels/v2-g02-samples/) | `build_g02.py` | 3.23 | 8 answers per training prompt from the 2B; 4 per code prompt and 2 per FinQA prompt from the 4B | 1,754 shared prompts (G3); input to `build_sets.py` | [v2-g02-score](kernels/v2-g02-score/) |
| G-03 | [v2-g03-imitation](kernels/v2-g03-imitation/) | `build_g03.py` | 5.29 | S1, S2 and D1 at three learning rates each; the merge check | Hit its 5 h deadline; three steps were skipped | [v2-g03-score](kernels/v2-g03-score/) |
| G-03b | [v2-g03b-imitation](kernels/v2-g03b-imitation/) | `build_g03b.py` | 1.40 | Exactly the skipped steps, with unchanged IDs, plus P1 (DPO) | Winners frozen: S1 5e-5, S2 2e-4, D1 2e-4 | [v2-g03b-score](kernels/v2-g03b-score/) |
| G-05 | [v2-g05-r1](kernels/v2-g05-r1/) | `build_grpo.py` | 2.60 | GRPO from base (R1), seeds 42 and 43 | Dev +3.6 and +4.9 pt over base | [v2-g05-score](kernels/v2-g05-score/) |
| G-06 | [v2-g06-grpo](kernels/v2-g06-grpo/) | `build_grpo.py` | 2.61 | R1 seed 44; mined GRPO (M1) seed 42 | R1 averages +3.9 pt on dev over 3 seeds | [v2-g06-score](kernels/v2-g06-score/) |
| G-07 | [v2-g07-m1](kernels/v2-g07-m1/) | `build_grpo.py` | 2.85 | M1 seeds 43 and 44 | M1 is +0.6 pt over R1 on dev, inside seed noise | [v2-g07-score](kernels/v2-g07-score/) |
| G-08 | [v2-g08-seeds](kernels/v2-g08-seeds/) | `build_g08.py` | 2.45 | S1 and D1 seeds 43 and 44, with the G-03 winners | Three seeds for both | [v2-g08-score](kernels/v2-g08-score/) |
| G-10 | [v2-g10-grpo](kernels/v2-g10-grpo/) | `build_grpo.py` | about 2.8 | C1 (GRPO from D1) seed 42; F3 seed 42 | C1 57.1% on dev. F3 ran out of memory at step 0 (wrapper bug, fixed) | [v2-g10-score](kernels/v2-g10-score/) |
| G-10t | [v2-g10t-timing](kernels/v2-g10t-timing/) | `build_timing.py` | about 0.33 | Times F3 and FinQA SFT after the fix. Not an experiment | 98.9 s per step; F3 keeps 150 steps | none |
| G-09 | [v2-g09-c1](kernels/v2-g09-c1/) | `build_grpo.py` | about 2.7 | C1 seeds 43 and 44 (second account) | Three C1 seeds | [v2-g09-score](kernels/v2-g09-score/) |
| G-11 | [v2-g11-f3](kernels/v2-g11-f3/) | `build_grpo.py` | 4.05 | F3 (FinQA GRPO) seeds 42 and 43 | Two of three F3 seeds done | [v2-g11-score](kernels/v2-g11-score/) |
| G-12 | [v2-g12-fin-sft](kernels/v2-g12-fin-sft/) | `build_g12.py` | 2.99 | F1 (templated rationales) and F2 (4B rationales), same 1,565 prompts | Both near the 4B on FinQA dev | [v2-g12-score](kernels/v2-g12-score/) |
| G-13 | [v2-g13-f3-k](kernels/v2-g13-f3-k/) | `build_g13.py` | 4.07 | F3 seed 44; the 4B writes regulation questions, then K0–K3 | K track cut: 7 of 50 questions wrong | [v2-g13-score](kernels/v2-g13-score/) |
| G-14 | [v2-g14-test-code](kernels/v2-g14-test-code/) | `build_test.py` | 2.68 | Every code arm, once, on MBPP+ and HumanEval+; checks each adapter hash first | H2–H4 hold | [v2-g14-score](kernels/v2-g14-score/) |
| G-14b, G-15 | [v2-g14b-fin-g15](kernels/v2-g14b-fin-g15/) | `build_test.py` | 3.56 | Every fintech arm on FinQA and TAT-QA; transfer and forgetting checks | H5 holds; F1 forgets code | [v2-g14b-score](kernels/v2-g14b-score/) |

There is no G-04 notebook: its D2 arm was dropped at gate G2, and P1 moved into G-03b.

### 3.3 Code worth reading

Ordered roughly by how much a learner gains from it. The **library** modules run inside the notebooks:

| File | What it does | What you learn from it |
| :--- | :--- | :--- |
| [lib/lab2/verifier.py](lib/lab2/verifier.py) | Runs candidate code in a child process with rlimits, a timeout, an empty environment and an audit hook. The parent compares outputs | How to build a reward that RL cannot easily game |
| [lib/lab2/checks.py](lib/lab2/checks.py) | 12 reference and 29 attack cases, run at the top of every notebook | How to test a verifier: try to fool it on purpose |
| [lib/lab2/codec.py](lib/lab2/codec.py) | Tagged JSON for test inputs and outputs, with no pickle | Why unpickling untrusted data is unsafe |
| [lib/lab2/generate.py](lib/lab2/generate.py) | Chat rendering with a required thinking flag, answer and code extraction, loop detection, batching | The small details that silently change a score |
| [lib/lab2/sft.py](lib/lab2/sft.py) | Completion-only SFT on the plain `Trainer`, with the prompt rendered exactly as at evaluation | Train and evaluate on the same format |
| [lib/lab2/dpo.py](lib/lab2/dpo.py) | A short DPO trainer: summed log-probabilities, a frozen reference, sigmoid loss | DPO's whole loss in a few lines |
| [lib/lab2/train.py](lib/lab2/train.py) | GRPO through TRL `GRPOTrainer` with one binary reward, plus guards and checkpoints | Wiring a unit-test reward into RL |
| [lib/lab2/fin.py](lib/lab2/fin.py) | FinQA prompts, a number parser (percent, scale, sign) and the within-1% scorer, used as both reward and metric | Turning a fuzzy answer into a fair binary reward |
| [lib/lab2/stats.py](lib/lab2/stats.py) | Unbiased Pass@k and a paired bootstrap over tasks, numpy only | How every interval in the report is computed |
| [lib/lab2/merge.py](lib/lab2/merge.py) | Merges a LoRA adapter into the model, storing changed tensors in fp32 | Why a tiny weight change can vanish in bf16 |
| [lib/lab2/session.py](lib/lab2/session.py) | One job queue per GPU, with deadlines, a hard stop and a saved result after every step | Running long jobs on a time-limited free GPU |
| [lib/lab2/setup_env.py](lib/lab2/setup_env.py) | Offline install, mount discovery, version checks, timing | Making a notebook reproducible without internet |
| [lib/lab2/gen_job.py](lib/lab2/gen_job.py), [vllm_env.py](lib/lab2/vllm_env.py) | Batch generation with HF or vLLM, the same row format for both; vLLM in its own environment | Fast evaluation without breaking the training stack |
| [lib/lab2/data_code.py](lib/lab2/data_code.py), [kq.py](lib/lab2/kq.py) | Code-set conversion; regulation questions and K0–K3 requests | Building and checking evaluation data |
| [lib/lab2/smoke_infer.py](lib/lab2/smoke_infer.py), [diag_grad.py](lib/lab2/diag_grad.py) | G-00 batching parity and throughput; the fp16 gradient diagnostic | How to debug before spending GPU hours |

The **tools** and **scripts** run on your machine or generate notebooks:

| File | What it does | What you learn from it |
| :--- | :--- | :--- |
| [tools/nb.py](tools/nb.py) | Helpers that write a notebook and its metadata from Python cells | Notebooks as generated, reviewable code |
| [tools/build_grpo.py](tools/build_grpo.py) | One generator for every GRPO session (R1, M1, C1, F3), two arms per session | Parameterising many runs with one script |
| [tools/build_sets.py](tools/build_sets.py) | Builds S1, S2, D1, P1 and F2 from verified G-02 samples, on the same prompts | Making a comparison fair by design |
| [tools/build_score.py](tools/build_score.py) | The CPU scoring twin for any GPU session | Separating generation from execution |
| [tools/freeze.py](tools/freeze.py) | Records every config and adapter hash before the test sets are opened | Making "we did not peek" checkable |
| [tools/build_test.py](tools/build_test.py) | The frozen test notebooks; refuses an adapter whose hash does not match | Enforcing the freeze in code |
| [tools/analyze_test.py](tools/analyze_test.py) | Headline comparisons, Holm correction, every seed's value | Pre-registered statistics in practice |
| [tools/phase7.py](tools/phase7.py) | Failure mix, reward-hacking scan, test-time scaling, diversity, cost per GPU hour, figures | Checking a result before you believe it |
| [tools/analyze_g01.py](tools/analyze_g01.py) | Baseline tables and gate G1 | Turning a measurement into a decision |
| [tools/build_release.py](tools/build_release.py) | Concatenates the D1 and C1 adapters into one rank-32 adapter and writes the model card | Packaging a two-stage model as one file |
| [tools/blog_figs.py](tools/blog_figs.py), [score_k.py](tools/score_k.py) | Blog figures; K-track sampling and scoring | Plotting from saved results only |
| [scripts/kg.sh](scripts/kg.sh), [showlog.py](scripts/showlog.py) | Kaggle CLI wrapper (datasets, push, wait, pull) and log viewer | Driving Kaggle from the command line |

## 4. How one session runs

```text
tools/build_grpo.py ─writes─▶ kernels/v2-g05-r1/        (notebook + metadata)
        │
scripts/kg.sh push ──────────▶ Kaggle, 2 x T4, internet off
                                 setup_env → checks → session queues
                                 GPU 0: train seed 42 → merge → generate on dev
                                 GPU 1: train seed 43 → merge → generate on dev
        │
scripts/kg.sh pull ◀────────── outputs (new timestamped folder, never overwritten)
        │
kernels/v2-g05-score ────────▶ CPU notebook runs every answer in the sandbox
        │
docs/LOG.md ◀───────────────── hours, Pass@k, CI vs base; gate check; next session
```

GPU sessions only generate text. Generated code is run and scored in a separate CPU notebook. That keeps the expensive GPU time short and keeps untrusted code out of the training process.

> **Safety rule:** generated code never runs on your own machine. It runs only inside the sandbox on Kaggle. The analysis scripts in `tools/` only read saved scores, so they are safe to run locally.

## 5. Learning path, step by step

Follow the steps in order. Each one names the code to read, the result it produced and the post that explains it.

### Step 1. Freeze the data

- **Read:** [`tools/build_data_fetch.py`](tools/build_data_fetch.py), [`tools/build_data_audit.py`](tools/build_data_audit.py), [`lib/lab2/data_code.py`](lib/lab2/data_code.py)
- **Idea:** splits are made once by script and hashed. Every training item must pass its own reference solution in the sandbox. Training data is checked against every test set: exact hash, normalised text, 13-gram overlap and function name.
- **Result:** 2,434 training prompts, 200 dev tasks, and four frozen test sets. See [`data/audit.json`](data/audit.json).
- **Try:** open one line of `data/code_test_mbppplus.jsonl` and find the prompt, the visible example and the hidden tests.

### Step 2. Build a verifier that is hard to fool

- **Read:** [`lib/lab2/verifier.py`](lib/lab2/verifier.py), [`lib/lab2/codec.py`](lib/lab2/codec.py), [`lib/lab2/checks.py`](lib/lab2/checks.py)
- **Idea:** the candidate process receives only code and inputs, and sends back outputs. The parent compares them with the expected values, which never enter the candidate's process. Under RL, a reward that *can* be gamed eventually *will* be.
- **Result:** 12 of 12 correct references pass, and 29 of 29 attacks fail. The attacks include fake success messages, early `sys.exit`, infinite loops, memory bombs and reading the test file.
- **Blog:** [2. A verifier that is harder to fool](blog/02_a_verifier_harder_to_fool.md)

### Step 3. Measure before you train

- **Read:** [`lib/lab2/generate.py`](lib/lab2/generate.py), [`tools/build_g00.py`](tools/build_g00.py), [`tools/build_g01.py`](tools/build_g01.py), [`tools/analyze_g01.py`](tools/analyze_g01.py)
- **Idea:** smoke-test every piece and time it (G-00), then measure the baselines on dev (G-01). Gates turn these measurements into decisions.
- **Result:** the 4B beats the 2B by +17.8 pt, so it becomes the teacher. Thinking mode *hurts* the 2B (-11.8 pt), because a third of its thinking runs never finish. On-policy distillation does not fit (dropped). GRPO is cut to 150 steps for every arm.
- **Data:** [`reports/g01.json`](reports/g01.json). **Blog:** [1. What v1 got wrong](blog/01_what_v1_got_wrong.md)

### Step 4. Turn samples into training sets

- **Read:** [`tools/build_g02.py`](tools/build_g02.py), [`tools/build_sets.py`](tools/build_sets.py)
- **Idea:** sample 8 answers per prompt from the 2B and 4 from the 4B, and keep only the verified ones. S1, S2 and D1 use the *same* 1,754 prompts, so they differ only in whose answers are imitated.
- **Result:** the 2B passes 52% of its samples and the 4B 71%. The pass counts also define M1's pool: prompts the base solves 1 to 7 times out of 8.
- **Try:** compare one row of `train_sets/d1.jsonl` (the 4B's answer) with the same prompt's MBPP reference solution.

### Step 5. Imitation: SFT, self-distillation, distillation, DPO

- **Read:** [`lib/lab2/sft.py`](lib/lab2/sft.py), [`lib/lab2/dpo.py`](lib/lab2/dpo.py), [`tools/build_g03.py`](tools/build_g03.py), [`lib/lab2/merge.py`](lib/lab2/merge.py)
- **Idea:** try three learning rates per arm on dev, and freeze the winner.
- **Result (test):** human reference answers -2.7 pt, the model's own verified answers +6.0, the 4B's verified answers +9.2. DPO collapsed (-12.9).
- **Figure:** [`blog/figures/b3_sft_grid.png`](blog/figures/b3_sft_grid.png). **Blog:** [3. SFT done properly](blog/03_sft_done_properly.md), [4. Distillation](blog/04_distillation.md)

### Step 6. Reinforcement learning with unit tests

- **Read:** [`lib/lab2/train.py`](lib/lab2/train.py), [`tools/build_grpo.py`](tools/build_grpo.py)
- **Idea:** the reward is 1 if every unit test passes and 0 otherwise. A group of 8 answers with mixed rewards tells the model which answers to prefer. C1 starts GRPO from the distilled D1 model.
- **Result (test):** R1 +7.7 pt for 1.3 GPU hours. M1 (mining) is no better. C1 +10.5 pt is the best 2B, ahead of R1 in every seed.
- **Figure:** [`blog/figures/b6_r1_m1_seeds.png`](blog/figures/b6_r1_m1_seeds.png). **Blog:** [5. DPO and GRPO](blog/05_dpo_and_grpo.md), [6. Mining, with enough seeds](blog/06_mining_with_enough_seeds.md)

### Step 7. A second domain: fintech

- **Read:** [`lib/lab2/fin.py`](lib/lab2/fin.py), [`tools/build_f1.py`](tools/build_f1.py), [`tools/build_g12.py`](tools/build_g12.py), [`tools/build_g13.py`](tools/build_g13.py), [`lib/lab2/kq.py`](lib/lab2/kq.py)
- **Idea:** the same methods on FinQA, with one reward: the final number is within 1% of gold. A knowledge track asked whether fine-tuning on regulation text beats retrieval.
- **Result (test):** SFT reaches the 4B's level (+10.4 and +8.6 pt). Templated rationales cost 13.7 pt on code; the 4B's natural rationales cost nothing. GRPO gains +3.0 pt with no forgetting. The knowledge track was cut because 14% of its model-written questions were wrong.
- **Blog:** [7. Fintech: skill, knowledge, retrieval](blog/07_fintech_skill_knowledge_retrieval.md)

### Step 8. Freeze, then test once

- **Read:** [`tools/freeze.py`](tools/freeze.py), [`tools/build_test.py`](tools/build_test.py), [`tools/build_score.py`](tools/build_score.py), [`tools/analyze_test.py`](tools/analyze_test.py)
- **Idea:** write every config and adapter hash to [`reports/frozen_runs.json`](reports/frozen_runs.json) *before* opening the test sets. The test notebooks refuse an adapter whose hash does not match.
- **Result:** four of the five pre-registered claims hold after Holm correction, with the same sign in every seed. See [`reports/test_results.json`](reports/test_results.json).

### Step 9. Analyse, write up, release

- **Read:** [`tools/phase7.py`](tools/phase7.py), [`tools/blog_figs.py`](tools/blog_figs.py), [`tools/build_release.py`](tools/build_release.py)
- **Idea:** cross-check every headline arm for reward hacking, failure types, test-time scaling, diversity and cost per GPU hour, all from saved outputs with no GPU.
- **Try:** read [`reports/phase7.json`](reports/phase7.json); every figure in the report is drawn from it. To rebuild it you need the pulled Kaggle outputs in `outputs/` (about 6 GB, not in git), and you have to move the existing report aside first, because the script never overwrites one.
- **Blog:** [8. What was worth the GPU hours](blog/08_what_was_worth_the_gpu_hours.md)

## 6. Lessons that carry over to your own projects

1. **Measure baselines and gates first.** One cheap smoke session (1.5 h) changed three parts of the plan before any real money was spent.
2. **Verify the data, not just the model.** Every training item and every reference solution passed the sandbox before use.
3. **Tune on dev, freeze, then test once.** Hashes make "we did not peek" checkable.
4. **One seed is an anecdote.** v1's first GRPO seed was its luckiest. v2's three R1 seeds gained +7.9, +7.8 and +7.4 pt.
5. **Imitate verified answers, not just any answers.** Human reference solutions made the model worse; verified answers made it better.
6. **Try cheap RL early.** A binary reward and 150 steps gave +7.7 pt.
7. **Check what else you broke.** The fintech arm with the largest gain lost 13.7 pt on code.
8. **Write a change down before you make it.** Every plan change is logged in [PLAN section 12](PLAN.md#12-change-log) before the run it affects.

## 7. Problems we hit, and how we handled them

| Problem | What happened | How it was handled |
| :--- | :--- | :--- |
| Batched text differed from unbatched | Identical text on 88–92% of prompts, below the 98% target, but pass/fail matched on 50 of 50 | Kept batching, and logged the gate as not met |
| A session hit its deadline | G-03 skipped three steps at 5 h | G-03b ran exactly those steps with unchanged IDs |
| GRPO on FinQA ran out of memory | A wrapper hid one argument from `generate`, so it computed logits for every prompt position (10.6 GB) | Fixed, then timed in G-10t; no setting changed |
| Model-written exam questions | 7 of 50 were wrong | The track was cut by the rule fixed in advance |
| Same label, two meanings | The dev log used "B1" for one baseline and the test files for another | Noted in the report; baselines are named in words |

## 8. Where to look next

- Headline results and the notebook-by-notebook workflow: [root README](../README.md)
- Every number, with intervals: [REPORT.md](REPORT.md)
- What happened in each session: [docs/LOG.md](docs/LOG.md)
- The plan and every change to it: [PLAN.md](PLAN.md)
- The released model: [release/qwen3.5-2b-code-c1](release/qwen3.5-2b-code-c1/README.md)
