# Kaggle v2: overall plan

Status: **approved 2026-12-01, completed 2026-12-06** (all phases; see [REPORT.md](REPORT.md)). Written 2026-11-30. The ordered tasks are in [STEPS.md](STEPS.md).

## 1. Research question

> Given about 60 free T4x2 hours, what improves a 2B model most: imitating data (SFT), imitating its own verified answers (RFT), imitating a larger model (distillation), learning from preferences (DPO), or learning from rewards (GRPO)? Do the gains combine, and do they transfer?

Two domains test the same methods:

- **Code**: the main track, where every method runs.
- **Fintech**: the specialist track, with a *skill* part (numerical reasoning over financial reports) and a *knowledge* part (consumer-lending regulation).

![Experiment flow](docs/diagrams/v2-flow.svg)

Interactive version: [docs/diagrams/v2-flow.html](docs/diagrams/v2-flow.html).

## 2. What v1 changes about the design

| v1 evidence | v2 decision |
| :--- | :--- |
| Thinking was on for 4B and off for 2B | `enable_thinking` is explicit in every config and every result row; grading uses only text after `</think>` |
| 22 of 23 notebooks had internet on | GPU notebooks run with internet **off**; weights come from a mounted dataset |
| Candidate code shared a process with the tests | Expected outputs never enter the candidate's process |
| 100 eval tasks gave +/-5.7 pt on a paired difference | 378 MBPP+ tasks; about +/-3 pt if per-task variance is similar |
| Seed std 3.3 pt, most arms had one seed | 3 seeds for the five headline arms; single-seed arms are labelled exploratory |
| SFT loss covered the prompt; one untuned config on 256 human answers | Completion-only loss; small dev-set tuning with a fixed trial limit |
| 61% of GRPO groups (G=4) carried no signal | G=8. A beta-binomial fit to the v1 pass counts predicts 61% at G=4 (matches), 48% at G=8, 37% at G=16 |
| Mining tied random selection with one seed each | Kept as good practice, now with 3 seeds per arm |
| No HumanEval transfer (+2.4 pt) | Wider training data; HumanEval+ transfer is a headline metric |
| Distillation never tried; agents confounded | Distillation added; agents dropped |

v1 and v2 numbers are never placed in the same table. Data, verifier and prompts all differ.

## 3. Models and thinking modes

| Role | Model | Mode | Note |
| :--- | :--- | :--- | :--- |
| Student | Qwen3.5-2B (`15852e8c`) | non-thinking | All training arms |
| Reference | Qwen3.5-2B | thinking | **2B supports thinking; it is off by default.** The model card warns that 2B is prone to thinking loops, so loop and truncation rates are reported |
| Teacher | Qwen3.5-4B (`851bf6e8`) | both, measured | Chosen at gate G1 |
| Fallback teacher | Qwen3.5-9B (`c2022362`) | 4-bit | Only if 4B fails G1 and at least 8 h of contingency remain |

All three share vocabulary size 248,320, which logit distillation needs. All are Apache-2.0. Revisions are pinned.

**Constraint on on-policy distillation (OPD):** the teacher must score the student's own tokens in the student's non-thinking prompt. A thinking teacher can supply text for sequence distillation, but OPD needs the *non-thinking* 4B to be better than the 2B. Gate G1 tests the two separately.

## 4. Data

| Set | Source | License | Use |
| :--- | :--- | :--- | :--- |
| Code test | MBPP+ (378 tasks) | Apache-2.0 | Frozen, headline |
| Code transfer | HumanEval+ (164 tasks) | Apache-2.0 | Frozen, OOD |
| Code train A | MBPP tasks not in MBPP+ and not in v1 eval/dev (581 candidates before audit) | CC-BY-4.0 | Train, plus 90 dev |
| Code train B | OpenCodeInstruct sample, 2,000 after audit | CC-BY-4.0 | Train, plus 110 dev |
| Fintech skill | FinQA (6,251 / 883 / 1,147), original GitHub release | MIT | Train / dev / test; a fixed 400-item test subset is frozen |
| Fintech transfer | TAT-QA numeric questions, 200-item subset | CC-BY-4.0 | Frozen, OOD |
| Fintech knowledge | CFR text: Regulation Z (12 CFR 1026), Regulation B (12 CFR 1002), FCRA rules (Regulation V, 12 CFR 1022) | US government text | Knowledge track |

Rejected: KodCode, FinanceBench and Financial PhraseBank (non-commercial licenses), and sources with no stated license. LiveCodeBench is out of scope: it would need a second, stdin-style verifier and more generation time than this budget allows.

Rules:

1. Splits are made once by script, hashed in `MANIFEST.sha256`, and never edited.
2. Train is checked against every test set by exact hash, normalised text, and 13-gram overlap; function-name collisions are reviewed. Matches are removed from **train**.
3. Every training item must pass its own reference solution in the sandbox, on Kaggle CPU, not on Windows.
4. FinQA splits are checked for report overlap; leaked reports are removed from train.
5. The test sets are used once, after all configurations are frozen. All tuning uses dev.

Public benchmarks may already be in Qwen's pre-training data. The study measures *changes* from the same base model, and says so.

## 5. Experiment arms

`*` marks a headline arm (3 seeds: 42, 43, 44). Other arms use one seed and are exploratory, except M1, which also uses 3 seeds for a fair comparison with R1.

### Code track

| ID | Arm | What it shows |
| :--- | :--- | :--- |
| B0-B3 | 2B and 4B, thinking off and on | Clean baselines; thinking as a no-training alternative |
| S1* | SFT on reference solutions | Basic fine-tuning done properly |
| S2 | RFT: SFT on the 2B's own verified samples | Self-distillation |
| D1* | Sequence distillation: SFT on verified teacher solutions | Offline distillation |
| D2 | On-policy distillation (TRL `DistillationTrainer`) | Logit distillation; gated by G1 and G2 |
| P1 | DPO on verified pass/fail pairs | Preference learning |
| R1* | GRPO from base, binary unit-test reward | Reinforcement learning |
| M1 | R1 with hard-example mining (1-7 of 8 base passes) | Data selection |
| C1* | Best of S1/S2/D1/D2 on dev, then GRPO | Do imitation and RL combine? |

S1, S2 and D1 use the **same prompts**, so they differ only in whose answers are imitated. To keep this fair, the shared prompt set is the prompts for which all three sources have a verified answer. This favours easier prompts, so the full-coverage count per source is also reported.

### Fintech track

| ID | Arm | What it shows |
| :--- | :--- | :--- |
| F0 | 2B and 4B base | Baseline |
| F1 | SFT on FinQA rationales built from gold programs | Skill tuning |
| F2 | Sequence distillation from verified teacher rationales | Distillation in a new domain |
| F3* | GRPO, binary reward: final number within 1% of gold (exact match for yes/no) | RL in a new domain |
| K0 / K1 / K2 / K3 | Regulation questions: closed-book base / continued pre-training on the text / retrieval with BM25 / K1 plus retrieval | Does fine-tuning inject knowledge, and does it beat retrieval? |

Each domain has **one** reward term (AGENTS.md rule 11).

Knowledge questions are multiple choice, written by the 4B from held-out paraphrases of each section. An item is kept only if the 4B answers it correctly with the passage and it is not answerable from option wording alone. Because a model writes them, I hand-check 50 items and report the error rate. If more than 10% are wrong, the track is cut. K is a small exploratory study and not legal guidance.

### Cross-checks for headline arms

- **Transfer and forgetting:** code models on HumanEval+ and FinQA; fintech models on MBPP+ and TAT-QA.
- **Reward hacking:** gap between the few training tests and the larger held-out MBPP+ tests; scan for hard-coded answers.
- **Failure mix:** wrong name, syntax, wrong output, truncation, timeout.
- **Test-time scaling:** Pass@k and visible-test selection for k = 1, 2, 4, 8, from saved samples, no extra GPU.
- **Diversity:** distinct solutions per task, to explain Pass@8 behaviour.
- **Compute:** Pass@1 gain per GPU hour, **including** teacher generation and failed runs.

## 6. Measurement protocol

- Code: n=8 on MBPP+ (Pass@1/4/8), n=4 on HumanEval+. Fintech: n=4 accuracy plus greedy.
- Sampling fixed for every arm: T=0.7, top-p 0.9, seed 1234. Token cap 512 non-thinking and 2,048 thinking; truncation always reported.
- Thinking baselines use a fixed 120-task subset because of cost. They are compared only with non-thinking results on the same subset.
- **Headline comparisons, fixed now:** (H1) S1 vs B0, (H2) D1 vs S1, (H3) R1 vs B0, (H4) C1 vs R1, (H5) F3 vs F0. Primary metric: Pass@1 on MBPP+ for H1-H4, FinQA accuracy for H5. Holm correction across the five.
- Each comparison reports the paired bootstrap CI over tasks, every seed's value, and the seed mean and std. Three seeds cannot estimate seed variance well; a headline claim needs a corrected CI excluding zero **and** the same sign in every seed.
- Every run records AGENTS.md rule 10 metrics, its config, parent checkpoint and data hashes. "OOD Pass@1" is HumanEval+ for code and TAT-QA accuracy for fintech; Pass@k for fintech means at least one correct of k.

## 7. Verifier and sandbox

1. GPU and CPU evaluation notebooks have internet off.
2. The child process gets only candidate code and inputs. It returns outputs as JSON literals; the **parent** compares them with expected values. Nothing is unpickled.
3. Each candidate gets its own temp directory, rlimits, timeout and an empty environment.
4. A small check suite runs at the start of each notebook: correct code passes; wrong code, a printed success marker, early `sys.exit`, an infinite loop, a memory bomb and a file read of the test data all fail. This is the only automated test code in v2.
5. Reading completed files in `/kaggle/working` by candidate code cannot be fully excluded with a shared user account, so expected values live only in parent memory while candidates run.

## 7a. Startup cache

With internet off, cached packages **and** weights are required, not only faster. v1 cached wheels but downloaded weights in every GPU session.

| Item | Source | v2 use |
| :--- | :--- | :--- |
| Wheels (11 files, all pins) | v1 pins: transformers 5.16.1, peft 0.20.0, TRL 1.12.0, accelerate, bitsandbytes, datasets and others; only torch and numpy come from the Kaggle image | Installed offline (23 s measured on CPU, including the torchao uninstall); a pin or torch mismatch after install stops the run |
| 2B and 4B weights (about 14 GB) | Output of one CPU notebook, mounted through `kernel_sources`. Kaggle's official Qwen 3.5 model page lists only larger models (checked 2026-11-30) | No download in GPU time |
| Tokenised, audited data | CPU notebook | No tokenising or auditing in GPU time |
| Library | `llm-lab-v2-utils` dataset | Mounted, not installed |
| vLLM environment | Built only if the 30-minute spike succeeds | Separate virtual environment, so it cannot replace the image's torch |

Rules: no CPU-only work in a GPU session; several arms share one session, so setup is paid once; every session logs setup seconds, and G-00 sets the target (under 3 minutes from start to first generation).

## 8. Compute budget: 60 hours

The quota resets on **2026-12-05 00:00 UTC (Dec 4, 7 pm Eastern)**, not Dec 3. Window A has 30.00 h now; window B adds 30 h after the reset. T4x2 is billed once per session, so two arms share one session.

| Session | Content | Wall h | Window |
| :--- | :--- | ---: | :---: |
| G-00 | Smoke: verifier, batched-generation parity, OPD, GRPO G=8 timing, vLLM spike (30 min limit) | 2.0 | A |
| G-01 | Baselines B0-B3, F0, dev and fixed subsets | 4.0 | A |
| G-02 | Teacher and self samples, code and FinQA | 4.0 | A |
| G-03 | S1 / S2 / D1 dev tuning, at most 3 configs each | 3.0 | A |
| G-04 | D2 and P1 | 4.0 | A |
| G-05 | R1 seeds 42 and 43 | 3.0 | A |
| G-06 | R1 seed 44, M1 seed 42 | 3.0 | A |
| G-07 | M1 seeds 43 and 44 | 3.0 | A |
| **A** | | **26.0** | |
| G-08 | Remaining S1 and D1 seeds | 1.5 | B |
| G-09 | C1 seeds 42 and 43 | 3.0 | B |
| G-10 | C1 seed 44, F3 seed 42 | 3.0 | B |
| G-11 | F3 seeds 43 and 44 | 3.0 | B |
| G-12 | F1, F2 | 2.0 | B |
| G-13 | K0-K3 | 2.5 | B |
| G-14 | Frozen test evaluation, all arms | 5.5 | B |
| G-15 | Transfer and forgetting | 2.0 | B |
| **B** | | **22.5** | |
| **Total** | planned 48.5 h, contingency 11.5 h | **60.0** | |

These are estimates. Assumptions to confirm in G-00: GRPO near v1's 41.5 s/step for 16 completions and 200 steps, and evaluation at 0.5 s per sample with cross-task batching (v1 measured about 2.1 s without it). If evaluation misses 1 s per sample, exploratory arms lose test-set evaluation before any headline arm does.

**Cut order if over budget:** K track, P1, D2, M1 seeds 43/44, F2. Headline arms and the final evaluation are protected.

Limits: at most two GPU sessions at once, no session planned above 5.5 h (Kaggle's cap is 9 h), time guards and checkpoints every 50 steps, and results written before the time limit, so a timeout cannot lose a summary as it did in v1 x04.

## 9. Gates

| Gate | When | Go | Otherwise |
| :--- | :--- | :--- | :--- |
| G0 | after G-00 | Verifier suite passes; batched greedy output matches unbatched on at least 98% of 50 prompts | Fix; or run batches of equal-length prompts (Qwen3.5 mixes linear and full attention, so padding is a real risk) |
| G1 | after G-01 | Teacher beats non-thinking 2B on dev Pass@1 by at least 8 pt with the CI above zero; decided per thinking mode | Use the mode that passes. Neither: 9B, or report that distillation had no headroom |
| G2 | in G-00 | OPD runs in fp16 with finite loss and projects to at most 3.5 h | Drop D2, report why |
| G3 | after G-02 | At least 600 shared verified prompts | Generate more once from contingency, then use what exists |
| G4 | after G-03 | No quality gate: S1 runs whatever the result | A negative SFT result is a finding |
| G5 | in G-00 | GRPO G=8 projects to at most 3.0 h for 200 steps | Reduce steps for **all** GRPO arms equally, recorded before launch |

## 10. Deliverables

- `kaggle_v2/` as a self-contained folder: library, notebook generators, data scripts, reports.
- `kaggle_v2/REPORT.md`, generated tables and figures, and the detailed log `kaggle_v2/docs/LOG.md`; the root README carries the headline results.
- Blog series in `kaggle_v2/blog/`, charts drawn with matplotlib from saved results, diagrams drawn with Archify:
  1. What v1 got wrong (thinking mode, sandbox, sample size)
  2. A verifier that is harder to fool
  3. SFT done properly
  4. Distillation: self, sequence and on-policy
  5. DPO and GRPO on the same data
  6. Hard-example mining, with enough seeds this time
  7. Teaching a small model fintech: skill vs knowledge vs retrieval
  8. What was worth the GPU hours
- Best adapter and model card on Hugging Face. **Asked first; nothing is published automatically.**

## 11. Working rules

Autonomous push, poll and continue once this plan is approved. No commits and no publishing unless asked. All AGENTS.md rules apply; changes to this plan are logged in section 12 before the affected run starts.

## 12. Change log

| Date | Change | Reason |
| :--- | :--- | :--- |
| 2026-11-30 | Draft created | |
| 2026-11-30 | Added section 7a (startup cache) | Review question |
| 2026-12-01 | Plan approved; Phase 0 started | |
| 2026-12-01 | Code extraction: last block that defines the required function, else the last block (was: last block) | A trailing usage example would otherwise be graded as the answer. Decided before any run |
| 2026-12-01 | Verifier additions: uid drop to `nobody` and an audit hook denying file access outside the interpreter and temp dir, processes, sockets and ctypes | Narrows the shared-account gap in section 7.5; the hook is defence in depth, not a hard boundary |
| 2026-12-01 | Section 7a: all pins are installed from the cache, including transformers and peft | The Kaggle image moved to transformers 5.20.2 and peft 0.21.2; installing the v1-tested pins keeps the stack fixed for the whole study |
| 2026-12-01 | FinQA: train and dev lose every report that appears in test, and train also loses every dev report (rule 4, strict reading). Items whose printed answer and gold program disagree beyond rounding, or with no printed answer, are dropped from all splits, before any model is run | 243 of 278 test reports also appear in the official train split. 718 of 8,281 items (8.7%) have no usable printed answer or a conflicting one |
| 2026-12-01 | FinQA score accepts 1% of the executed program value **or** of the rounded answer FinQA prints | 702 of 7,409 printed numeric answers are more than 1% from the executed value, so FinQA's own answers would have failed. Cost in the local check: +5% perturbations accepted for 31 of 4,395 percentages (0.7%) and 1 of 2,983 plain numbers, +3% for 96 (2.2%) and 14 (0.5%); sign flips are always rejected |
| 2026-12-01 | MBPP+ and HumanEval+: single inputs are dropped when the reference cannot finish them in the sandbox, its output exceeds 200 kB, the call takes over 0.5 s, or it fails its own oracle. Per-task timeout is 4x reference time + 2 s, between 6 and 20 s | A first audit lost 6 whole tasks and gave one task a 179 s timeout. All 378 and 164 tasks are kept; 75 of 41,015 and 84 of 124,253 inputs are dropped, none of them base inputs. Scores can differ slightly from official EvalPlus |
| 2026-12-01 | Code train: candidates with the same function name as a test task, and OpenCodeInstruct items with repeated function names, are removed without individual review | Supply is large, so the conservative rule costs little |
| 2026-12-01 | **G0: verifier part met (41 of 41 checks), text-parity part NOT met.** Batched greedy output is identical to single-prompt output for 44 of 50 (16 rows, padded), 46 of 50 (8 rows, padded) and 45 of 50 (16 rows, equal length); the gate asked for 98%. Padded batches are used anyway. This is a deviation from the gate, decided after seeing the data | The fallback (equal length) misses it too, and so do 8 copies of one prompt with no padding (13 of 15), so the cause is batch size in fp16, not padding. Pass/fail verdicts agree with single-prompt runs for 50 of 50 in every mode (true disagreement can still be up to about 6%), and the largest first-token logit change from padding is 0.08. Unbatched runs need about 21 tok/s, roughly 8 s per sample. All arms use the same batch settings |
| 2026-12-01 | **G2: failed, D2 dropped.** (1) The fp16 4B teacher runs out of memory on a T4. (2) With a 4-bit teacher the loss is finite, but all 10 gradient norms are NaN and the loss scaler skipped every update: all LoRA B weights are exactly zero. (Corrected after G-00b: probably loss-scaler start-up, which 10 steps did not outlast, so this point alone would not justify dropping D2; points 1 and 3 do.) (3) 89.1 s/step is 4.95 h for 200 steps, limit 3.5 h | The gate's own consequence. P1 (DPO) keeps its place in G-04 |
| 2026-12-01 | **G5: missed, all GRPO arms (R1, M1, C1, F3) run 150 steps instead of 200.** 61.1 s/step measured over 10 steps is 3.39 h for 200 steps, limit 3.0 h; 150 steps is 2.55 h and leaves 15% for timing noise | The gate's own consequence, same for every GRPO arm. A null result at 150 steps is not evidence about longer runs |
| 2026-12-01 | GRPO `max_completion_length` 512 for all GRPO arms (v1 used 384) | Equals the evaluation cap, so training and evaluation truncate alike. The plan had not fixed it; recorded before any GRPO arm |
| 2026-12-01 | Training guard: a run stops if its first 8 or more logged gradient norms are all non-finite, and a finished run fails if no optimizer update was applied. `optimizer_updates` and `nonfinite_grad_logs` are saved | The old guard looked only at loss and parameters, and passed the OPD run that trained nothing. GRPO applied 6 of 10 updates in the smoke (scaler start-up: skipped steps 1-3 and 8) |
| 2026-12-01 | G-00 is split: G-00b (45 min at most) uses the unspent G-00 time for a second vLLM attempt and an fp16 gradient diagnostic | The vLLM spike used 5.6 of 30 minutes and failed only on a missing `libcuda.so` link; the second attempt gets the remaining 24 |
| 2026-12-01 | All training arms start the fp16 loss scaler at 128 (default 65,536). Numerical setting, not tuned | G-00b: gradients are finite at scale 1 for every layout, and cross-entropy overflows at 1,024 for every layout; with the default the first 4-10 updates of a run are skipped, which matters for short SFT runs. Padding is not the cause: left, right and no padding behave alike |
| 2026-12-01 | Generation engine: vLLM 0.34.0 runs the 2B on a T4 (0.21 s per sample non-thinking against 1.05 s, 2.25 s thinking against 8.5 s). It is **not yet accepted**. Rule, fixed before G-01: both engines generate the 2B dev set (200 tasks, n=8) and the thinking subset (120 tasks; vLLM n=4, HF n=2). vLLM is used for all arms only if the Pass@1 difference is at most 3 points non-thinking and 8 points thinking, and the paired bootstrap 95% CI over tasks includes zero in both. Otherwise all arms use HF `generate` and G-01 is completed with it | The spike allowance is used up (5.6 + 24.6 min). On 32 thinking samples vLLM passed 25% and HF 47%, too few to judge. An engine difference must not be mixed with an arm difference. The 4B has not run in vLLM yet |
| 2026-12-01 | G-01: dev 200 tasks n=8 non-thinking, fixed 120-task dev subset (lowest SHA-256 of task id) n=4 thinking, FinQA dev n=4 plus greedy; scored in a CPU notebook | Generations are saved and scoring costs no GPU time. The 2B/4B thinking and non-thinking runs are compared only on the 120 tasks |
| 2026-12-01 | Model files are copied in parallel to local disk at startup | mmap from the mount streamed at 11 MB/s (7 min for the 2B); parallel reads reached 465 MB/s |
| 2026-12-01 | **vLLM accepted for all arms**, by the rule above. vLLM minus HF Pass@1: -1.4 pt [-3.6, +0.6] non-thinking (200 tasks), -3.1 pt [-8.6, +2.3] thinking (120 tasks) | Both inside the limits and both intervals include zero. That is not proof that the engines are equal: both differences are negative. Every evaluated arm uses vLLM, so a shift common to all arms cancels in comparisons; GRPO rollouts still use HF |
| 2026-12-01 | **G1: met in both modes.** 4B minus non-thinking 2B on dev: non-thinking +17.8 pt [13.8, 21.9] (200 tasks), thinking +23.7 pt [17.4, 30.0] (120 tasks). The **non-thinking 4B** is the teacher for D1 and F2 | Thinking is +5.1 pt [1.2, 9.3] better but costs 4.4 times as much per sample. For the same GPU time non-thinking n=4 covers 82% of the 120 tasks and thinking n=1 covers 72% |
| 2026-12-01 | F2: the 4B leads the 2B on FinQA dev by 7.0 pt [4.3, 9.9] at n=4 (greedy 8.0 [4.4, 11.7]). G1 names code dev Pass@1, so F2 is kept, and this smaller headroom is reported with it | Below the 8 pt that G1 asks for in code. The 4B hits the 512-token cap more often here (11.7% against 5.1%) |
| 2026-12-01 | **Secondary score "function-only" added to every code run; the primary metric is unchanged.** Failing answers are graded again after removing top-level self-tests and usage code | 8 to 10% of non-thinking dev samples stop at module level, mostly on an `assert` the model added itself; EvalPlus removes such lines before grading. Training could raise the primary score only by unlearning self-tests, and this shows how much. Decided on dev data, before any training arm or test set. Measured afterwards: the effect is small (+0.1 to +0.3 pt non-thinking, +0.8 to +1.5 pt thinking), so the failing asserts mostly caught code that was wrong anyway |
| 2026-12-01 | G-02: 2B code n=8, 4B non-thinking code n=4, 4B FinQA n=2; no 2B FinQA samples | No arm uses FinQA self samples. n=8 for the 2B also gives the pass counts M1 needs and the pairs P1 needs |
| 2026-12-01 | Training-set rules, fixed before G-02 samples are verified: one answer per prompt, the verified and untruncated sample with the lowest index; S1, S2 and D1 use exactly the same prompts; prompt plus completion at most 1,024 tokens for all three. P1 takes the lowest-index passing and failing untruncated 2B sample of each prompt | One rule for all sources, no choice by quality or length |
| 2026-12-01 | G-03 grid, the same 3 configs for S1, S2 and D1: learning rate 5e-5, 1e-4, 2e-4; 2 epochs, effective batch 8 (2 x 4), cosine, 5% warmup, LoRA r16/alpha 32/dropout 0.05, seed 42. Winner = highest dev Pass@1 (200 tasks, n=8), ties go to the lower rate. The winning seed-42 run is kept as seed 42 of the arm | Nine runs fit the session. Picking the best of three on dev inflates the dev number, so dev results of tuned arms are not reported as findings; the frozen tests are |
| 2026-12-01 | P1 runs in G-03, one config and not tuned: DPO beta 0.1, learning rate 5e-5, 1 epoch, effective batch 8 pairs (1 x 8). Own 60-line trainer instead of TRL | G-04 lost D2. The SFT and DPO trainers are small wrappers on the plain Trainer, so prompts are rendered exactly as in evaluation. Checked locally on a tiny random model: all updates applied, DPO starts at ln 2 with zero margin |
| 2026-12-01 | Adapters are merged into a copy of the original checkpoint (changed tensors in fp32) before vLLM loads them. G-03 compares vLLM on a merged adapter with HF on the same adapter | vLLM loads only the original layout. Locally the merge equals PEFT's merge exactly. Not yet tested in vLLM |
| 2026-12-01 | Merge check, fixed before G-03: greedy dev answers (200 tasks) from HF with the adapter attached and from vLLM on the merged copy, and the same pair for the base model. The merged path is accepted if its verdict agreement is at most 5 points below the base pair's and its Pass@1 difference is within 3 points | The base pair shows how much the two engines differ with no adapter at all. If it fails, adapter evaluation stops until the cause is found |
| 2026-12-01 | **G3: met.** 1,754 shared prompts (gate 600): 218 MBPP, 1,536 OpenCodeInstruct; 6 dropped for length. Coverage of the 2,434 training prompts: reference 2,434, self 1,877 (77%), teacher 2,009 (83%) | Counts by the rules above. Mean completion 172 (S1), 185 (S2), 227 tokens (D1) |
| 2026-12-01 | GRPO arms, remaining settings fixed before R1: learning rate 2e-5 with TRL's default linear decay, temperature 1.0, top-p 1.0, 2 prompts x 8 generations per step, so 300 prompts in 150 steps. R1 draws from all 2,434 training prompts, M1 from the 1,290 prompts with 1-7 base passes of 8 | G-00 smoke settings, not tuned. R1 and M1 differ only in the prompt pool |
| 2026-12-01 | G-05 starts next to G-03 (two GPU sessions at once, allowed by section 8) | R1 does not depend on G-03 |
| 2026-12-02 | **G-03 overran: G-03b finishes the grid with unchanged configs and IDs.** Each SFT run took 68-72 min (440 steps at 9.2-9.8 s), so the 5.0 h deadline skipped D1 at 5e-5, the dev evaluation of S1 and S2 at 2e-4 (both trained, adapters saved), P1 and the base greedy pair. G-03b (about 2.5 h, hard stop 3.3 h) runs exactly these steps. Winners are chosen only once all three rates of an arm are scored. G-07 runs at the same time | The grid was fixed before G-03 and stays as fixed. Window A has 12.2 h left that expire on Dec 5; G-08 (four SFT runs) is re-estimated at 2.8 h instead of 1.5 h and moves into window A once the winners are known |
| 2026-12-02 | **G-03 winners, frozen by the rule above: S1 5e-5 (47.13%), S2 2e-4 (55.56%), D1 2e-4 (56.56%)** (dev Pass@1, n=8; the other rates: S1 46.69 / 46.19, S2 54.13 / 54.19, D1 54.38 / 54.75). The seed-42 runs `v2_s1_lr5e-5_seed42`, `v2_s2_lr2e-4_seed42`, `v2_d1_lr2e-4_seed42` are seed 42 of their arms. By the C1 rule (best of S1/S2/D1/D2 on dev) C1 starts from D1 | Fixed rule, applied once all nine runs were scored |
| 2026-12-02 | Merge check met: adapter pair (HF against vLLM on the merged copy) agrees on 200 of 200 greedy verdicts, the base pair on 199 of 200; Pass@1 52.0 / 52.0 and 58.5 / 58.0 | vLLM on merged adapters is used for all trained arms |
| 2026-12-02 | P1 (DPO, untuned): dev Pass@1 25.1%, 24.8 pt below B0 [-29.2, -20.4]. 79.5% of answers reach the 512-token cap (B0 5.6%); log-probabilities of both chosen and rejected answers fall (about -2.4 to -20.6 and -2.7 to -31.5 nats). Reported as run; not tuned or rerun | P1 is an exploratory arm and first in the cut order after the K track; no budget for a second config |
| 2026-12-02 | G-08 (S1 and D1 seeds 43, 44 with the frozen winners) runs in window A now, next to G-07: about 2.7 h, hard stop 3.6 h | Window A hours expire on Dec 5 and nothing in G-08 depends on G-07 |
| 2026-12-02 | G-10's content (C1 seed 42, F3 seed 42) runs now in window A, before G-09, with the standard GRPO limits (3.1 h training guard, hard stop 3.9 h). C1 seed s starts from D1 seed s at the frozen rate (the D1 adapter is merged into the fp16 model before LoRA is attached; for evaluation D1 and then C1 are merged into an fp32-delta copy). F3 dev: FinQA dev, n=4 and greedy, as F0 in G-01 | C1 seed 42 needs only D1 seed 42, which exists; seeds 43 and 44 wait for G-08. FinQA prompts average 1,050 tokens against 291 for code, so F3 may project above 3.1 h: then the guard stops it at step 15, and the measured step time decides F3's steps in window B, recorded here before F3 restarts |
| 2026-12-02 | **Midpoint review (step 4.3).** Hours: window A 22.7 h used at 08:10 UTC against 26.0 planned for all of A; G-03 took 5.29 h + 1.40 h (G-03b) against 3.0 h, G-04 was not needed as a session (D2 dropped, P1 in G-03b, 0.9 h). G-08 (2.7 h) and G-10 (up to 3.9 h) moved from window B into A, so A ends near 27.5 h. Gates: G0 verifier met / parity not met, G1 met, G2 failed (D2 dropped), G3 met, G4 no gate (S1 below B0 on dev at every rate, runs anyway as planned), G5 missed (150 steps). Merge check met. **No cuts and no headline arm changes.** Window B: G-09 (C1 seeds 43, 44), G-11 (F3 seeds 43, 44, or F3 re-planned from G-10's measured step time), G-12 (F1, F2), G-13 (K track), G-14, G-15: about 21 h planned of 30 h. Risk: F1 and F2 are SFT on FinQA prompts about 3.6 times longer than code; at the measured code SFT speed they may take 2-3 h each instead of 1 h, still inside window B. The K track stays first in the cut order | Step 4.3 |

| 2026-12-02 | **F3 seed 42 failed in G-10 with out-of-memory at step 0; code fix, no setting changed.** `strip_mm` replaced `model.forward` with a bare lambda, which hid `logits_to_keep` from `generate`, so prefill computed logits for every prompt position (16 x about 1,400 tokens x 248k vocabulary = 10.6 GB). `functools.wraps` restores the signature; checked locally: the old wrapper hides `logits_to_keep`, the new one keeps it, greedy output unchanged. R1, M1 and C1 seed 42 ran with the old wrapper; with code prompts it only cost memory (about 2.4 GB), and only the last position's logits are ever used, so their results stand. Later GRPO runs use the fix | Implementation bug, not a hyperparameter |
| 2026-12-02 | Timing session `v2-g10t-timing` in the last window A hours (hard stop 0.8 h): F3 GRPO and SFT on `f2.jsonl` on FinQA prompts, each stopped after about 18 min. IDs `v2_f3_timing`, `v2_f2_timing` are not experiments and are never evaluated. F3 seed 42 restarts in window B, with its step count decided from this measurement and recorded here first | Checks the fix on the real model and sizes G-11 and G-12 before window B opens |
| 2026-12-02 | **F3 keeps 150 steps, the same as R1, M1 and C1; its session limits grow instead.** `v2-g10t-timing` measured 98.9 s/step (10 steps, peak 7.46 GB, wrapper fix confirmed), so 150 steps project to 4.12 h. G5 allows only equal step cuts across all GRPO arms, and R1, M1 and C1 are already done at 150. F3 sessions: training guard 4.5 h, deadline 5.0 h, hard stop 5.4 h. Window B: F3 seeds 42 and 43 in one session, F3 seed 44 paired with an SFT run | Steps and every hyperparameter stay equal across GRPO arms. Cost: about 1.8 h more quota than the 3.0 h planned for each F3 session. A 3.0 h cap would have meant about 105 steps for F3 only, which G5 rules out |
| 2026-12-02 | **FinQA SFT (F1, F2): micro-batch 1 x 8 gradient accumulation, max_len 2048.** The effective batch of 8 is unchanged from the code imitation runs (2 x 4). At 2 x 4 the first backward pass ran out of memory (`v2_f2_timing`). `f2.jsonl` has no row over 2,048 tokens. Learning rate and the F1 training set are fixed here before G-12 | Changes memory only. Rows are padded to the micro-batch, so batch 1 also removes padding. Expected about 2.5-3 h per run (2.2 times D1's tokens) |
| 2026-12-02 | Window B estimate after G-10: G-09 C1 seeds 43, 44 (3.0 h); F3 seeds 42 and 43 (about 4.8 h); F3 seed 44 + F2 (about 4.8 h); F1 (about 3 h); G-13 K track; G-14; G-15. About 25 h of 30 h. The K track stays first in the cut order | Window A ended at about 27.6 h |
| 2026-12-02 | **Second Kaggle account for the remaining sessions, at the user's request.** New notebooks and the lib, data and train-set datasets go to `zhufeng2016`; window A outputs stay on `ycheng22` and are mounted from there after being shared (startup cache with the model weights, vLLM wheels, `v2-g03-imitation`, `v2-g08-seeds`). The data and train sets are byte-identical copies (MANIFEST.sha256 checked locally; notebooks check sets_info.json hashes). No hyperparameter, model, data or code path changes; experiment IDs unchanged | Same T4 x2 image and pinned stack. The user was told that Kaggle allows one account per person and that both accounts could be suspended |
| 2026-12-03 | **F1 training set: rationales built from the FinQA gold programs, on the same 1,565 prompts as `f2.jsonl`** (`tools/build_f1.py`, `train_sets/f1.jsonl`, sha256 7162de41...). Each answer: the evidence sentences, each program step computed out, then `Answer: <gold>`. All 1,565 rows pass the FinQA scorer; one row is over 2,048 tokens and is dropped by the trainer. `sets_info.json` is not changed; `f1_info.json` holds the new hash | Same prompts as F2, so F1 vs F2 compares only who wrote the answers (program trace vs 4B rationale), as S1 vs D1 does in code. Mean answer 158 tokens against F2's 266 |
| 2026-12-03 | **F1 and F2: learning rate 2e-4, 2 epochs, seed 42, untuned on FinQA.** 2e-4 won for both code arms that imitate model answers (S2, D1); S1's grid was flat within 1 pt. Every other setting as fixed on 2026-12-02 (micro-batch 1 x 8, max_len 2048, cosine, 5% warmup). G-12 runs F1 and F2 in parallel (training guard 3.7 h, hard stop 4.8 h). F3 seed 44 moves to a later session | No FinQA budget for a grid. Cost if wrong: F1 and F2 are compared at a rate chosen on code |

| 2026-12-03 | **G-13: F3 seed 44 (GPU 0, settings unchanged) and the K track (GPU 1) in one session** (`tools/build_g13.py`, `lib/lab2/kq.py`). Question writing, all greedy and non-thinking: the 4B paraphrases each of the 723 passages, writes 2 four-option questions per paraphrase (JSON), options are shuffled with a seeded RNG (seed 1234), exact-duplicate questions are dropped, an item is kept only if the 4B picks the right letter given the original passage and does not pick it from the four options alone. K0: base 2B closed book. K2: base + BM25 top-3 passages retrieved with the question text. K1: LoRA r16 continued pre-training on the 723 passages (title + text, loss on every token), lr 2e-4, 3 epochs, micro-batch 1 x 8, max_len 1024, seed 42, untuned. K3: K1 + the same retrieval. Each arm: 4 samples (temperature 0.7) and greedy, letter after 'Answer:'. **The 50-item check (random sample, seed 1234, each item read against its source passage) is done after the session and before any K score is read**; if more than 10% are wrong, K results are not reported | Pairs F3 seed 44 with work that fits beside it, instead of a second session for K. Order change only: step 5.5 put the check before G-13; doing it after generation saves about 2.5 GPU h and the K scores stay unread until it passes. `lab2.sft` gains a raw-text row type for K1; chat rows train exactly as before. Risk: K1 is trained on raw text, so its answer format may drift; the closed-book and retrieval arms show it |
| 2026-12-03 | **K track cut: the 50-item question check found 7 of 50 wrong (14%), above the 10% limit.** 3 clear errors (options that do not answer the question, two correct options, a keyed condition not in the passage) and 4 judged wrong under the written criterion (an example stated as a rule, a question about the wrong thing, "deferred" for "non-deferred", other options also defensible). The check was done by Claude against the source passages before any K score was computed; `tools/score_k.py` refuses to score and no K score has been read. The questions, generations and verdicts are kept (`outputs/v2-g13-f3-k_*/kq_check.md`, `kq_check.json`). K0-K3 are not reported. Also seen: the kept items' correct letters are skewed (A 157, B 117, C 86, D 54 of 414), because the options-only filter dropped more items whose answer was in the 4B's preferred position | The rule in PLAN section 7, applied as written. The 3 clear errors alone are 6%; the outcome depends on 4 borderline judgments by a model, so a human re-check could reverse it. If the user re-checks and finds 5 or fewer wrong, the scores can be computed from the saved generations without new GPU time |
| 2026-12-03 | **Step 6.1 freeze: 22 runs in `reports/frozen_runs.json`** (`tools/freeze.py`), before any test set is opened: S1 5e-5 x3, D1 2e-4 x3, R1 x3, C1 x3, S2 2e-4, P1, M1 x3, F3 x3, F1, F2, plus B0-B3 and F0 (2B, 4B). Adapter and config SHA-256, parent checkpoint, C1's D1 parent, train-file hash, HP, the test-file hashes from MANIFEST, and the library and builder hashes. Not on test: the G-03 losing learning rates (dev tuning), the F3 timing run, K1 (track cut), D2 (dropped). The adapters go to a Kaggle dataset (`llm-lab-v2-adapters`); each notebook checks every adapter hash before merging | PLAN section 4 rule 5 |
| 2026-12-03 | **G-14 and G-15 layout** (`tools/build_test.py`), two sessions run at the same time: `v2-g14-test-code` (all code arms on MBPP+ n=8 and HumanEval+ n=4; B2/B3 thinking on the 120 MBPP+ test tasks with the lowest SHA-256 of id, n=4) and `v2-g14b-fin-g15` (all fintech arms on FinQA and TAT-QA, n=4 + greedy; G-15: the 12 headline code runs on FinQA n=4 + greedy, F1/F2/F3 on MBPP+ n=8). Changes from section 5: the OOD sets (HumanEval+, TAT-QA) move from G-15 into G-14 for **every** arm, because AGENTS.md rule 10 asks every experiment for OOD Pass@1; F1 and F2 also get MBPP+ (about 20 min), although they are not headline arms. Headline arms run first. Estimate about 3.2 h + 3.5 h on zhufeng2016 (about 16 h left) | Fixed before the runs |
