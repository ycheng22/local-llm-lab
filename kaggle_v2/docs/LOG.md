# Kaggle v2: detailed log

Plan: [PLAN.md](../PLAN.md). Steps: [STEPS.md](../STEPS.md). GPU hours used so far: **0.00 of 30.00** (window A, quota read 2026-12-01 13:30 UTC).

## Phase 0: Foundation (started 2026-12-01)

### 0.1 Scaffold
`kaggle_v2/{lib,tools,kernels,data,scripts,reports,blog}`. The library is the package `lab2`, uploaded as the private dataset `llm-lab-v2-utils`. v1 datasets are untouched. `.gitignore` ignores `lib/` globally, so `kaggle_v2/lib/` is re-included.

### 0.2 Startup cache
Kernel `v2-startup-cache` (CPU, internet on), two versions:

| Version | Result |
| :--- | :--- |
| 1 | Built in 3.3 min. Superseded: it cached only the packages that differed from the image, and its load check ran on the image's transformers 5.20.2, not on the pinned 5.16.1 |
| 2 (used) | Built in 4.2 min. All 11 wheels cached and installed before the load check; `pip check` reports nothing about the pinned packages. Text-only load passes for 2B (1,881,825,088 parameters) and 4B (4,205,751,296), vocabulary 248,320 for both |

**Finding: the image drifted.** v1 relied on the image for transformers 5.16.1 and peft 0.20.0; on 2026-12-01 it ships 5.20.2 and 0.21.2 (torch is still 2.11.0). All pins now come from the cache.

**Finding: the thinking flag works on both models.** With `enable_thinking=False` the prompt ends in an empty think block; with `True` it ends in an open `<think>`, for 2B and 4B alike.

Output size is 14.0 of 20 GB. Sizes and SHA-256 are in `CACHE_MANIFEST.json`.

### 0.3 Verifier v2
Kernel `v2-hello`, Kaggle CPU, internet off: **12 of 12 reference cases pass, 29 of 29 attack cases fail**, 4.4 s, uid drop active. An earlier offline Docker run (`python:3.13-slim`, never on the Windows host) gave the same results except the numpy case, because that image has no numpy.

Limits: the file and process attacks are stopped by the audit hook first, so the uid drop behind it is active but not exercised separately. The hook does not stop native-code exploits.

### 0.4 Generation helper
Explicit `enable_thinking` (no default), answer after `</think>`, code extraction, batching, truncation and loop counters. In `v2-hello` both greedy 2B samples passed the verifier. Both prompts had the same token length, so **padded batching was not exercised**; that is the G0 parity check.

### Setup timing (`v2-hello`, CPU)

| Part | Seconds |
| :--- | ---: |
| Internet probe | 32.0 |
| Wheels | 23.0 |
| Verifier checks | 4.5 |
| Load 2B (CPU) | 36.6 |
| Start to loaded | 101.3 |

The probe time was DNS timeouts; it now connects to IP addresses directly and took 4.0 s in `v2-data-audit`. GPU timing follows in G-00. CPU generation is very slow (0.05 to 0.5 tokens/s) and is not used for any result.

**Phase 0 status:** complete on CPU. GPU hours used: 0.00. AGENTS.md rule 10 metrics do not apply (no experiment was run).

## Phase 1: Data (started 2026-12-01)

Two notebooks keep reference code offline: `v2-data-fetch` (internet on, downloads pinned sources, executes nothing from them) and `v2-data-audit` (internet off, converts, runs references, audits, splits, hashes).

`v2-data-fetch` version 1 failed on the three CFR files only (eCFR returns HTTP 406 unless gzip is accepted); fixed in version 2. Counts seen: MBPP+ v0.2.0 378 tasks, HumanEval+ v0.1.10 164, MBPP full 974, OpenCodeInstruct shard 0 100,000 rows, FinQA test 1,147.

The fetch completed in version 2. TAT-QA: the repository license file is MIT, its README puts the dataset under CC BY 4.0; the plan's CC-BY-4.0 stands.

### Frozen data (`v2-data-audit` version 2, 7.8 min, internet off)

Hashes: [MANIFEST.sha256](../data/MANIFEST.sha256). Full audit: [audit.json](../data/audit.json). Files are read-only from 2026-12-01 and uploaded as the private dataset `llm-lab-v2-data`.

| File | Rows | Content |
| :--- | ---: | :--- |
| `code_test_mbppplus` | 378 | Frozen headline test, 40,940 inputs |
| `code_test_humanevalplus` | 164 | Frozen transfer test, 124,169 inputs |
| `code_dev` | 200 | 90 MBPP + 110 OpenCodeInstruct |
| `code_train` | 2,434 | 434 MBPP + 2,000 OpenCodeInstruct |
| `fin_train` / `fin_dev` | 2,101 / 452 | FinQA |
| `fin_test_finqa` / `fin_test_tatqa` | 400 / 200 | Frozen test / frozen transfer |
| `reg_sections` / `reg_passages` | 124 / 723 | 12 CFR 1002, 1022, 1026 as of 2026-11-02 |

Checks:
- Every code reference passes verifier v2. For MBPP+ and HumanEval+ the expected values are the reference outputs, and a second run of the reference reproduces all of them.
- A solution that returns a constant wrong string fails all 542 test tasks.
- Version 1 of the audit lost 2 MBPP+ and 4 HumanEval+ tasks to a few extreme inputs (memory, output size, oracle failures) and one reference took 44 s. Version 2 drops such inputs instead: 75 (58 slow, 16 too large, 1 memory) in 8 MBPP+ tasks and 84 in 6 HumanEval+ tasks. Slow-call drops depend on machine speed, so the frozen file, not the script, is the definition of the test set.
- Leakage against the code tests: 87 training candidates removed (2 exact, 10 by 13-gram, 75 by function name; the collision list is in `audit.json`). A further 541 candidates that overlap dev were removed; most are OpenCodeInstruct boilerplate sharing a 13-gram.
- OpenCodeInstruct: 4,500 candidates were taken from shard 0 after filtering, 4,485 references pass.
- FinQA: the official splits share no page, but 243 of 278 test reports also appear in train. After removal no report is shared between train, dev and test.
- Normaliser: gold against itself 3,615 of 3,615, printed answers 3,534 of 3,534, sign flips and x10 accepted 0 of 3,516, +5% accepted 14 of 3,516 (0.4%, due to coarse printed rounding).
- The EvalPlus special oracles are reproduced (8 set-equality names, of which 7 are in this release, and 3 not-none tasks, Mbpp/558 and 581, HumanEval/32). Mbpp/164 and 295 are not part of MBPP+ v0.2.0.

Known limits: HumanEval+ has no visible example tests (`n_visible` 0), so visible-test selection is reported for MBPP+ only. The supplements and appendices of the regulations are not in the corpus, only the sections. The sample BM25 query on rescission ranked the right section (1026.15) third.

**Phase 1 status:** complete. GPU hours used: 0.00.

## Phase 2: Smoke and baselines

### G-00 smoke (`v2-g00-smoke` version 1, T4 x2, 1.07 h, experiment `v2_g00_smoke`)

Dev and train data only. Nothing here is a model comparison.

| Check | Result | Gate |
| :--- | :--- | :--- |
| Verifier suite on the GPU image | 12 of 12 reference and 29 of 29 attack cases | G0 met |
| Batched greedy text identical to single-prompt (50 dev prompts, 256 tokens) | padded 16 rows 44, padded 8 rows 46, equal-length 45; 8 copies of one prompt 13 of 15; repeat of single 15 of 15 | G0 not met (98%) |
| Pass/fail identical to single-prompt | 50 of 50 in all modes | |
| OPD, fp16 teacher | out of memory | G2 failed |
| OPD, 4-bit teacher | 10 steps, finite loss, **0 updates applied**, 89.1 s/step, peak 12.5 GB | G2 failed |
| GRPO G=8, batch 2 x 8 | 10 steps, 6 updates applied, 61.1 s/step, peak VRAM 9.5 GB, peak RAM 2.5 GB | G5 missed (3.39 h for 200 steps) |
| vLLM | failed while compiling (`-lcuda` not found), 5.6 min | retry in G-00b |

Decisions are in PLAN section 12.

Throughput of Hugging Face `generate` (one T4, shared CPU):

| Case | s per sample | tok/s | mean tokens | truncated |
| :--- | ---: | ---: | ---: | ---: |
| 2B non-thinking, 32 / 64 / 96 rows | 1.29 / 1.05 / 1.14 | 143 / 169 / 158 | 184 / 176 / 180 | 2.1% / 0% / 1.0% |
| 2B non-thinking, equal length, 64 rows | 1.58 | 111 | 175 | 1.0% |
| 2B thinking, 16 rows | 8.54 | 113 | 962 | 15.6% |
| 4B non-thinking, 32 rows | 3.21 | 77 | 247 | 9.4% |
| 4B thinking, 8 rows | 23.3 | 39 | 898 | 6.3% |

The plan assumed 0.5 s per sample and named 1 s as the point where exploratory arms lose test-set evaluation; 1.05 s is just over it.

Problems found:
- Startup took 25.5 s (target 3 min), but the first load of the 2B weights took another 7 min and the 4B 11 min: mmap loading from the mount streams at about 11-13 MB/s. A parallel prefetch is added and timed in G-00b.
- The smoke's success check was too weak: `rc 0`, finite loss and finite parameters, while the OPD run had not trained. Found by reading the saved scaler (scale backed off to 64) and adapter (all `lora_B` zero).
- The cause of the NaN gradients in OPD is not known. One difference from GRPO is left padding between different prompts in one micro-batch; G-00b tested that and excluded it.

### G-00b (`v2-g00b-smoke` version 1, T4 x2, 0.42 h, experiment `v2_g00b_smoke`)

- vLLM 0.34.0, second attempt (24.6 min, so the 30-minute allowance is used up): the 2B runs. Non-thinking 192 samples, 0.21 s per sample, 881 tok/s, 34.9% pass (HF on the same 24 tasks: 37.5% to 39.1%). Thinking 32 samples, 2.25 s per sample, 25.0% pass against 46.9% for HF, 28% at the token cap against 16%. These samples are too few to judge either way; the acceptance rule is in PLAN section 12.
- Engine start took 550 s, of which 450 s was first-run set-up. (Corrected after G-02: this was attributed to compiling the `norm` kernel, but that takes about a minute, and the saved kernel cache did not shorten the next start. Cause still open.) The 4B was still loading when the limit hit.
- Gradient diagnostic (fp16 autocast, LoRA r16, no optimizer step), 5 layouts x 2 losses x 3 loss scales: all 10 cases finite at scale 1; cross-entropy overflows at 1,024 in all 5 layouts; reverse KL overflows only at 65,536. Left padding, right padding and no padding behave alike, so padding does not explain the NaN gradients of OPD. Start-up of the loss scaler (65,536 halved per failed step, 64 after 10 steps) is the likely cause; it was not proven on the OPD trainer itself.
- Parallel read of the 13.9 GB of weights: 29.8 s (465 MB/s) and the 2B then loads in 8.8 s.

GPU quota used so far: 1.50 h (G-00 1.07, G-00b 0.42), plan 2.0 h.

### G-01 baselines (`v2-g01-baselines` version 1, T4 x2, 2.52 h, experiment `v2_g01_baselines`)

Dev set only (200 code tasks; thinking on the fixed 120-task subset; FinQA dev 452). Scored on CPU (`v2-g01-score`, `v2-g01-score-fn`; the second scoring reproduced every verdict). Numbers: [g01.json](../reports/g01.json). T=0.7, top-p 0.9, seed 1234, cap 512 non-thinking, 2,048 thinking. No unfinished job.

| Run (vLLM unless noted) | Tasks x n | Pass@1 | Pass@4 | Pass@8 | Function-only Pass@1 | Truncated | s/sample |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 2B non-thinking | 200 x 8 | 49.9% | 67.2% | 72.5% | 50.3% | 5.6% | 0.18 |
| B0 with HF `generate` | 200 x 8 | 51.4% | 69.9% | 74.5% | 51.6% | 5.4% | 1.22 |
| B1 2B thinking | 120 x 4 | 36.5% | 60.0% | n/a | 37.3% | 36.7% | 1.30 |
| B1 with HF `generate` | 120 x 2 | 39.6% | n/a | n/a | 40.4% | 35.8% | 8.78 |
| B2 4B non-thinking | 200 x 8 | 67.8% | 80.3% | 84.5% | 67.8% | 10.2% | 0.72 |
| B3 4B thinking | 120 x 4 | 71.9% | 86.7% | n/a | 73.3% | 6.0% | 3.18 |
| F0 2B FinQA, n=4 (greedy) | 452 x 4 | 63.2% (63.3%) | 77.4% | n/a | n/a | 5.1% | 0.37 |
| F0 4B FinQA, n=4 (greedy) | 452 x 4 | 70.2% (71.2%) | 79.0% | n/a | n/a | 11.7% | 1.45 |

On the 120 tasks the non-thinking Pass@1 is 48.2% (2B) and 66.8% (4B).

Paired differences in Pass@1, bootstrap 95% CI over tasks (10,000 resamples):

| Comparison | Difference | 95% CI |
| :--- | ---: | :--- |
| vLLM minus HF, 2B non-thinking | -1.4 pt | [-3.6, +0.6] |
| vLLM minus HF, 2B thinking | -3.1 pt | [-8.6, +2.3] |
| 4B minus 2B, both non-thinking | +17.8 pt | [+13.8, +21.9] |
| 4B thinking minus 2B non-thinking (120) | +23.7 pt | [+17.4, +30.0] |
| 2B thinking minus non-thinking (120) | -11.8 pt | [-17.2, -6.6] |
| 4B thinking minus non-thinking (120) | +5.1 pt | [+1.2, +9.3] |
| 4B minus 2B, FinQA n=4 | +7.0 pt | [+4.3, +9.9] |

Findings:
- **Thinking hurts the 2B and helps the 4B.** 34% of 2B thinking samples never close the thinking block in 2,048 tokens; only 0.8% are detected as loops. Among 2B thinking samples that are not truncated 57.6% pass, but that subset favours easy tasks and is not comparable with the 48.2%. With a larger cap the result could differ.
- vLLM accepted, G1 met in both modes, non-thinking 4B chosen as teacher (PLAN section 12).
- The 4B hits the 512-token cap on 10% of code and 12% of FinQA samples; 109 of its 111 syntax failures are truncated answers. Its non-thinking scores are scores under that cap.
- 8 to 10% of non-thinking samples stop at module level, mostly on the model's own `assert`. Graded without them, Pass@1 moves by 0.1 to 0.3 pt, so this is not a hidden source of gain. The function-only score stays as a secondary column.
- The CI treats FinQA questions as independent, although several can come from one report.

| AGENTS.md rule 10 | Value |
| :--- | :--- |
| Pass@1 / @4 / @8 | table above |
| OOD Pass@1 | not run: HumanEval+ and TAT-QA stay closed until Phase 6 |
| Peak VRAM | 12.95 GB per GPU (vLLM reserves 85% of memory in advance) |
| Peak RAM | 7.4 GB |
| Wall time / GPU quota hours | 2.52 h |

Speed: vLLM start 567 s with the kernel build, 94 s warm. Model copy 13.9 GB in 54 s (256 MB/s). The kernel cache from this session is mounted in later sessions.

**Phase 2 status:** complete. GPU quota used 4.02 h of 30 h (plan 6.0 h). G0 verifier part met and text part not met, G1 met, G2 failed (D2 dropped), G5 missed (150 GRPO steps).

## Phase 3: Imitation

G-02 (`v2-g02-samples`) started 2026-12-01 19:13 UTC.

### G-02 training samples (`v2-g02-samples` version 1, T4 x2, 3.23 h, experiment `v2_g02_samples`)

Training prompts only, vLLM, T=0.7, top-p 0.9, seed 1234, cap 512. Nothing unfinished. Verified on CPU (`v2-g02-score`).

| Samples | Count | Verified | Function-only | Truncated | s/sample |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2B code, 2,434 x 8 | 19,472 | 52.2% | 52.4% | 5.0% | 0.21 |
| 4B code, 2,434 x 4 | 9,736 | 70.7% | 71.1% | 8.9% | 0.93 |
| 4B FinQA, 2,101 x 2 | 4,202 | 73.3% | n/a | 9.9% | 1.70 |

Base 2B passes of 8 per prompt: 0: 554, 1-7: 1,290 (the M1 pool), 8: 590. Sets built by `tools/build_sets.py` (hashes in `train_sets/sets_info.json`): 1,754 shared prompts for S1, S2, D1; 1,263 P1 pairs; 1,565 F2 rows. **G3 met.**

| AGENTS.md rule 10 | Value |
| :--- | :--- |
| Pass@k, OOD Pass@1 | not a model comparison (training prompts) |
| Peak VRAM / RAM | 12.96 GB per GPU (vLLM reservation) / 8.1 GB |
| Wall time / GPU quota hours | 3.23 h (total used 7.26 of 30 h; plan for G-00 to G-02 was 10.0 h) |

vLLM still needed 580 s to start in the first process of each GPU, so the saved `flashinfer` cache did not help; G-03 saves the CUDA and triton caches too.

G-03 (`v2-g03-imitation`) started 2026-12-01 22:50 UTC.

### G-03 imitation (`v2-g03-imitation` version 1, T4 x2, 5.29 h)

Hit the 5.0 h deadline. Every step that ran returned 0. Each SFT run: 1,754 rows, 2 epochs, 440 of 440 optimizer updates, 96 of 96 LoRA B matrices non-zero, nothing non-finite, guard not triggered, 68-72 min (9.2-9.8 s per step), peak 9.5 GB (torch).

| Run | Train loss, first to last log | Dev evaluated |
| :--- | :--- | :--- |
| `v2_s1_lr5e-5_seed42` | 0.363 to 0.174 | yes |
| `v2_s1_lr1e-4_seed42` | 0.358 to 0.153 | yes, plus HF and vLLM greedy |
| `v2_s1_lr2e-4_seed42` | 0.350 to 0.128 | no, deadline |
| `v2_s2_lr5e-5_seed42` | 0.160 to 0.085 | yes |
| `v2_s2_lr1e-4_seed42` | 0.159 to 0.072 | yes |
| `v2_s2_lr2e-4_seed42` | 0.157 to 0.060 | no, deadline |
| `v2_d1_lr1e-4_seed42` | 0.242 to 0.111 | yes |
| `v2_d1_lr2e-4_seed42` | 0.240 to 0.091 | yes |
| `v2_d1_lr5e-5_seed42` | not started | no |

P1 and the base greedy pair were not started. G-03b (`v2-g03b-imitation`, started 2026-12-02 05:16 UTC) runs exactly the skipped steps (PLAN section 12). The plan's 3.0 h for G-03 assumed much faster SFT; the measured 70 min per run also sets G-08.

vLLM start: the first process on each GPU took 640 s and 746 s, later processes in the same session 60-70 s. So the slow start is a per-machine cache that is built once, which is consistent with a JIT compile. The session saved 188 MB of caches (`.triton` 184 MB) to `vllm_cache.tgz`; G-03b restores it and shows whether it carries across sessions. Session peak 12.96 GB per GPU (`nvidia-smi`), system RAM 8.2 GB.

G-03 dev scores (`v2-g03-score`, CPU), same settings and B0 as for G-05. Tuning results; the three-rate grid is not complete until G-03b, and dev numbers of tuned arms are not findings (PLAN section 12).

| Run | Pass@1 | Pass@4 | Pass@8 | Pass@1 minus B0 [95% CI] | Function-only | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `v2_s1_lr5e-5_seed42` | 47.1% | 62.6% | 67.5% | -2.8 pt [-6.4, +0.8] | 47.1% | 0.8% | 132 |
| `v2_s1_lr1e-4_seed42` | 46.7% | 62.3% | 66.5% | -3.2 pt [-6.9, +0.4] | 46.7% | 0.9% | 133 |
| `v2_s2_lr5e-5_seed42` | 54.1% | 67.9% | 72.0% | +4.2 pt [+1.5, +7.1] | 54.5% | 3.1% | 198 |
| `v2_s2_lr1e-4_seed42` | 54.2% | 67.4% | 71.0% | +4.2 pt [+1.5, +7.1] | 54.4% | 3.4% | 200 |
| `v2_d1_lr1e-4_seed42` | 54.8% | 69.1% | 74.0% | +4.8 pt [+1.9, +7.8] | 54.8% | 6.3% | 239 |
| `v2_d1_lr2e-4_seed42` | 56.6% | 70.4% | 74.5% | +6.6 pt [+3.4, +9.9] | 56.7% | 7.1% | 242 |

Merge check (PLAN section 12): greedy dev answers of `v2_s1_lr1e-4_seed42`, HF with the adapter attached against vLLM on the merged copy. Verdicts agree on 200 of 200 tasks (192 answers are identical text), Pass@1 52.0% in both. With 100% agreement the rule (at most 5 pt below the base pair's agreement, Pass@1 within 3 pt) is met whatever the base pair shows, so **vLLM on merged adapters is accepted**. The base pair runs in G-03b for the record.

### G-03b rest of the grid (`v2-g03b-imitation` version 1, T4 x2, 1.40 h)

All twelve steps returned 0, nothing skipped. `v2_d1_lr5e-5_seed42`: 440 of 440 updates, 96 of 96 LoRA B non-zero, nothing non-finite, 67 min (9.0 s/step). `v2_p1_seed42` (DPO, 1,263 pairs): 157 of 158 updates (the loss scaler skipped one step with a non-finite gradient, as designed), 96 of 96 LoRA B non-zero, no non-finite parameters, reference pass 9.0 min, training 45 min (17.1 s/step), peak 8.6 GB. Scored on CPU (`v2-g03b-score`).

| Run | Pass@1 | Pass@4 | Pass@8 | Pass@1 minus B0 [95% CI] | Function-only | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `v2_s1_lr2e-4_seed42` | 46.2% | 61.2% | 65.5% | -3.8 pt [-7.6, +0.1] | 46.2% | 0.8% | 134 |
| `v2_s2_lr2e-4_seed42` | 55.6% | 67.6% | 71.5% | +5.6 pt [+2.7, +8.7] | 55.6% | 2.8% | 200 |
| `v2_d1_lr5e-5_seed42` | 54.4% | 68.0% | 72.5% | +4.4 pt [+1.6, +7.3] | 54.6% | 6.4% | 237 |
| `v2_p1_seed42` | 25.1% | 39.8% | 45.5% | -24.8 pt [-29.2, -20.4] | 25.4% | 79.5% | 440 |

Full grid, dev Pass@1 (n=8) of seed 42:

| Arm | 5e-5 | 1e-4 | 2e-4 | Winner |
| :--- | ---: | ---: | ---: | :--- |
| S1 (reference solutions) | **47.13%** | 46.69% | 46.19% | 5e-5 |
| S2 (own verified samples) | 54.13% | 54.19% | **55.56%** | 2e-4 |
| D1 (4B teacher samples) | 54.38% | 54.75% | **56.56%** | 2e-4 |

**Step 3.2 is complete; winners frozen in PLAN section 12.** Picking the best of three inflates these numbers, so they are not findings. What the grid does show without selection: every S1 rate is below B0 (-2.8 to -3.8 pt, intervals reaching about zero) and every S2 and D1 rate is above it (+4.2 to +6.6 pt, intervals above zero). Imitating the dataset's reference solutions hurts or does nothing; imitating verified model answers helps, whether they are the 2B's own or the 4B's.

P1 broke down: 79.5% of answers run to the 512-token cap with long loops of comments that argue with the code (for example repeated "Actually, ..." lines inside a divisor loop). During training the log-probabilities of chosen and rejected answers both fell (from about -2.4 and -2.7 to -20.6 and -31.5 nats) while the margin grew: DPO pushed both answers down and moved probability to text that neither contains. One untuned config; reported as run (PLAN section 12).

Merge check, base pair: HF and vLLM greedy agree on 199 of 200 verdicts (58.5% against 58.0%). Together with the adapter pair (200 of 200), the rule is met.

The restored kernel cache works across sessions: the first vLLM start on each GPU took 149 s and 56 s (G-03: 640 s and 746 s). The slow start was a JIT compile cache. Session peak 12.96 GB per GPU (`nvidia-smi`), system RAM 8.2 GB.

## Phase 4: GRPO

G-05 (`v2-g05-r1`) started 2026-12-01 22:52 UTC, at the same time as G-03. G-06 (`v2-g06-grpo`, R1 seed 44 on GPU 0, M1 seed 42 on GPU 1) started 2026-12-02 01:30 UTC.

### G-05 R1 seeds 42 and 43 (`v2-g05-r1` version 1, T4 x2, 2.60 h)

All six steps returned 0, nothing skipped. Both runs: 150 of 150 optimizer updates, 96 of 96 LoRA B matrices non-zero, no non-finite gradients, loss or parameters, guard not triggered. Merging into the checkpoint and loading in vLLM worked.

| Run | s/step | Train hours | Peak VRAM (torch) | Reward, steps 1-25 | Reward, steps 126-150 | Mean length, first to last 25 | Clipped at 512, first to last 25 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `v2_r1_seed42` | 56.6 | 2.36 | 9.51 GB | 0.378 | 0.540 | 260 to 145 tokens | 13.0% to 6.5% |
| `v2_r1_seed43` | 54.6 | 2.28 | 8.55 GB | 0.400 | 0.555 | 237 to 168 tokens | 13.3% to 3.7% |

The training reward is measured on a different prompt in each step, so its rise is not a dev result. vLLM start without the G-03 cache: 330 s and 626 s. Session peak by `nvidia-smi` 12.95 GB per GPU, system RAM 8.1 GB.

G-05 dev scores (`v2-g05-score`, CPU), 200 dev tasks, n=8, vLLM, T=0.7, top-p 0.9, cap 512, same settings as B0 in G-01. Paired bootstrap over tasks, 10,000 resamples, seed 1234.

| Run | Pass@1 | Pass@4 | Pass@8 | Pass@1 minus B0 [95% CI] | Function-only Pass@1 | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| B0 (G-01) | 49.9% | 67.2% | 72.5% | | | 5.6% | 209 |
| `v2_r1_seed42` | 53.6% | 67.8% | 71.0% | +3.6 pt [+0.9, +6.6] | 53.6% | 2.3% | 118 |
| `v2_r1_seed43` | 54.9% | 68.0% | 71.5% | +4.9 pt [+1.8, +8.1] | 54.9% | 2.6% | 151 |

Findings so far (two of three seeds, dev only, R1 is not tuned on dev so these numbers are not inflated by selection):
- R1 raises Pass@1 by 3.6 to 4.9 pt, both intervals above zero.
- Pass@4 is unchanged and Pass@8 drops by 1.0 to 1.5 pt for these two seeds. Seed 44 (G-06, below) does not repeat the drop, so there is no Pass@8 finding.
- Dev answers are shorter (118 and 151 tokens against 209 for B0) and truncate less often (2.3% and 2.6% against 5.6%).

### G-06 R1 seed 44 and M1 seed 42 (`v2-g06-grpo` version 1, T4 x2, 2.61 h)

All six steps returned 0, nothing skipped. Both runs 150 of 150 updates, 96 of 96 LoRA B non-zero, nothing non-finite, guard not triggered. `v2_r1_seed44`: 58.6 s/step, 2.44 h, 8.58 GB. `v2_m1_seed42`: 54.2 s/step, 2.26 h, 8.60 GB. Session peak 12.96 GB per GPU, system RAM 8.7 GB.

| Run | Pass@1 | Pass@4 | Pass@8 | Pass@1 minus B0 [95% CI] | Function-only | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `v2_r1_seed44` | 52.9% | 68.9% | 74.0% | +3.0 pt [+0.4, +5.8] | 52.9% | 6.3% | 155 |
| `v2_m1_seed42` | 53.9% | 68.4% | 72.0% | +3.9 pt [+1.1, +7.0] | 54.0% | 1.6% | 138 |

R1 over three seeds (not tuned on dev): Pass@1 53.6, 54.9, 52.9%, mean 53.8% (+3.9 pt over B0); each seed's interval is above zero. Pass@8 71.0, 71.5, 74.0% against 72.5%: no consistent change. **Step 4.1 is complete.**

G-07 (`v2-g07-m1`, M1 seeds 43 and 44) started 2026-12-02 05:16 UTC next to G-03b.

G-08 (`v2-g08-seeds`, S1 at 5e-5 and D1 at 2e-4, seeds 43 and 44) started 2026-12-02 06:54 UTC next to G-07.

### G-07 M1 seeds 43 and 44 (`v2-g07-m1` version 1, T4 x2, 2.85 h)

All six steps returned 0, nothing skipped. Both runs 150 of 150 updates, 96 of 96 LoRA B non-zero, nothing non-finite, guard not triggered; 60.8 and 60.3 s/step (2.53 and 2.51 h), peak 9.1 and 8.9 GB. vLLM start without the cache (G-07 did not mount it): 550 and 632 s. Scored on CPU (`v2-g07-score`).

| Run | Pass@1 | Pass@4 | Pass@8 | Pass@1 minus B0 [95% CI] | Function-only | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `v2_m1_seed43` | 54.7% | 68.8% | 73.5% | +4.8 pt [+2.0, +7.5] | 54.7% | 4.1% | 188 |
| `v2_m1_seed44` | 54.8% | 69.6% | 74.0% | +4.8 pt [+2.1, +7.6] | 54.8% | 5.1% | 171 |

**Step 4.2 is complete.** Three-seed means on dev (neither arm tuned on dev):

| Arm | Pass@1 | Pass@4 | Pass@8 | Seeds, Pass@1 |
| :--- | ---: | ---: | ---: | :--- |
| B0 | 49.9% | 67.2% | 72.5% | |
| R1 (all prompts) | 53.8% | 68.2% | 72.2% | 53.6, 54.9, 52.9 |
| M1 (prompts B0 solves 1-7 of 8) | 54.4% | 68.9% | 73.2% | 53.9, 54.7, 54.8 |

Both GRPO arms gain about 4 to 4.5 pt Pass@1 on dev, in every seed. M1 is 0.6 pt above R1, which is smaller than the spread between seeds: on dev, filtering out prompts that are always or never solved does not change the result at 150 steps. The gain is in Pass@1; Pass@4 and Pass@8 move by less than 1 pt.

### Midpoint review (step 4.3, 2026-12-02 08:15 UTC)

See PLAN section 12. Window A: 22.7 h used at 08:10 UTC; with G-08 and G-10 about 27.5 of 30 h. Sessions G-00 to G-07 and G-03b done; G-08 and G-10 (C1 seed 42, F3 seed 42) running in window A ahead of schedule. No headline arm changes.


## Phase 5: Combination and fintech

G-10's content (`v2-g10-grpo`: C1 seed 42 on GPU 0, F3 seed 42 on GPU 1) started 2026-12-02 08:12 UTC in window A, before G-09 (PLAN section 12).

### G-08 S1 and D1 seeds 43 and 44 (`v2-g08-seeds` version 1, T4 x2, 2.45 h)

Frozen winners: S1 at 5e-5, D1 at 2e-4. All twelve steps returned 0, nothing skipped. All four runs 440 of 440 updates, 96 of 96 LoRA B non-zero, nothing non-finite, guard not triggered; 8.2-9.1 s/step (61-68 min), peak 9.5 GB (torch). Scored on CPU (`v2-g08-score`).

| Run | Pass@1 | Pass@4 | Pass@8 | Pass@1 minus B0 [95% CI] | Function-only | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `v2_s1_lr5e-5_seed43` | 46.9% | 62.6% | 68.5% | -3.0 pt [-6.5, +0.5] | 46.9% | 0.6% | 134 |
| `v2_s1_lr5e-5_seed44` | 47.0% | 64.0% | 69.5% | -2.9 pt [-6.3, +0.6] | 47.0% | 0.8% | 132 |
| `v2_d1_lr2e-4_seed43` | 55.0% | 67.5% | 72.5% | +5.1 pt [+2.2, +8.1] | 55.2% | 8.8% | 250 |
| `v2_d1_lr2e-4_seed44` | 55.0% | 68.5% | 73.0% | +5.1 pt [+1.9, +8.3] | 55.1% | 7.1% | 242 |

**Step 5.1 is complete.** Three-seed dev means: S1 47.0% (47.1, 46.9, 47.0; Pass@8 68.5%), D1 55.5% (56.6, 55.0, 55.0; Pass@8 73.3%). Seeds 43 and 44 were not selected on dev, so they are the cleaner dev estimate: S1 about 3 pt below B0 and D1 about 5 pt above, in every seed. The headline comparisons H1 (S1 against B0) and H2 (D1 against S1) are decided on the frozen tests in G-14.

### G-10 C1 seed 42 and F3 seed 42 (`v2-g10-grpo` version 1, T4 x2)

`v2_c1_seed42` (GRPO starting from `v2_d1_lr2e-4_seed42`): 150 of 150 updates, 96 of 96 LoRA B non-zero, nothing non-finite, guard not triggered; 61.2 s/step (2.55 h), peak 9.5 GB, RAM 2.5 GB. Train reward about 0.56 at the start, 0.59-0.66 at the end. Chain merge base, then D1, then C1; dev with vLLM (load 135 s, cache mounted). Scored on CPU (`v2-g10-score`).

| Run | Pass@1 | Pass@4 | Pass@8 | Pass@1 minus B0 [95% CI] | Function-only | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `v2_c1_seed42` | 57.1% | 70.1% | 74.0% | +7.2 pt [+4.1, +10.4] | 57.4% | 8.8% | 238 |

Paired against the same seed: C1 minus R1 seed 42 +3.6 pt [+0.6, +6.5] (H4 on dev, one seed); C1 minus its starting point D1 seed 42 +0.6 pt [-1.4, +2.6]. One seed only: GRPO on top of D1 adds little to D1 itself, and C1's lead over R1 comes mostly from the D1 start. Seeds 43 and 44 (G-09, window B) decide.

`v2_f3_seed42` failed at step 0 with out-of-memory: the generate-wrapper bug in PLAN section 12 (fixed, nothing retrained). Its merge and dev steps ran on a missing adapter and failed too (queues have no dependencies); harmless.

### FinQA timing (`v2-g10t-timing`, T4 x2, about 0.33 h, not an experiment)

| Run | Result | s/step | Projection | Peak VRAM (torch) |
| :--- | :--- | ---: | :--- | ---: |
| `v2_f3_timing` (F3 GRPO, fixed wrapper) | 10 steps, 10 updates, 96 of 96 LoRA B non-zero, stopped by its guard as designed | 98.9 | 4.12 h for 150 steps | 7.46 GB |
| `v2_f2_timing` (SFT on `f2.jsonl`, batch 2 x 4, max_len 2048) | out-of-memory in the first backward pass (3.72 GiB more needed at 11.85 GiB in use) | 39.6 (first step) | | |

The wrapper fix works on the real model: F3's peak fell from more than 14 GB to 7.5 GB. F3 steps are 1.6 times as long as code steps (61 s): FinQA prompts are longer and answers have reward 0.125 at step 5 (code about 0.5), so more answers run long. F2 with two 2,048-token rows per micro-batch needs logits for 4,096 positions over a 248k vocabulary, which does not fit next to the model. Token counts with the Qwen tokenizer: `f2.jsonl` 1,565 rows, mean 1,284 tokens, longest 2,048 (none dropped at max_len 2048), 2.2 times the tokens of `d1.jsonl` (mean 520).

Decisions recorded in PLAN section 12 before any window B run: F3 keeps 150 steps; FinQA SFT uses micro-batch 1 x 8.

**Window A closes at about 27.6 of 30 h.** The remaining 2.4 h are too short for any planned session and are left unused. Window B opens 2026-12-05 00:00 UTC.

### Second Kaggle account (PLAN section 12)

From 2026-12-02 the sessions run on `zhufeng2016`. `v2-mount-check` (CPU, not an experiment) found every input exactly once: the lib, data and train-set copies on `zhufeng2016`; the startup cache with the 2B weights, the vLLM wheels, the vLLM kernel cache and the D1 adapters for seeds 42-44, mounted from `ycheng22`. Train-set hashes match `sets_info.json`.

G-09 (`v2-g09-c1`: C1 seeds 43, 44; hard stop 3.9 h) and G-11 (`v2-g11-f3`: F3 seeds 42, 43; training guard 4.5 h, hard stop 5.4 h) started 2026-12-03 03:00 UTC on `zhufeng2016`.

### G-09 C1 seeds 43 and 44 (`v2-g09-c1` version 1, `zhufeng2016`, T4 x2, about 2.7 h)

All eight steps returned 0, nothing skipped. Both runs 150 of 150 updates, 96 of 96 LoRA B non-zero, nothing non-finite, guard not triggered; 57.2 and 58.6 s/step (2.39 and 2.44 h), peak 6.75 GB (seed 42 before the wrapper fix: 9.5 GB), RAM 2.5 GB. Scored on CPU (`v2-g09-score`).

| Run | Pass@1 | Pass@4 | Pass@8 | Pass@1 minus B0 [95% CI] | minus R1 same seed | minus D1 same seed | Function-only | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: | ---: | ---: |
| `v2_c1_seed43` | 55.9% | 69.0% | 73.0% | +5.9 pt [+3.1, +8.9] | +1.0 [-2.4, +4.4] | +0.9 [-0.9, +2.6] | 56.0% | 7.4% | 249 |
| `v2_c1_seed44` | 55.3% | 67.1% | 71.5% | +5.4 pt [+2.3, +8.6] | +2.4 [-0.4, +5.2] | +0.3 [-1.6, +2.2] | 55.3% | 4.3% | 236 |

**Three-seed dev means** (seeds 42, 43, 44):

| Arm | Pass@1 | Pass@4 | Pass@8 |
| :--- | ---: | ---: | ---: |
| B0 | 49.9% | 67.2% | 72.5% |
| R1 (GRPO from base) | 53.8% | 68.2% | 72.2% |
| D1 (4B distillation) | 55.5% | 68.8% | 73.3% |
| C1 (GRPO from D1) | 56.1% | 68.7% | 72.8% |

Paired over tasks, all samples of the three seeds pooled: C1 minus B0 +6.2 pt [+3.5, +8.9]; C1 minus R1 +2.3 pt [-0.0, +4.7] (H4 on dev); C1 minus D1 +0.6 pt [-0.4, +1.6]. Seed 42's +3.6 pt over R1 did not repeat (+1.0 and +2.4). On dev, GRPO after distillation adds well under 1 pt to D1 in every seed: almost all of C1's gain comes from the D1 start. H4 is decided on the frozen test set.

### G-11 F3 seeds 42 and 43 (`v2-g11-f3` version 1, `zhufeng2016`, T4 x2, 4.05 h)

All six steps returned 0, nothing skipped. Both runs 150 of 150 updates, 96 of 96 LoRA B non-zero, nothing non-finite, guard not triggered (projected 4.10 and 3.91 h against the 4.5 h limit); 89.0 and 84.3 s/step (3.71 and 3.51 h), peak 8.4 and 8.2 GB (torch), 12.8 GB per GPU (`nvidia-smi`), system RAM 8.3 GB. The restored vLLM cache held across accounts (install 109 s). Scored on CPU (`v2-g11-score`).

FinQA dev, 452 items, accuracy = mean over samples (n=4) and greedy; differences paired over items:

| Run | Accuracy n=4 | Pass@4 | Greedy | minus F0 n=4 [95% CI] | minus F0 greedy | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| F0 (base 2B) | 63.2% | 77.4% | 63.3% | | | 5.1% | 216 |
| 4B teacher | 70.2% | 79.0% | 71.2% | | | 11.7% | 293 |
| `v2_f3_seed42` | 64.8% | 77.4% | 65.3% | +1.5 pt [-0.4, +3.5] | +2.0 [-1.5, +5.3] | 2.8% | 199 |
| `v2_f3_seed43` | 67.0% | 79.2% | 68.8% | +3.8 pt [+1.6, +5.9] | +5.5 [+1.8, +9.1] | 0.8% | 140 |

GRPO with the binary within-1% reward raises FinQA dev accuracy by 1.5 and 3.8 pt and shortens answers (216 to 199 and 140 tokens; truncation 5.1% to 2.8% and 0.8%). The two seeds differ by 2.3 pt, so seed 44 matters for H5. Pass@4 barely moves, as in code.

G-12 (`v2-g12-fin-sft`: F2 on GPU 0, F1 on GPU 1, seed 42) was pushed 2026-12-03 07:07 UTC on `zhufeng2016` (settings in PLAN section 12).


### G-12 F1 and F2 SFT on FinQA, seed 42 (`v2-g12-fin-sft` version 1, `zhufeng2016`, T4 x2, 2.99 h)

The session queued about 2 h before it started; the first watcher timed out on that and pulled nothing, and a second one pulled the output. All six steps returned 0, nothing skipped. Both runs 392 of 392 updates (1,565 rows, 2 epochs, micro-batch 1 x 8), 96 of 96 LoRA B non-zero, nothing non-finite, guard not triggered.

| Run | Rows | Completion tokens | Loss first / last | s/step | Train h | Peak VRAM (torch) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| `v2_f1_seed42` (gold-program rationales) | 1,564 (1 over 2,048 tokens dropped) | 247,500 | 0.851 / 0.023 | 21.9 | 2.38 | 9.5 GB |
| `v2_f2_seed42` (verified 4B rationales) | 1,565 | 415,946 | 0.218 / 0.110 | 23.8 | 2.59 | 9.6 GB |

12.8 GB per GPU (`nvidia-smi`), system RAM 8.3 GB. Peak VRAM is above the 8 GB of the local target GPU, as for F3 (8.4 GB): FinQA prompts at max_len 2048 do not fit 8 GB with this setup. F1's loss falls to 0.02 because its answers follow one fixed template. Scored on CPU (`v2-g12-score`).

FinQA dev, 452 items, same scoring as G-11:

| Run | Accuracy n=4 | Pass@4 | Greedy | minus F0 n=4 [95% CI] | minus F0 greedy | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| F0 (base 2B) | 63.2% | 77.4% | 63.3% | | | 5.1% | 216 |
| 4B teacher | 70.2% | 79.0% | 71.2% | | | 11.7% | 293 |
| `v2_f2_seed42` | 70.0% | 80.3% | 68.8% | +6.8 pt [+4.4, +9.2] | +5.5 [+2.0, +9.3] | 8.3% | 280 |
| `v2_f1_seed42` | 71.5% | 77.9% | 72.1% | +8.3 pt [+5.1, +11.4] | +8.8 [+5.1, +12.8] | 0.5% | 154 |

Paired comparisons (n=4): F1 minus F2 +1.5 pt [-1.4, +4.4] (greedy +3.3 [-0.4, +7.1]); F1 minus the 4B +1.3 pt [-2.0, +4.6]; F2 minus the 4B -0.2 pt [-2.6, +2.2]; F1 minus F3 seed 43 (the better F3 seed) +4.5 pt [+1.4, +7.6].

Both SFT arms lift the 2B to the level of the 4B teacher on FinQA dev, one seed each and an untuned learning rate. F1 (rationales built from the dataset's gold programs) and F2 (verified 4B rationales) are not separable at this sample size; F1 answers are about half as long and almost never truncated. This is the opposite of code, where training on the dataset's reference solutions (S1) did not help. A likely reason, not tested here: each F1 answer writes out every arithmetic step, while S1 trained on bare reference code. On dev, both SFT arms beat GRPO (F3) by about 4 to 7 pt. F3 seed 44 runs in G-13.

G-13 (`v2-g13-f3-k`: F3 seed 44 on GPU 0, K track on GPU 1) was pushed 2026-12-03 12:57 UTC on `zhufeng2016` (settings in PLAN section 12).

### G-13 F3 seed 44 and the K track (`v2-g13-f3-k` version 1, `zhufeng2016`, T4 x2, 4.07 h)

The session queued about 4.3 h before it started (pushed 12:57, started 17:14 UTC); the first watcher timed out and pulled nothing, a second one pulled the output. All eight steps returned 0, nothing skipped. 12.8 and 12.9 GB per GPU (`nvidia-smi`), system RAM 7.4 GB.

**F3 seed 44.** 150 of 150 updates, 96 of 96 LoRA B non-zero, nothing non-finite, guard not triggered (projected 3.87 h); 89.4 s/step, 3.73 h, peak 8.05 GB (torch). Scored on CPU (`v2-g13-score`).

| Run | Accuracy n=4 | Pass@4 | Greedy | minus F0 n=4 [95% CI] | minus F0 greedy | Truncated | Mean tokens |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| `v2_f3_seed44` | 67.5% | 78.3% | 67.5% | +4.3 pt [+2.4, +6.2] | +4.2 [+0.7, +7.5] | 3.0% | 207 |
| F3, three seeds | 66.4% | 78.3% | 67.2% | +3.2 pt [+1.6, +4.8] | +3.9 [+1.0, +6.7] | | |

Three seeds pooled over items (12 samples per item for n=4, 3 for greedy). GRPO on FinQA gains 1.5 to 4.3 pt over the base in each seed (H5 on dev); both SFT arms (F1 71.5%, F2 70.0%, one seed each) are higher. H5 is decided on the frozen test set.

**K track: cut.** Question writing (47 min on one T4): 723 passages, 1,145 candidate questions (261 passages gave no parsable JSON), 33 dropped because the 4B answered wrongly with the passage, 437 dropped as answerable from the options alone, 414 kept. BM25 top-3 retrieval found the source passage for 80% of the kept questions. K1 trained cleanly (273 of 273 updates, loss 1.88 to 1.03, 0.96 h, peak 5.6 GB) and all four arms were generated.

The 50-item check (random sample, seed 1234; done by Claude against the source passages, not by a human, before any K score was computed) found 7 of 50 wrong (14%): 3 clear errors (options that do not answer the question, two correct options, a keyed condition not in the passage) and 4 judged wrong under the written criterion (an example stated as a rule, a question about something the passage does not say, "deferred" for "non-deferred", other options also defensible). This is above the 10% limit in PLAN section 7, so the K track is cut and K0-K3 are not reported; `tools/score_k.py` refuses to score. Two further problems with the set: the correct letters are skewed (A 157, B 117, C 86, D 54 of 414; always answering A scores 37.9%), because the options-only filter removed more items whose answer sat where the 4B tends to guess; and the question writer failed to give parsable JSON for 23% of passages. The questions, generations and verdicts are kept (`kq_check.md`, `kq_check.json` in the G-13 output folder). If a human re-check finds 5 or fewer wrong, the scores can be computed from the saved generations without GPU time.

**Phase 5 summary (dev).** C1 (GRPO from D1, three seeds) 56.1% Pass@1 on code, +6.2 pt over B0 and +0.6 pt over D1. On FinQA: F3 (GRPO, three seeds) 66.4%, F2 (verified 4B rationales) 70.0%, F1 (gold-program rationales) 71.5%, against the 2B base 63.2% and the 4B 70.2%. The K track is cut. Second-account GPU use so far about 14.1 h of 30 (G-09 2.7, mount check and G-11 4.1, G-12 3.0, G-13 4.1, plus CPU scoring).

## Phase 6: frozen test evaluation (G-14, G-15)

**Step 6.1 freeze.** `tools/freeze.py` wrote `reports/frozen_runs.json` on 2026-12-03, before any test set was opened. It holds 22 runs: S1, D1, R1, C1 and M1 (3 seeds each), S2, P1, F3 (3 seeds), F1 and F2. For each run it records the adapter and config SHA-256, the parent checkpoint (C1: D1 of the same seed), the train-file hash and the HP. It also holds the test-file hashes, checked against MANIFEST, and the library and builder hashes. The adapters were uploaded as the private Kaggle dataset `llm-lab-v2-adapters`, and every notebook checked each hash before merging. Layout and changes: PLAN section 12 (2026-12-03).

**Sessions.** Both ran on `zhufeng2016`, T4 x2, internet off, pushed 2026-12-04 03:43 UTC.
- `v2-g14-test-code` version 1, 2.68 h: all code arms.
- `v2-g14b-fin-g15` version 1, 3.56 h: all fintech arms, plus G-15.

Every step returned 0; nothing was skipped or left unfinished. Peak GPU memory was 12.96 GB per GPU (`nvidia-smi`, vLLM reserves 85%); system RAM peaked at 9.5 and 9.8 GB. Both were scored on CPU (`v2-g14-score`, `v2-g14b-score`). Second-account GPU use is now about 20.3 h of 30. Analysis: `tools/analyze_test.py`, written to `reports/test_results.json`.

### Headline comparisons (test, fixed in PLAN section 6)

Three-seed arms are pooled per task. Paired bootstrap over tasks; Holm across the five.

| | Comparison | Metric | Difference [95% CI] | Holm p | Per seed | Claim |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| H1 | S1 vs B0 | MBPP+ Pass@1 | -2.7 pt [-5.5, +0.1] | 0.062 | -2.1, -2.1, -3.9 | no (not significant) |
| H2 | D1 vs S1 | MBPP+ Pass@1 | +11.9 pt [+8.9, +14.9] | <0.001 | +10.7, +11.1, +13.8 | **yes** |
| H3 | R1 vs B0 | MBPP+ Pass@1 | +7.7 pt [+5.8, +9.6] | <0.001 | +7.9, +7.8, +7.4 | **yes** |
| H4 | C1 vs R1 | MBPP+ Pass@1 | +2.8 pt [+0.4, +5.3] | 0.040 | +2.4, +3.0, +3.1 | **yes** |
| H5 | F3 vs F0 | FinQA accuracy, n=4 | +3.0 pt [+1.1, +4.8] | 0.005 | +2.1, +2.1, +4.7 | **yes** |

### Code (MBPP+ 378 tasks, n=8; HumanEval+ 164 tasks, n=4)

| Arm | MBPP+ Pass@1 | Pass@4 | Pass@8 | vs B0 | HumanEval+ Pass@1 (OOD) | vs B0 | Truncated |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- | ---: |
| B0 2B base | 43.0% | 61.3% | 67.7% | | 45.7% | | 3.7% |
| B1 4B base | 63.4% | 74.6% | 78.0% | +20.5 [+17.1, +24.0] | 75.3% | +29.6 | 7.7% |
| S1 (3 seeds) | 40.3% | 58.0% | 63.6% | -2.7 [-5.5, +0.1] | 40.0% | -5.7 [-9.2, -2.2] | 0.5% |
| S2 (1 seed) | 48.9% | 62.7% | 68.3% | +6.0 [+3.6, +8.4] | 51.2% | +5.5 | 3.1% |
| D1 (3 seeds) | 52.1% | 65.4% | 69.8% | +9.2 [+6.7, +11.7] | 51.2% | +5.5 [+2.1, +8.9] | 4.6% |
| P1 (1 seed) | 30.1% | 47.4% | 54.5% | -12.9 [-15.7, -10.1] | 26.4% | -19.4 | 72.5% |
| R1 (3 seeds) | 50.7% | 65.1% | 69.3% | +7.7 [+5.8, +9.6] | 50.7% | +5.0 [+2.3, +7.8] | 3.5% |
| M1 (3 seeds) | 49.8% | 64.4% | 68.9% | +6.8 [+5.2, +8.4] | 50.3% | +4.5 [+1.6, +7.5] | 2.6% |
| C1 (3 seeds) | 53.5% | 66.4% | 70.7% | +10.5 [+8.1, +13.0] | 50.5% | +4.7 [+1.4, +7.9] | 4.3% |

M1 minus R1: -0.9 pt [-2.0, +0.3]. Hard-example mining did not help. Thinking (120 MBPP+ test tasks, n=4, 2,048 tokens):
- 2B: 45.0% to 45.0%, +0.0 [-4.6, +4.9].
- 4B: 63.7% to 66.7%, +2.9 [-0.7, +6.7].
- D1 (non-thinking, three seeds) beats the thinking 2B by +6.8 pt [+2.2, +11.4].

### Fintech (FinQA test 400, TAT-QA 200; n=4 and greedy)

| Arm | FinQA n=4 | greedy | vs F0 (n=4) | TAT-QA n=4 (OOD) | greedy | vs F0 (n=4) |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| F0 2B base | 64.8% | 67.2% | | 82.2% | 84.5% | |
| F0 4B base | 75.1% | 74.8% | +10.3 [+7.4, +13.3] | 90.0% | 89.0% | +7.8 [+4.2, +11.2] |
| F1 (1 seed) | 75.2% | 78.0% | +10.4 [+7.0, +13.9] | 77.1% | 77.0% | -5.1 [-9.9, -0.5] |
| F2 (1 seed) | 73.4% | 72.0% | +8.6 [+6.1, +11.0] | 85.6% | 86.5% | +3.4 [+0.6, +6.1] |
| F3 (3 seeds) | 67.8% | 70.2% | +3.0 [+1.1, +4.8] | 83.7% | 84.7% | +1.4 [-0.9, +3.8] |

F1 minus F3 on FinQA: +7.4 pt [+4.3, +10.7].

### G-15 transfer and forgetting

**Code arms on FinQA (n=4), against F0 64.8%.** No arm moved: S1 -0.3 [-2.2, +1.6], D1 +0.2 [-1.5, +1.8], R1 +0.6 [-0.7, +2.0], C1 +0.1 [-1.7, +1.8].

**Fintech arms on MBPP+ (n=8), against B0 43.0%:**
- F1: 29.3%, -13.7 [-16.4, -10.9]; 19.8% of its MBPP+ answers truncated.
- F2: 43.2%, +0.2 [-1.6, +2.0].
- F3: 44.2%, +1.3 [+0.5, +2.1] in every seed.

### Findings (test)

1. **Imitating verified model answers beats imitating reference solutions** (H2, +11.9 pt). Fine-tuning on MBPP's reference solutions (S1) is slightly below the base, -2.7 pt, which is not significant after Holm. On HumanEval+ it is clearly worse, -5.7 pt.
2. **GRPO with a unit-test reward helps** (H3, +7.7 pt, the same in all seeds), and so does distillation from the 4B (D1, +9.2 pt).
3. **The two combine.** GRPO started from D1 (C1) adds +2.8 pt over GRPO from the base (H4) and reaches 53.5%, the best 2B result. On HumanEval+, every trained arm except S1 and P1 lands at about +5 pt, so the gain transfers but does not separate the arms.
4. **On FinQA, GRPO helps (H5, +3.0 pt), but SFT helps much more.** F1 (+10.4) and F2 (+8.6) match the 4B base (75.1%), with one seed each.
   - F1 pays for that gain in transfer: -5.1 pt on TAT-QA and -13.7 pt on MBPP+.
   - F2 and F3 transfer without loss: TAT-QA +3.4 and +1.4, MBPP+ +0.2 and +1.3.
5. **Code training does not hurt FinQA:** every code arm is within 1 pt of the base.
6. **P1 (DPO, one untuned run) collapsed on test as on dev:** 72.5% of its answers were truncated.
7. **Thinking mode does not help the 2B at a 2,048-token cap,** and helps the 4B only by an amount within noise.

## Phase 7: analysis and writing (CPU only, 2026-12-06)

**7.1 Cross-checks.** `tools/phase7.py` reads the saved generations and scores. It writes `reports/phase7.json` and `reports/figures/p7_*.png`, and its printed tables go to `reports/phase7_stdout.txt`.

- **Failure mix (MBPP+ test, all seeds).** Each training method changes which way the model fails:
  - **S1:** wrong output rises from 22.7% (base) to 37.7%, and it writes almost no self-tests.
  - **D1 and C1:** they copy the 4B's top-level `assert` self-tests. 24.4% and 21.0% of samples fail one at load. Re-grading those failures without top-level code recovers under 0.3%, so the asserts catch wrong functions.
  - **P1:** 42.3% syntax errors, 94% of its failures truncated.
  - **F1 on MBPP+:** 35.6% syntax errors, 19.8% truncated.
- **Reward hacking.** Two signals, and no arm stands out on either:
  - Passing the visible example but failing the hidden tests: 13–15% in every code arm (base 13.3%, R1 14.5%, C1 13.2%).
  - Returning the visible expected output as a literal: 0–0.3% in every code arm (F1 0.5%), mostly on one task (`mbppplus_568`) in every arm.
- **Test-time scaling.** Selecting by the visible example at k=8:

  | | Selection at k=8 | Pass@8 |
  | :--- | ---: | ---: |
  | Base | 57.3% | 67.7% |
  | R1 | 62.9% | 69.3% |
  | D1 | 63.0% | 69.8% |
  | C1 | 64.4% | 70.7% |
  | 4B | 71.4% | 78.0% |

  The C1 gain over the base shrinks from 10.5 pt at k=1 to 7.1 pt at k=8.
- **Diversity.** Distinct programs (AST, docstrings removed) among 8 samples: base 7.1, GRPO and distilled arms 5.7–6.2, 4B 6.6.
- **Compute.** 47.5 GPU quota hours in the session summaries:
  - 31.9 h training and dev evaluation, including tuning grids, failed and timing runs;
  - 3.2 h teacher and self samples;
  - 6.2 h test evaluation;
  - 2.6 h baselines and engine checks;
  - 2.0 h K track;
  - 1.5 h smoke tests.

  One model costs R1 1.30 h (+7.7 pt, 5.9 pt/h), D1 3.42 h (2.7 pt/h), C1 4.77 h (2.2 pt/h), F1 1.49 h (7.0 pt/h), F2 2.78 h (3.1 pt/h) and F3 2.64 h (1.1 pt/h). The method is in `phase7.json`.

**7.2 Report.** [REPORT.md](../REPORT.md) covers the headline table, both tracks, the cross-checks, compute, deviations and limitations. The figures are in `reports/figures/`.

**Label note.** The G-01 dev section above calls the 2B with thinking B1 and the 4B without thinking B2. The Phase 6 test files and figures use B1 for the 4B base, and B2/B3 for the 2B/4B with thinking. The report names baselines in words.

**7.3 Blog.** Eight posts are in [blog/](../blog/README.md):
- extra charts from `tools/blog_figs.py`;
- the verifier data-flow diagram drawn with Archify (`blog/diagrams/verifier.html`/`.svg`; its source is `verifier.json`);
- the existing `docs/diagrams/v2-flow.svg`.

**7.4 Release.** `release/qwen3.5-2b-code-c1/` holds C1 seed 42, chosen by dev Pass@1 (57.1%) before the test set was opened.
- **Packaging.** `tools/build_release.py` concatenates the frozen D1 and C1 adapters into one rank-32 adapter (alpha 64) that loads directly on Qwen3.5-2B. It is exact up to fp16 storage; `B@A` matched the sum within 1e-4 for all 96 modules. The source hashes, checked against `frozen_runs.json`, are in `provenance.json`.
- **Model card.** `README.md`, with the test results of the seed and of the arm.
- **Caveat.** The combined file itself was not re-evaluated.
- **Upload (2026-12-07).** Published, after approval, as the private Hugging Face model repo `ycheng22/qwen3.5-2b-code-c1-lora`. The four files are `README.md`, `adapter_config.json`, `provenance.json` and `adapter_model.safetensors`. The Hub LFS SHA-256 of the weights is `a8732398…`, which matches `provenance.json`.

**7.5 Output check.** All 40 v2 kernels on both accounts (27 on `ycheng22`, 13 on `zhufeng2016`) have a non-empty local pull. Every non-zero exit code in the session summaries is a known, logged event:
- G-03 deadline skips, finished by G-03b;
- the failed G-10 F3 seed-42 attempt;
- the F2 timing probe.

Every scoring session has its `score_summary.json`. After approval, the study was committed on branch `kaggle-v2` (f9683e1, f312c5d); it has not been pushed.
