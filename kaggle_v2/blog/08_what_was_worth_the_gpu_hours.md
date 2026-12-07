# 8. What was worth the GPU hours

*Kaggle v2 series, part 8 of 8.*

The whole study ran on free Kaggle T4 x2 sessions: **47.5 GPU quota hours** over five days, on two accounts. This post totals the bill and asks which methods paid for themselves.

## Where the hours went

| Bucket | GPU hours |
| :--- | ---: |
| Training and dev evaluation of all arms, including tuning grids, failed and timing runs | 31.9 |
| Teacher and self samples (data for D1, F2, S2, M1, P1) | 3.2 |
| Frozen test evaluation (22 runs + baselines) | 6.2 |
| Baselines, the vLLM engine check and merge checks | 2.6 |
| Regulation-knowledge track (cut) | 2.0 |
| Smoke tests and gates (G-00, G-00b) | 1.5 |

A T4 x2 session is billed once, so we always ran two jobs per session, one per GPU. We split each session's hours half per GPU, then by process minutes.

## Gain against cost

"One model" counts everything needed to produce a single model:
- its data generation (teacher samples, for example);
- its learning-rate grid;
- one seed's training and dev evaluation.

C1 includes the D1 model it starts from. F3 is charged for a failed run and a timing run.

![Gain against cost](../reports/figures/p7_cost.png)

| Arm | GPU h for one model | Test gain over base | Points per GPU hour |
| :--- | ---: | ---: | ---: |
| F1 FinQA SFT, template rationales | 1.49 | +10.4 (FinQA) | 7.0 |
| R1 GRPO | 1.30 | +7.7 (MBPP+) | 5.9 |
| M1 GRPO, mined prompts | 1.63 | +6.8 | 4.2 |
| F2 FinQA SFT, 4B rationales | 2.78 | +8.6 (FinQA) | 3.1 |
| S2 SFT, own verified answers | 2.18 | +6.0 | 2.8 |
| D1 SFT, 4B answers | 3.42 | +9.2 | 2.7 |
| C1 GRPO from D1 | 4.77 | +10.5 | 2.2 |
| F3 FinQA GRPO | 2.64 | +3.0 (FinQA) | 1.1 |
| S1 SFT, reference solutions | 1.97 | -2.7 | negative |
| P1 DPO | 0.82 | -12.9 | negative |

Readings:

- **On code, GRPO from the base is the best buy.** You need a verifier and nothing else: no teacher and no tuning grid. The recipe worked the first time, with the same gain in every seed.
- **The best code score costs 3.7 times as much.** C1 reaches 53.5% against R1's 50.7%. That is worth it if the last 3 points matter and a teacher is available.
- **F1's efficiency is misleading.** It is cheap because its rationales were built on CPU from the dataset's own programs, but it costs 13.7 points of code ability (post 7). Per GPU hour *without forgetting*, F2 is the fintech choice.
- **A learning-rate grid costs as much as the run it tunes.** For S1, S2 and D1, the three-point grid cost about 1.3–1.4 h, roughly two training runs. On dev, the rates differed by at most 2.2 points for S2 and D1, and 0.9 points for S1. With hindsight, one sensible rate would have done.

## Sampling instead of training

![Test-time scaling](../reports/figures/p7_test_time.png)

There is a free alternative to training: sample k answers and submit one that passes the example given in the prompt.

| Model | 1 sample | 8 samples |
| :--- | ---: | ---: |
| Base | 43.0% | 57.3% (+14.3) |
| C1 | 53.5% | 64.4% |

So 8 samples with selection beat any single-sample trained 2B, at 8x inference cost and no training. The two combine, and training's gain shrinks as k grows: the gap between C1 and the base falls from 10.5 points at k=1 to 7.1 at k=8. Trained models are more consistent (fewer distinct programs per task), so their extra samples add less.

## What I would do with 60 free hours next time

1. **Build the verifier first and test it against attacks** (post 2). Every other number depends on it.
2. **Run plain GRPO with a binary verifier reward from the base model.** Use three seeds, not one.
3. **If a stronger same-family model exists,** distil its *verified* answers, then run GRPO on top.
4. **Never imitate human reference solutions or templated rationales without measuring forgetting.**
5. **Use enough test tasks** to see a 3-point effect (300+). Freeze everything before opening the test set: dev picked the wrong winner once in this study (post 6).
6. **Skip DPO and on-policy distillation on a T4** unless there is budget to tune them. Both failed here for reasons a bigger GPU would fix.

## The scorecard

| Question | Answer on this budget |
| :--- | :--- |
| Does SFT help? | Only on verified model answers. Human reference solutions hurt. |
| Does distillation help? | Yes, the most reliable method in both domains. |
| Does GRPO help? | Yes, the cheapest gain on code; small but safe on FinQA. |
| Does DPO help? | One untuned run collapsed. |
| Do the gains combine? | Yes, partly: GRPO after distillation adds +2.8 points. |
| Do they transfer? | Code gains transfer to HumanEval+ (about +5 points). FinQA gains transfer only without templates. |

All numbers, configs and adapter hashes are in the [report](../REPORT.md) and the [experiment log](../docs/LOG.md).
