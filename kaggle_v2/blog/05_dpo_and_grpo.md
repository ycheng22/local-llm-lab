# 5. DPO and GRPO on the same data

*Kaggle v2 series, part 5 of 8.*

Both methods learn from the model's own attempts and the verifier's verdicts. DPO learns from pairs (this answer passed, that one failed). GRPO learns from rewards on fresh samples during training. Same signal source, very different outcomes.

## DPO (P1): one untuned run that collapsed

We built 1,263 preference pairs from the 2B's own verified samples: one passing and one failing answer per prompt. We trained one DPO configuration without tuning (the plan allowed only one).

| | Dev Pass@1 | MBPP+ test Pass@1 | Truncated at 512 tokens |
| :--- | ---: | ---: | ---: |
| Base 2B | 49.9% | 43.0% | 3.7% |
| P1 DPO | 25.1% | 30.1% (-12.9 pt) | 72.5% |

The answers ran on until the token cap, filled with long loops of comments that argued with the code (repeated "Actually, ..." lines inside a loop). 42% of P1's test samples are syntax errors, almost all of them truncated.

The training log shows why. The log-probabilities of *both* the chosen and the rejected answers fell, from about -2.4 and -2.7 nats to -20.6 and -31.5. The margin between them grew as DPO intended, but it grew by pushing both answers down. Probability moved to text that neither answer contains. This is a known DPO failure mode. Our single run with no tuning (no SFT warm-up, default β, no length control) walked straight into it. This is one exploratory run, not evidence that DPO cannot work here.

## GRPO (R1): binary reward, 150 steps

The GRPO recipe:
- **Sampling and reward:** for each prompt, sample G=8 completions. Reward 1 if the code passes all unit tests, otherwise 0; there is no other reward term.
- **Update:** push up completions that beat their group's average.
- **Settings:** 150 steps (cut from 200 at gate G5, for every GRPO arm), 2 prompts per step, lr 2e-5, LoRA r=16.
- **Cost:** about 1.3 GPU hours per run.

| | Seeds | MBPP+ Pass@1 | Pass@8 | vs base [95% CI] | HumanEval+ |
| :--- | :---: | ---: | ---: | :--- | ---: |
| Base 2B | | 43.0% | 67.7% | | 45.7% |
| R1 GRPO | 3 | 50.7% | 69.3% | **+7.7 [+5.8, +9.6]** | 50.7% (+5.0) |

Per seed: +7.9, +7.8, +7.4. Pre-registered H3 holds with Holm-adjusted p < 0.001.

## What GRPO changes

![Outcome of every MBPP+ test sample](../reports/figures/p7_failure_mix.png)

Compared with the base, R1 cuts three kinds of failure:
- wrong function names: 7.8% to 4.8%;
- runtime errors: 10.8% to 7.2%;
- failed self-tests at load: 11.8% to 10.6%.

Wrong outputs stay at about 23%. GRPO mostly teaches the model to *follow the task format reliably* and not to crash; it teaches fewer new algorithms.

Pass@8 confirms it. Pass@1 rises 7.7 points but Pass@8 only 1.6. The model was already able to solve these tasks in some of its 8 tries, and GRPO makes the right answer come out first more often. Distinct programs per task (out of 8) fall from 7.1 to 5.7: the model becomes more consistent and less varied.

## Combining: GRPO from the distilled model (C1)

C1 runs R1's exact recipe, starting from D1 of the same seed instead of the base.

| | MBPP+ Pass@1 | vs R1 | vs base |
| :--- | ---: | :--- | :--- |
| D1 | 52.1% | | +9.2 |
| R1 | 50.7% | | +7.7 |
| C1 | **53.5%** | **+2.8 [+0.4, +5.3]** | +10.5 |

H4 (C1 vs R1) holds: same sign in all three seeds (+2.4, +3.0, +3.1), Holm p = 0.040. C1 is the best 2B in the study, though its edge over D1 alone (+1.4) is small. Distillation and RL stack, but the second step adds less than the first.

## Same data, different fates

DPO learns from a fixed set of pairs, and nothing stops it from moving probability mass anywhere that widens the margin. GRPO keeps sampling from the current model and checking against the verifier, so drifting into nonsense is punished on the next batch. On a small budget with no tuning, the online method was the safe one.

**Next:** [6. Hard-example mining, with enough seeds this time](06_mining_with_enough_seeds.md)
