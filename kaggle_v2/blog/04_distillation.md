# 4. Distillation: self, sequence and on-policy

*Kaggle v2 series, part 4 of 8.*

Distillation means learning from a model rather than from data. We planned three versions, ran two, and learned why the third does not fit on a free T4.

## Choosing the teacher

The planned teacher was Qwen3.5-4B, which shares the 2B's vocabulary. That matters for logit distillation. Gate G1 required the teacher to beat the 2B by at least 8 points on dev, with the interval above zero, separately for each thinking mode. The non-thinking 4B led by **+17.8 points [+13.8, +21.9]**, so it became the teacher. Non-thinking also keeps answers within the 512-token cap.

The 4B generated 4 samples for each of the 2,434 code training prompts, and 70.7% passed the unit tests. The 2B's own samples (8 per prompt) passed 52.2%.

## Self-distillation and sequence distillation

- **S2** imitates the 2B's own verified samples.
- **D1** imitates the 4B's verified samples.

Both use plain SFT on the same prompts (post 3). On the frozen MBPP+ test:

| Arm | MBPP+ Pass@1 | vs base | HumanEval+ (OOD) |
| :--- | ---: | :--- | ---: |
| Base 2B | 43.0% | | 45.7% |
| S2 self (1 seed) | 48.9% | +6.0 | 51.2% |
| D1 sequence distillation (3 seeds) | 52.1% | +9.2 [+6.7, +11.7] | 51.2% |
| 4B teacher | 63.4% | +20.5 | 75.3% |

D1 closes 45% of the gap to the teacher on MBPP+ and 19% on HumanEval+. It also copies the teacher's habits. Like the 4B, D1 writes top-level `assert` self-tests, and 24% of its samples fail one of them at load (post 2). The style transfers as faithfully as the skill.

## Does distillation beat thinking?

The 2B can think at inference time instead of being trained. On the 120 MBPP+ test tasks with thinking on:
- the 2B scores 45.0%;
- the non-thinking D1 scores 51.8%, **+6.8 points [+2.2, +11.4]**.

Distillation buys more than thinking, at no extra inference cost.

## On-policy distillation (D2): dropped at gate G2

On-policy distillation lets the student generate and has the teacher score every token of the student's own output. The student is trained toward the teacher's distribution exactly where it actually goes. It is the most promising method on paper. On a T4 it failed three ways:

1. **Memory:** the fp16 4B teacher plus the student runs out of memory on a 15 GB T4.
2. **Numerics:** with a 4-bit teacher the loss was finite, but every gradient norm in the 10-step test was NaN, and the loss scaler skipped every update. We later traced this to loss-scaler start-up, which 10 steps did not outlast. Point 2 alone would not have justified dropping D2.
3. **Time:** 89.1 s per step projects to 4.95 hours for 200 steps, against a 3.5-hour limit.

The gate's rule was to drop D2 and say why. A T4 has no bf16, so everything trains in fp16 with a loss scaler. That makes two-model setups fragile, not just slow.

## Distillation in a new domain

The same recipe on FinQA (post 7): F2, SFT on the 4B's verified rationales, reaches **73.4%** on the FinQA test, against 64.8% for the base and 75.1% for the 4B. It also keeps the base's code ability: MBPP+ 43.2% against 43.0%. Distillation from a stronger model of the same family is the most reliable method in this study across both domains.

## Cost

D1 is not cheap per model:
- 1.36 GPU hours for teacher samples;
- 1.41 h for the learning-rate grid;
- 0.65 h per training run.

That is about 3.4 GPU hours for one model, against 1.3 for GRPO from the base (post 8). The teacher samples are paid once and reused by every seed and by C1 (post 5).

**Next:** [5. DPO and GRPO on the same data](05_dpo_and_grpo.md)
