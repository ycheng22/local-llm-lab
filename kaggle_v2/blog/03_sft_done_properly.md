# 3. SFT done properly: whose answers you imitate matters

*Kaggle v2 series, part 3 of 8.*

In v1, supervised fine-tuning (SFT) did nothing. It was also done badly: one untuned config, 256 human answers, and the loss on the prompt as well as the answer. v2 asks a sharper question. **If the prompts are identical, does it matter whose answers the 2B imitates?**

## Three answer sources, one prompt set

| Arm | Answers to imitate |
| :--- | :--- |
| S1 | the dataset's human reference solutions |
| S2 | the 2B's own samples that passed the unit tests (rejection-sampling fine-tuning) |
| D1 | the 4B's samples that passed the unit tests (sequence distillation) |

All three train on the **same 1,754 prompts**: those for which every source has a verified answer. That favours easier prompts, but it means the arms differ only in the answers.

The rest of the recipe:
- **Loss and model:** completion-only loss, so only answer tokens count. LoRA r=16 on all linear layers.
- **Training:** 2 epochs, micro-batch 1 x 8.
- **fp16 loss scaler:** starts at 128. The default 65,536 overflows the cross-entropy, and the first 4–10 updates of a short run would be skipped silently.
- **Tuning:** at most three learning rates per arm, chosen on dev (200 tasks).

## The dev grid

![SFT learning-rate grid on dev](figures/b3_sft_grid.png)

The pattern is clear without picking a winner:
- every S1 rate is below the base;
- every S2 and D1 rate is above it.

Winners by the pre-set rule: S1 5e-5, S2 2e-4, D1 2e-4. S1 and D1 then got two more seeds.

## The frozen test

![MBPP+ test Pass@1](../reports/figures/p7_code_test.png)

| Arm | Seeds | MBPP+ Pass@1 | vs base [95% CI] | HumanEval+ | vs base |
| :--- | :---: | ---: | :--- | ---: | :--- |
| Base 2B | | 43.0% | | 45.7% | |
| S1 reference solutions | 3 | 40.3% | -2.7 [-5.5, +0.1] | 40.0% | -5.7 [-9.2, -2.2] |
| S2 own verified answers | 1 | 48.9% | +6.0 [+3.6, +8.4] | 51.2% | +5.5 |
| D1 verified 4B answers | 3 | 52.1% | +9.2 [+6.7, +11.7] | 51.2% | +5.5 |

The pre-registered comparison H2 (D1 vs S1) is **+11.9 points [+8.9, +14.9]**, with the same sign in every seed and Holm-adjusted p < 0.001. H1 (S1 vs base) is -2.7, not significant after correction, but negative in all three seeds. On HumanEval+, S1 is clearly worse than the base.

## Why would human reference answers hurt?

The failure mix gives one clue. S1's answers are short and plain. It almost never writes a self-test and rarely truncates (0.5%), but 37.7% of its samples return wrong values, against 22.7% for the base.

Our reading: MBPP reference solutions are terse, often idiosyncratic, and written for a slightly different prompt format. Imitating them pulls the model away from its own way of solving problems without adding knowledge. Imitating *verified* answers, from itself or a stronger model, reinforces solutions that are both correct and in a style the model can produce.

Even the model's own verified answers (S2) give two thirds of the 4B's gain. That is rejection-sampling fine-tuning: sample, keep what passes, train. It needs no teacher.

## Caveats

- S2 has one seed.
- The shared prompt set is the easy part of the training data. With full coverage S2 and D1 would have more data than S1, which is why we restricted them.
- MBPP+ is drawn from the same distribution as the S1 training data (MBPP), so S1's poor showing is not a domain-shift excuse.

**Next:** [4. Distillation: self, sequence and on-policy](04_distillation.md)
