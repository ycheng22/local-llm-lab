# 6. Hard-example mining, with enough seeds this time

*Kaggle v2 series, part 6 of 8.*

GRPO only learns from groups where some samples pass and some fail. If all 8 samples of a prompt pass, or all fail, the group has no reward variance and contributes nothing. So why not train only on prompts where the base model sometimes succeeds? That is hard-example mining.

v1 tried it and found that mining tied random selection, with one seed per arm. One seed per arm cannot tell a tie from a 3-point difference (post 1). v2 reran the question with three seeds each.

## The setup

We sampled the base 2B 8 times on each of the 2,434 code training prompts:

| Base passes out of 8 | Prompts |
| :--- | ---: |
| 0 (never solved) | 554 |
| 1–7 (sometimes) | 1,290 |
| 8 (always) | 590 |

- **R1** trains on all 2,434 prompts.
- **M1** trains only on the 1,290 "sometimes" prompts.

Everything else is identical: same recipe, 150 steps, and seeds 42, 43, 44. With the same number of steps, M1 sees fewer distinct prompts, but each one is more likely to carry signal.

## Result: no gain, and a lesson about dev sets

![R1 vs M1, per seed](figures/b6_r1_m1_seeds.png)

| | Dev Pass@1 (200 tasks) | MBPP+ test Pass@1 (378) | HumanEval+ |
| :--- | ---: | ---: | ---: |
| R1 all prompts | 53.8% | 50.7% | 50.7% |
| M1 mined prompts | 54.4% | 49.8% | 50.3% |
| M1 minus R1 | +0.6 | **-0.9 [-2.0, +0.3]** | -0.4 |

On dev, M1 looked slightly better. On the frozen test set it is slightly worse, and the interval includes zero. Per seed on test: -1.6, 0.0, -1.1. Mining does not help here.

The flip is the real lesson. A 0.6-point dev advantage on 200 tasks is noise. Had we picked M1 from dev and stopped, we would have claimed a win that the test set does not support. Across all arms, dev and test agree on the ranking except for this pair:

![Dev vs test Pass@1](figures/b8_dev_vs_test.png)

## Why mining did not help

The reasons below are plausible readings, not tested claims:

1. **G=8 already filters for free.** With 8 samples per prompt, prompts with no reward variance contribute zero gradient anyway. They cost compute but do not mislead the model. Mining saves that compute, but the run length was fixed in steps, not GPU hours, so the saving bought nothing.
2. **The difficulty estimate is stale.** "Sometimes solved" was measured on the base model. After a few dozen GRPO steps, many of those prompts are always solved, and some never-solved prompts become learnable.
3. **Less variety.** M1 sees 1,290 distinct prompts instead of 2,434. With 300 prompts in 150 steps, neither run sees every prompt, but R1's batches are more diverse.

M1 cost about the same as R1 per run: 1.3–1.4 GPU hours, plus a share of the base-sampling pass.

## Takeaway

With a group size of 8 and a binary reward, plain GRPO on all prompts is as good as GRPO on a curated "medium difficulty" subset. That holds on dev, on test, and in every seed within noise. Spend the effort on the reward and the starting model (post 5) instead.

**Next:** [7. Teaching a small model fintech](07_fintech_skill_knowledge_retrieval.md)
