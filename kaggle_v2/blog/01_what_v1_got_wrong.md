# 1. What v1 got wrong: thinking mode, the sandbox, and sample size

*Kaggle v2 series, part 1 of 8. For ML engineers and students who train small models on free GPUs.*

The first version of this lab (v1) asked a simple question: how much can a free GPU improve a 2B code model? It reported a +17.9 point gain from GRPO and a series of blog posts. When we audited v1 before planning v2, five problems surfaced. Each one could change a conclusion, and each became a design rule for v2.

## Problem 1: the two models were not playing the same game

Qwen3.5 models can "think" (write a long reasoning block before answering) or not. v1 left the setting to each model's default. **The 4B was thinking and the 2B was not**, so every "train the 2B or just use the 4B?" comparison mixed model size with inference mode.

**v2 rule:** `enable_thinking` has no default anywhere in the code. Every config and every result row records it, and grading uses only the text after `</think>`. We then measured the effect directly on the same 120 dev tasks:

| | non-thinking | thinking (2,048-token cap) |
| :--- | ---: | ---: |
| 2B | 48.2% | 36.5% (-11.8 pt) |
| 4B | 66.8% | 71.9% (+5.1 pt) |

Thinking *hurts* the 2B: 34% of its thinking samples never close the thinking block before the cap. On the frozen test set (MBPP+, 120 tasks) the 2B is unchanged with thinking on (45.0% vs 45.0%), and the 4B gains a non-significant +2.9 pt. In v1, the mode mismatch made the 4B look stronger than it was in the setting we actually compared.

## Problem 2: the candidate code shared a process with its tests

v1 ran the model's code and the test assertions in one Python process. A program that prints a success marker, calls `sys.exit(0)` early, or reads the expected answers from disk can look like a pass. We found no evidence that v1's models did this, but a reward signal that *can* be gamed will eventually be gamed by RL.

**v2 rule:** the expected outputs never enter the candidate's process. Post 2 shows how.

## Problem 3: 100 tasks cannot see a 5-point effect

v1 evaluated on 100 tasks. A paired comparison on 100 tasks had a 95% interval of about ±5.7 points, so most of v1's "method A beats method B" claims could not be separated from noise.

**v2 rule:** the headline test set is MBPP+ with 378 tasks and 8 samples per task. Every comparison reports a paired bootstrap interval over tasks. The five headline comparisons were fixed in advance, with Holm correction across them. In v2 the headline intervals are about ±2 to ±3 points.

## Problem 4: one seed is an anecdote

v1's +17.9 came from the first GRPO seed. Two more seeds gave 51.9% and 55.8%, a mean gain of +14.8 with a standard deviation of 3.3 points. The first run was the luckiest.

**v2 rule:** the five headline arms get three seeds each, and a claim needs the same sign in every seed. Single-seed arms are labelled exploratory. The v2 GRPO gain on test is +7.9, +7.8 and +7.4 points across the three seeds: smaller than v1 claimed, and now stable.

## Problem 5: no transfer, and a weak SFT baseline

v1's GRPO gain did not transfer to HumanEval (+2.4 pt, CI [-0.8, +5.5]). v1's SFT used one untuned configuration on 256 human answers, with the loss on the prompt as well as the answer.

**v2 rules:**
- HumanEval+ is a headline out-of-domain metric.
- The training data is wider: 2,434 audited prompts.
- SFT is completion-only and gets a small learning-rate search on dev.

In v2 the GRPO gain does transfer: HumanEval+ +5.0 pt [+2.3, +7.8].

## What else changed

- **Internet.** 22 of v1's 23 notebooks ran with internet on. Every v2 GPU notebook runs offline, with weights and wheels mounted from a cache.
- **GRPO signal.** v1 used groups of 4 samples per prompt, and 61% of groups had no reward variance, so they taught nothing. v2 uses G=8.
- **New methods.** Distillation from the 4B (posts 3 and 4) is new; agents were dropped.
- **Frozen evaluation.** All 22 configurations and their adapter hashes were frozen before any test set was opened.

![v2 experiment flow](../docs/diagrams/v2-flow.svg)

v1 and v2 numbers never appear in the same table: the data, the verifier and the prompts all differ. The rest of the series is v2 only.

**Next:** [2. A verifier that is harder to fool](02_a_verifier_harder_to_fool.md)
