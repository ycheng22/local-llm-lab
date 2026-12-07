# 7. Teaching a small model fintech: skill vs knowledge vs retrieval

*Kaggle v2 series, part 7 of 8.*

Code was the main track. Fintech tests whether the same methods work in a domain with a different kind of answer. It had two parts:

- **Skill:** numerical reasoning over financial report excerpts (FinQA).
- **Knowledge:** facts from US consumer-lending regulations, with retrieval as the alternative to fine-tuning.

The skill part produced clear results. The knowledge part was cut by its own quality rule, and that turned out to be a finding too.

## The skill track: FinQA

The model reads a report excerpt with a table, reasons briefly, and gives a final number. The answer counts as correct if it is within 1% of the gold value, or exactly right for yes/no questions. The data was cleaned before any model ran:
- every report that appears in the test split was removed from train and dev;
- items whose printed answer disagreed with their gold program were dropped (8.7%).

Four arms on the 2B:

| Arm | What it is | Seeds |
| :--- | :--- | :---: |
| F0 | base model | |
| F1 | SFT on rationales built from FinQA's gold programs (a template turns each program into step-by-step text) | 1 |
| F2 | SFT on the 4B's rationales that reached the right answer | 1 |
| F3 | GRPO with the within-1% reward | 3 |

![FinQA, TAT-QA and MBPP+](../reports/figures/p7_fintech_test.png)

| Arm | FinQA test (400) | TAT-QA, OOD (200) | MBPP+ code (forgetting) |
| :--- | ---: | ---: | ---: |
| Base 2B | 64.8% | 82.2% | 43.0% |
| F1 template rationales | **75.2%** (+10.4) | 77.1% (-5.1) | 29.3% (-13.7) |
| F2 4B rationales | 73.4% (+8.6) | 85.6% (+3.4) | 43.2% (+0.2) |
| F3 GRPO | 67.8% (+3.0) | 83.7% (+1.4) | 44.2% (+1.3) |
| 4B base | 75.1% | 90.0% | 63.4% |

### SFT beats GRPO in this domain

Both SFT arms reach the 4B's level on FinQA; GRPO gains 3 points. Pre-registered H5 (F3 vs base) holds at +3.0 [+1.1, +4.8], Holm p = 0.005, positive in every seed. Still, F1 minus F3 is +7.4 [+4.3, +10.7].

On code, GRPO was the efficient choice (post 5). On FinQA, worked rationales teach more than a pass/fail reward. A plausible reason: a FinQA answer depends on picking the right table cells and operations, and a binary reward on the final number gives very sparse feedback about which step went wrong.

### The biggest gain came with the biggest forgetting

F1's templated rationales are rigid. The model learned the format so thoroughly that it bled into code: on MBPP+:
- 19.8% of F1's answers run to the token cap;
- 35.6% are syntax errors;
- it also loses 5.1 points on TAT-QA, a different financial-table dataset.

F2 imitates the 4B's natural rationales. It gains almost as much on FinQA, gains on TAT-QA, and leaves code untouched. F3 also forgets nothing, and its MBPP+ score even rose by +1.3 points in every seed.

The code arms leave FinQA unchanged (all within 0.6 points of the base), so in both directions forgetting came only from rigid templates.

## The knowledge track: cut by its own rule

The question was: can fine-tuning put regulation facts into a 2B, and does it beat retrieval? Four arms were planned:

| Arm | Setup |
| :--- | :--- |
| K0 | closed book |
| K1 | continued pre-training on the regulation text |
| K2 | BM25 retrieval |
| K3 | K1 plus retrieval |

The 723 passages come from Regulation B (12 CFR 1002), Regulation V (1022) and Regulation Z (1026).

No benchmark exists, so the 4B wrote multiple-choice questions:
1. It paraphrased each passage, so the questions do not quote the text K1 trains on.
2. It wrote two questions per paraphrase.
3. The options were shuffled with a seeded RNG.
4. An item was kept only if the 4B answered it correctly *with* the passage, and could **not** pick the answer from the options alone.

| Step | Count |
| :--- | ---: |
| Questions written | 884 (another 261 passages gave unparsable output) |
| Dropped: 4B wrong even with the passage | 33 |
| Dropped: answerable from the options alone | 437 |
| Kept | 414 |

The options-only filter removed **half** of the questions still in play (437 of 851). Model-written distractors often give the answer away: the correct option is longer, more specific, or the only one that sounds like regulation text.

The plan required a 50-item check before any score was read, with the track cut above 10% wrong. Seven of 50 were wrong (14%):
- three were clear errors: options that do not answer the question, two correct options, and a keyed condition not in the passage;
- four were borderline.

The keyed letters were also skewed (A 157, B 117, C 86, D 54) despite the shuffle, because the filters removed items unevenly.

So the K track was cut. The generations exist, but no K score was computed. One caveat: the 50-item check was done by Claude, not by a human domain expert.

K1 itself trained cleanly: loss 1.88 to 1.03 in 0.96 GPU hours. BM25 found the source passage for 80% of the kept questions. Whether fine-tuning beats retrieval for regulation facts remains open. Answering it needs human-written or human-checked questions; a 4B writing questions for a 2B is not enough.

## Takeaways

- **To teach a skill:** distil from a stronger model's natural rationales (F2). That bought most of the gain and none of the forgetting.
- **Templated rationales** give the top score on the target and a large hidden cost elsewhere. Always measure forgetting.
- **GRPO** is safe in a new domain but slow to pay off with a final-answer-only reward.
- **Model-written evaluation sets** need an options-only filter and a human check. Ours failed both often enough to cut the track.

*This is a small exploratory study, not legal or financial guidance.*

**Next:** [8. What was worth the GPU hours](08_what_was_worth_the_gpu_hours.md)
