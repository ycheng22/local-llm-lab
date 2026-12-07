# Kaggle v2 blog series

Posts for ML engineers and students who train small models on free GPUs. Every number comes from this folder's saved results:
- [REPORT.md](../REPORT.md);
- [reports/test_results.json](../reports/test_results.json) and [reports/phase7.json](../reports/phase7.json);
- [docs/LOG.md](../docs/LOG.md).

Charts are drawn by `tools/phase7.py` and `tools/blog_figs.py`; diagrams by Archify (`docs/diagrams/`, `blog/diagrams/`).

| # | Post | Main result |
| :-- | :--- | :--- |
| 1 | [What v1 got wrong](01_what_v1_got_wrong.md) | Five flaws in v1 (thinking mode, sandbox, sample size, seeds, transfer) and the v2 rule each one produced |
| 2 | [A verifier that is harder to fool](02_a_verifier_harder_to_fool.md) | The expected outputs never enter the candidate process; 29 of 29 attacks fail; no reward hacking found |
| 3 | [SFT done properly](03_sft_done_properly.md) | Same prompts: imitating verified 4B answers beats imitating human reference solutions by +11.9 pt |
| 4 | [Distillation: self, sequence and on-policy](04_distillation.md) | Sequence distillation +9.2 pt; on-policy distillation does not fit a T4 |
| 5 | [DPO and GRPO on the same data](05_dpo_and_grpo.md) | GRPO +7.7 pt in every seed, and +2.8 more from a distilled start; one untuned DPO run collapsed |
| 6 | [Hard-example mining, with enough seeds this time](06_mining_with_enough_seeds.md) | Mining does not beat plain GRPO; dev picked the wrong winner |
| 7 | [Teaching a small model fintech](07_fintech_skill_knowledge_retrieval.md) | SFT reaches the 4B on FinQA, but templated rationales forget code; the knowledge track was cut |
| 8 | [What was worth the GPU hours](08_what_was_worth_the_gpu_hours.md) | 47.5 GPU hours in total; GRPO from the base is the best buy per hour |
