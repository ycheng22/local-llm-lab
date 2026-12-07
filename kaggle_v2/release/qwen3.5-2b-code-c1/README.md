---
base_model: Qwen/Qwen3.5-2B
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
- lora
- code
- grpo
- distillation
- python
---

# Qwen3.5-2B code LoRA: distilled from Qwen3.5-4B, then GRPO with unit-test rewards

A LoRA adapter for [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (revision `15852e8c`) that writes short Python functions from a problem statement. It is the best 2B configuration (arm C1) of a small study run on free Kaggle T4 GPUs.

## Results

Frozen test sets, non-thinking mode, T=0.7, top-p 0.9, 512-token cap. Scored in our own sandboxed verifier, so numbers can differ slightly from official EvalPlus.

| | Base 2B | This adapter (seed 42) | C1 mean of 3 seeds | Qwen3.5-4B |
| :--- | ---: | ---: | ---: | ---: |
| MBPP+ Pass@1 (378 tasks, n=8) | 43.0% | 53.2% | 53.5% | 63.4% |
| MBPP+ Pass@8 | 67.7% | 69.3% | 70.7% | 78.0% |
| HumanEval+ Pass@1 (164 tasks, n=4) | 45.7% | 51.1% | 50.5% | 75.3% |
| FinQA accuracy (unrelated domain, forgetting check) | 64.8% | 63.9% | 64.9% | 75.1% |

- **Why seed 42:** it was chosen by dev-set Pass@1 (57.1%, against 55.9% and 55.3%) before the test set was opened.
- **Gains:** over the base, C1 gains +10.5 points on MBPP+ [+8.1, +13.0], and +2.8 [+0.4, +5.3] over GRPO from the base. Both are positive in all three seeds.

## How it was made

1. **D1, sequence distillation.** Supervised fine-tuning on Qwen3.5-4B (non-thinking) solutions that passed the unit tests:
   - 1,754 prompts, completion-only loss;
   - LoRA r=16, alpha 32, all linear layers;
   - lr 2e-4, 2 epochs.
2. **C1, GRPO starting from D1.** Binary reward (1 if every unit test passes), with no other reward term:
   - G=8 samples per prompt, 150 steps, 2 prompts per step;
   - lr 2e-5, LoRA r=16 on top of the merged D1 model.
3. **Packaging.** The two adapters were combined into this one rank-32 adapter (alpha 64) by concatenating their A and B matrices. This is mathematically identical to merging D1 and then applying C1; the only difference is fp16 storage rounding. The combined file was not evaluated separately; the numbers above come from the original two-step merge.

**Training data:** 2,434 Python tasks from MBPP (outside MBPP+) and an OpenCodeInstruct sample, deduplicated against MBPP+ and HumanEval+ by exact hash, normalised text, 13-gram overlap and function name.

**Compute:** about 4.8 GPU hours on Kaggle T4 for one model, including teacher sampling and tuning.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", revision="15852e8c16360a2fea060d615a32b45270f8a8fc", dtype="auto")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", revision="15852e8c16360a2fea060d615a32b45270f8a8fc")
model = PeftModel.from_pretrained(base, "<this-adapter>")

messages = [
    {"role": "system", "content": "You are a helpful programming assistant. Write Python code to solve the user's problem. "
                                  "Only return the python code inside markdown code blocks."},
    {"role": "user", "content": "Write a Python function to solve the following problem:\nReturn the n-th Fibonacci number.\n\n"
                                "Your function must satisfy this example:\nassert fib(10) == 55"},
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = model.generate(**tok(text, return_tensors="pt"), max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.9)
print(tok.decode(out[0], skip_special_tokens=True))
```

Use non-thinking mode (`enable_thinking=False`); the adapter was trained and evaluated only in it.

## Limitations

- **Always test the output.** Short, self-contained Python functions only, and it is still wrong about half the time on MBPP+. Run generated code in a sandbox.
- **Self-tests at module level.** It often writes `assert` self-tests at the top of the module, a habit copied from the teacher. In 21% of test samples one of them fails when the module loads, and those answers are wrong. Strip top-level code if you only need the function.
- **Contamination.** MBPP+, HumanEval+ and the training sources may overlap with Qwen's pre-training data. The study measures gains over the same base model.
- **Not a general-purpose assistant.** It was not evaluated for safety, other languages or long programs.

## Provenance

Built by `kaggle_v2/tools/build_release.py` from two frozen adapters; their SHA-256 hashes are in `provenance.json` and match `reports/frozen_runs.json`. The full study, with configs, logs and every test number, is in the `kaggle_v2/` folder of the source repository (see `REPORT.md`).
