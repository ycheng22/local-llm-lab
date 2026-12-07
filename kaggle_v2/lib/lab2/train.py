"""
GRPO and on-policy distillation. Run one process per GPU:
    CUDA_VISIBLE_DEVICES=0 python -m lab2.train /kaggle/working/<exp>/run_config.json

Config keys: method (grpo|opd), experiment_id, output_dir, model_dir, parent_checkpoint, init_adapter, train_file, domain (code|fin),
seed, max_hours, guard_step, hp {...}, and for opd teacher_dir, teacher_4bit.
One binary reward per domain (AGENTS.md rule 11). `enable_thinking` is always explicit.
"""
import json
import os
import sys
import time
import traceback

LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none", "task_type": "CAUSAL_LM",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def make_callbacks(max_hours, guard_step, log_every=5):
    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        stopped, projected, t0, nonfinite, bad_grad, n_grad = False, None, None, 0, 0, 0

        def on_train_begin(self, args, state, control, **kw):
            Progress.t0 = time.time()

        def on_log(self, args, state, control, logs=None, **kw):
            x = (logs or {}).get("loss")
            if x is not None and not (float("-inf") < x < float("inf")):
                Progress.nonfinite += 1
            g = (logs or {}).get("grad_norm")
            if g is not None:
                Progress.n_grad += 1
                Progress.bad_grad += not (float("-inf") < float(g) < float("inf"))

        def on_step_end(self, args, state, control, **kw):
            import torch
            s, el = state.global_step, time.time() - Progress.t0
            if s == 1 or s % log_every == 0:
                last = next((e for e in reversed(state.log_history) if "loss" in e), {})
                print(f"[Progress {s}/{state.max_steps} | {el / s:.1f} s/step | ETA {(state.max_steps - s) * el / s / 60:.1f} min | "
                      f"{ {k: round(v, 4) for k, v in last.items() if k in ('loss', 'reward', 'entropy', 'frac_reward_zero_std')} } | "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB]", flush=True)
            if Progress.n_grad >= 8 and Progress.bad_grad == Progress.n_grad:      # G-00 OPD: finite loss, yet no update was ever applied
                raise RuntimeError(f"all {Progress.n_grad} logged gradient norms are non-finite: the optimizer has applied no update")
            if s == guard_step:
                Progress.projected = el / s * state.max_steps / 3600
                print(f"[Guard] projected {Progress.projected:.2f} h, limit {max_hours} h", flush=True)
            if max_hours and (el / 3600 > max_hours or (s == guard_step and Progress.projected > max_hours)):
                Progress.stopped = True
                control.should_training_stop = True
                control.should_save = True
    return Progress


def strip_mm(model):
    """TRL may add mm_token_type_ids for Qwen; the text model rejects it. functools.wraps keeps the signature visible, so generate
    still sees `logits_to_keep` and computes only the last position's logits in prefill (without it, a FinQA prompt batch needs 10 GB)."""
    import functools
    g, f = model.generate, model.forward
    model.generate = functools.wraps(g)(lambda *a, **k: g(*a, **{x: y for x, y in k.items() if x != "mm_token_type_ids"}))
    model.forward = functools.wraps(f)(lambda *a, **k: f(*a, **{x: y for x, y in k.items() if x != "mm_token_type_ids"}))


def make_reward(tasks, domain):
    from . import fin
    from .generate import extract_code, final_answer
    from .verifier import Verifier
    by = {t["id"]: t for t in tasks}
    ver = Verifier(workers=2) if domain == "code" else None      # two arms share the 4 CPU cores

    def unit_test_reward(prompts, completions, task_id, **kw):
        texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
        ans = [final_answer(t, enable_thinking=False)[0] for t in texts]
        if domain == "fin":
            return [float(fin.score(by[i], a)) for i, a in zip(task_id, ans)]
        items = [(by[i], extract_code(a, by[i]["entry_point"])) for i, a in zip(task_id, ans)]
        return [r["reward"] for r in ver.verify_many(items)]
    return unit_test_reward


def run(cfg):
    import psutil
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel

    from . import fin
    from .generate import code_messages, load_model
    t0, out, hp, domain = time.time(), cfg["output_dir"], cfg["hp"], cfg["domain"]
    os.makedirs(out, exist_ok=True)
    tasks = load_jsonl(cfg["train_file"])
    msgs = code_messages if domain == "code" else fin.fin_messages
    ds = Dataset.from_list([{"prompt": msgs(t), "task_id": t["id"]} for t in tasks])
    model, tok = load_model(cfg["model_dir"])
    if cfg.get("init_adapter"):
        model = PeftModel.from_pretrained(model, cfg["init_adapter"]).merge_and_unload()
    model.config.use_cache = False
    strip_mm(model)
    cb = make_callbacks(cfg["max_hours"], cfg.get("guard_step", 5))
    common = dict(output_dir=out, learning_rate=hp["lr"], per_device_train_batch_size=hp["batch"], gradient_accumulation_steps=hp["accum"],
                  max_completion_length=hp["max_completion_length"], max_steps=hp["max_steps"], gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant": False}, fp16=True, bf16=False, logging_steps=hp.get("logging_steps", 5),
                  save_steps=hp.get("save_steps", 50), save_total_limit=2, seed=cfg["seed"], report_to="none", remove_unused_columns=False,
                  temperature=hp["temperature"], top_p=hp["top_p"], top_k=0, chat_template_kwargs={"enable_thinking": False})
    lora = LoraConfig(**LORA)
    if cfg["method"] == "grpo":
        from trl import GRPOConfig, GRPOTrainer
        trainer = GRPOTrainer(model=model, reward_funcs=[make_reward(tasks, domain)],
                              args=GRPOConfig(num_generations=hp["num_generations"], **common),
                              train_dataset=ds, peft_config=lora, processing_class=tok, callbacks=[cb()])
    elif cfg["method"] == "opd":
        from trl import DistillationConfig, DistillationTrainer
        teacher, _ = load_model(cfg["teacher_dir"], load_in_4bit=cfg.get("teacher_4bit", False))
        strip_mm(teacher)
        trainer = DistillationTrainer(model=model, teacher_model=teacher, args=DistillationConfig(beta=hp["beta"], **common),
                                      train_dataset=ds, peft_config=lora, processing_class=tok, callbacks=[cb()])
    else:
        raise ValueError(cfg["method"])
    # fp16 start-up: the default loss scale 65536 overflows and silently skips the first updates (G-00, G-00b)
    trainer.accelerator.scaler._init_scale = float(cfg.get("init_loss_scale", 128.0))
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    trainer.train()
    hours = (time.time() - t1) / 3600
    final = os.path.join(out, "checkpoint-final")
    trainer.save_model(final)
    json.dump(trainer.state.log_history, open(f"{out}/log_history.json", "w"))
    bad = [n for n, p in trainer.model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
    moved = sum(bool(p.any()) for n, p in trainer.model.named_parameters() if "lora_B" in n)
    applied = max((int(x["step"]) for x in trainer.optimizer.state.values() if "step" in x), default=0)
    meta = {"optimizer_updates": applied, "nonfinite_grad_logs": cb.bad_grad, "logged_grad_norms": cb.n_grad, "lora_B_nonzero": moved, "experiment_id": cfg["experiment_id"], "method": cfg["method"], "parent_checkpoint": cfg["parent_checkpoint"], "seed": cfg["seed"],
            "steps": trainer.state.global_step, "stopped_by_guard": cb.stopped, "projected_hours": cb.projected,
            "train_hours": hours, "wall_hours": (time.time() - t0) / 3600, "seconds_per_step": hours * 3600 / max(trainer.state.global_step, 1),
            "nonfinite_loss_logs": cb.nonfinite, "nonfinite_params": len(bad), "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
            "peak_ram_gb": psutil.Process().memory_info().rss / 2**30, "config": cfg, "lora": LORA}
    json.dump(meta, open(f"{out}/experiment_meta.json", "w"), indent=1)
    json.dump(meta, open(f"{final}/experiment_meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("config", "lora")}), flush=True)
    assert moved and applied and not bad, f"training did not update the model: {applied} optimizer updates, {moved} non-zero lora_B, {len(bad)} non-finite"


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    try:
        run(cfg)
    except Exception:
        traceback.print_exc()
        os.makedirs(cfg["output_dir"], exist_ok=True)
        open(os.path.join(cfg["output_dir"], "FAILED.txt"), "w").write(traceback.format_exc())
        sys.exit(1)
