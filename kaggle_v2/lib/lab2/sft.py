"""
Completion-only SFT (S1, S2, D1, F1, F2). One process per GPU:  python -m lab2.sft run_config.json
train_file rows: {"id", "messages", "completion"}, or {"id", "text"} for continued pre-training on raw text (K1, loss on every token). The prompt is rendered exactly as at evaluation (non-thinking), the completion ends with
the end-of-turn token, and only the completion is in the loss. Uses the plain Trainer, so there is no chat-template guessing.
Config keys: experiment_id, output_dir, model_dir, parent_checkpoint, init_adapter, train_file, seed, max_hours, guard_step,
hp {lr, batch, accum, epochs, max_len, warmup_ratio}.
"""
import json
import os
import sys
import time
import traceback

from .train import LORA, load_jsonl, make_callbacks

END = "<|im_end|>"


def encode(tok, rows, max_len):
    from .generate import render
    end, out, dropped = tok.convert_tokens_to_ids(END), [], []
    assert isinstance(end, int) and end != tok.unk_token_id
    for r in rows:
        if "messages" not in r:          # raw-text row {"id", "text"} (K1 continued pre-training): every token is in the loss
            p, c = [], tok(r["text"], add_special_tokens=False).input_ids + [end]
        else:
            p = tok(render(tok, r["messages"], enable_thinking=False), add_special_tokens=False).input_ids
            c = tok(r["completion"], add_special_tokens=False).input_ids + [end]
        if len(p) + len(c) > max_len:
            dropped.append(r["id"])
            continue
        out.append({"input_ids": p + c, "labels": [-100] * len(p) + c})
    return out, dropped


def run(cfg):
    import psutil
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    from .generate import load_model
    t0, out, hp = time.time(), cfg["output_dir"], cfg["hp"]
    os.makedirs(out, exist_ok=True)
    set_seed(cfg["seed"])
    model, tok = load_model(cfg["model_dir"])
    if cfg.get("init_adapter"):
        model = PeftModel.from_pretrained(model, cfg["init_adapter"]).merge_and_unload()
    model.config.use_cache = False
    model.train()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(**LORA))
    for p in model.parameters():                     # fp16 autocast needs fp32 trainable weights
        if p.requires_grad:
            p.data = p.data.float()
    data, dropped = encode(tok, load_jsonl(cfg["train_file"]), hp["max_len"])

    def collate(xs):
        L = max(len(x["input_ids"]) for x in xs)
        pad = lambda v, fill: torch.tensor([list(x) + [fill] * (L - len(x)) for x in v])
        ids = [x["input_ids"] for x in xs]
        return {"input_ids": pad(ids, tok.pad_token_id), "attention_mask": pad([[1] * len(i) for i in ids], 0), "labels": pad([x["labels"] for x in xs], -100)}

    cb = make_callbacks(cfg["max_hours"], cfg.get("guard_step", 10), log_every=20)
    args = TrainingArguments(output_dir=out, learning_rate=hp["lr"], per_device_train_batch_size=hp["batch"], gradient_accumulation_steps=hp["accum"],
                             num_train_epochs=hp["epochs"], warmup_steps=hp["warmup_ratio"], lr_scheduler_type="cosine", max_grad_norm=1.0,
                             gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, fp16=True, logging_steps=5,
                             save_strategy="no", seed=cfg["seed"], data_seed=cfg["seed"], report_to="none", remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=collate, callbacks=[cb()])
    trainer.accelerator.scaler._init_scale = float(cfg.get("init_loss_scale", 128.0))
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    trainer.train()
    hours = (time.time() - t1) / 3600
    final = os.path.join(out, "checkpoint-final")
    model.save_pretrained(final)
    json.dump(trainer.state.log_history, open(f"{out}/log_history.json", "w"))
    bad = [n for n, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
    moved = sum(bool(p.any()) for n, p in model.named_parameters() if "lora_B" in n)
    opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    applied = max((int(x["step"]) for x in opt.state.values() if "step" in x), default=0)
    losses = [x["loss"] for x in trainer.state.log_history if "loss" in x]
    meta = {"experiment_id": cfg["experiment_id"], "method": "sft", "parent_checkpoint": cfg["parent_checkpoint"], "seed": cfg["seed"], "steps": trainer.state.global_step,
            "optimizer_updates": applied, "nonfinite_grad_logs": cb.bad_grad, "logged_grad_norms": cb.n_grad, "nonfinite_loss_logs": cb.nonfinite,
            "lora_B_nonzero": moved, "nonfinite_params": len(bad), "stopped_by_guard": cb.stopped, "projected_hours": cb.projected,
            "n_rows": len(data), "dropped_too_long": dropped, "completion_tokens": sum(sum(y != -100 for y in x["labels"]) for x in data),
            "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None, "train_hours": hours,
            "wall_hours": (time.time() - t0) / 3600, "seconds_per_step": hours * 3600 / max(trainer.state.global_step, 1),
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30, "peak_ram_gb": psutil.Process().memory_info().rss / 2**30, "config": cfg, "lora": LORA}
    for d in (out, final):
        json.dump(meta, open(f"{d}/experiment_meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("config", "lora", "dropped_too_long")}), flush=True)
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
