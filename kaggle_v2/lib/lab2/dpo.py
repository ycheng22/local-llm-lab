"""
DPO (P1) on verified pass/fail pairs. One process per GPU:  python -m lab2.dpo run_config.json
train_file rows: {"id", "messages", "chosen", "rejected"}. Rendering is the same as in sft.py; the loss is the standard DPO loss on the
summed completion log-probabilities. Reference log-probabilities come from the start model and are computed once before training.
Config keys as sft.py; hp {lr, batch (pairs), accum, epochs, max_len, warmup_ratio, beta}.
"""
import json
import os
import sys
import time
import traceback

from .sft import encode
from .train import LORA, load_jsonl, make_callbacks


def pairs(tok, rows, max_len):
    out, dropped = [], []
    for r in rows:
        a, _ = encode(tok, [{**r, "completion": r["chosen"]}], max_len)
        b, _ = encode(tok, [{**r, "completion": r["rejected"]}], max_len)
        if a and b:
            out.append({"chosen": a[0], "rejected": b[0]})
        else:
            dropped.append(r["id"])
    return out, dropped


def seq_logps(model, batch):
    """Sum of completion log-probabilities per row; the vocabulary projection is cast to fp32 only where it is needed."""
    import torch.nn.functional as F
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits[:, :-1]
    y = batch["labels"][:, 1:]
    res = []
    for i in range(y.shape[0]):
        m = y[i] != -100
        res.append(-F.cross_entropy(logits[i][m].float(), y[i][m], reduction="sum"))
    import torch
    return torch.stack(res)


def run(cfg):
    import psutil
    import torch
    import torch.nn.functional as F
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
    data, dropped = pairs(tok, load_jsonl(cfg["train_file"]), hp["max_len"])
    dev = "cuda:0"

    def to_batch(xs):
        L = max(len(x["input_ids"]) for x in xs)
        pad = lambda v, fill: torch.tensor([list(x) + [fill] * (L - len(x)) for x in v])
        ids = [x["input_ids"] for x in xs]
        return {"input_ids": pad(ids, tok.pad_token_id), "attention_mask": pad([[1] * len(i) for i in ids], 0), "labels": pad([x["labels"] for x in xs], -100)}

    t = time.time()
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for k, d in enumerate(data):
            d["ref"] = seq_logps(model, {a: b.to(dev) for a, b in to_batch([d["chosen"], d["rejected"]]).items()}).tolist()
            if k % 200 == 0:
                print(f"[job ref] {k}/{len(data)} {(time.time() - t) / 60:.1f} min", flush=True)
    assert all(abs(x) < 1e6 for d in data for x in d["ref"]), "non-finite reference log-probabilities"
    ref_s = time.time() - t

    def collate(xs):
        b = to_batch([x["chosen"] for x in xs] + [x["rejected"] for x in xs])
        b["ref"] = torch.tensor([x["ref"][0] for x in xs] + [x["ref"][1] for x in xs])
        return b

    hist = []

    class DPO(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            ref = inputs.pop("ref")
            lp = seq_logps(model, inputs) - ref
            n = lp.shape[0] // 2
            margin = lp[:n] - lp[n:]
            loss = -F.logsigmoid(hp["beta"] * margin).mean()
            hist.append([float(loss.detach()), float((margin > 0).float().mean()), float(lp[:n].mean().detach()), float(lp[n:].mean().detach())])
            return loss

    model.train()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(**LORA))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    cb = make_callbacks(cfg["max_hours"], cfg.get("guard_step", 10), log_every=10)
    args = TrainingArguments(output_dir=out, learning_rate=hp["lr"], per_device_train_batch_size=hp["batch"], gradient_accumulation_steps=hp["accum"],
                             num_train_epochs=hp["epochs"], warmup_steps=hp["warmup_ratio"], lr_scheduler_type="cosine", max_grad_norm=1.0,
                             gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, fp16=True, logging_steps=5,
                             save_strategy="no", seed=cfg["seed"], data_seed=cfg["seed"], report_to="none", remove_unused_columns=False)
    trainer = DPO(model=model, args=args, train_dataset=data, data_collator=collate, callbacks=[cb()])
    trainer.model_accepts_loss_kwargs = False       # the mean loss above is then divided by the accumulation steps by the Trainer
    trainer.accelerator.scaler._init_scale = float(cfg.get("init_loss_scale", 128.0))
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    trainer.train()
    hours = (time.time() - t1) / 3600
    final = os.path.join(out, "checkpoint-final")
    model.save_pretrained(final)
    json.dump(trainer.state.log_history, open(f"{out}/log_history.json", "w"))
    json.dump(hist, open(f"{out}/dpo_history.json", "w"))
    bad = [n for n, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
    moved = sum(bool(p.any()) for n, p in model.named_parameters() if "lora_B" in n)
    opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    applied = max((int(x["step"]) for x in opt.state.values() if "step" in x), default=0)
    q = max(1, len(hist) // 10)
    avg = lambda h: [round(sum(c) / len(c), 4) for c in zip(*h)]
    meta = {"experiment_id": cfg["experiment_id"], "method": "dpo", "parent_checkpoint": cfg["parent_checkpoint"], "seed": cfg["seed"], "steps": trainer.state.global_step,
            "optimizer_updates": applied, "nonfinite_grad_logs": cb.bad_grad, "logged_grad_norms": cb.n_grad, "nonfinite_loss_logs": cb.nonfinite,
            "lora_B_nonzero": moved, "nonfinite_params": len(bad), "stopped_by_guard": cb.stopped, "projected_hours": cb.projected, "n_pairs": len(data),
            "dropped_too_long": dropped, "loss_acc_chosen_rejected_first": avg(hist[:q]), "loss_acc_chosen_rejected_last": avg(hist[-q:]), "ref_seconds": ref_s,
            "train_hours": hours, "wall_hours": (time.time() - t0) / 3600, "seconds_per_step": hours * 3600 / max(trainer.state.global_step, 1),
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
