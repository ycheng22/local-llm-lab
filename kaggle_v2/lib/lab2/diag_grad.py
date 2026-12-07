"""G-00b diagnostic: which batch layouts give non-finite LoRA gradients in fp16? (OPD in G-00 had 10 of 10 NaN gradient norms.)
No optimizer step is taken and nothing is evaluated; only train-split prompts are used."""
import json
import os
import sys
import time

from .generate import code_messages, extract_code, load_model, render  # noqa: F401
from .train import LORA, load_jsonl


def main(cfg):
    import torch
    from peft import LoraConfig, get_peft_model
    R = {}
    t0 = time.time()
    model, tok = load_model(cfg["m2b"])
    R["load_s"] = round(time.time() - t0, 1)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(**LORA))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    R["lora_dtype"] = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    tasks = load_jsonl(cfg["train_file"])[:400]
    enc = []
    for t in tasks:
        p = tok(render(tok, code_messages(t), enable_thinking=False), add_special_tokens=False).input_ids
        c = tok("```python\n" + t["reference"] + "\n```", add_special_tokens=False).input_ids[:200] if t.get("reference") else p[-100:]
        enc.append((p, c))
    enc.sort(key=lambda x: len(x[0]))
    short, long_ = enc[len(enc) // 10], enc[9 * len(enc) // 10]
    R["prompt_lengths"] = [len(short[0]), len(long_[0])]
    pad = tok.pad_token_id

    def batch(rows, layout):
        """layout: none | left (pad before the prompt) | right (pad after the completion)"""
        m = max(len(p) + len(c) for p, c in rows)
        I, A, L = [], [], []
        for p, c in rows:
            k = m - len(p) - len(c)
            seq, lab = p + c, [-100] * len(p) + c
            if layout == "left":
                I.append([pad] * k + seq), A.append([0] * k + [1] * len(seq)), L.append([-100] * k + lab)
            else:
                I.append(seq + [pad] * k), A.append([1] * len(seq) + [0] * k), L.append(lab + [-100] * k)
        return [torch.tensor(x, device="cuda:0") for x in (I, A, L)]

    def run(rows, layout, loss_kind, scale):
        model.zero_grad(set_to_none=True)
        ids, att, lab = batch(rows, layout)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=ids, attention_mask=att).logits
        valid = lab[:, 1:] != -100
        lo = out[:, :-1][valid].float()
        lp = torch.log_softmax(lo, -1)
        if loss_kind == "ce":
            loss = torch.nn.functional.nll_loss(lp, lab[:, 1:][valid])
        else:                                                   # reverse KL against a flatter copy of itself (stand-in teacher)
            q = torch.log_softmax(lo.detach() * 0.9, -1)
            loss = (lp.exp() * (lp - q)).sum(-1).mean()
        (loss * scale).backward()
        gs = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
        bad = [n for n, g in gs if not torch.isfinite(g).all()]
        ok = [g.float().div(scale).norm() for n, g in gs if torch.isfinite(g).all()]
        return {"loss": loss.item(), "logits_finite_valid": bool(torch.isfinite(lo).all()), "logits_finite_all": bool(torch.isfinite(out).all()),
                "n_grads": len(gs), "n_nonfinite": len(bad), "grad_norm_of_finite": torch.stack(ok).norm().item() if ok else None, "first_bad": bad[:2] + bad[-2:]}

    cases = [("single_short", [short], "right"), ("single_long", [long_], "right"), ("pair_same_prompt", [short, short], "right"),
             ("pair_left_pad", [short, long_], "left"), ("pair_right_pad", [short, long_], "right")]
    for name, rows, layout in cases:
        for kind in ("ce", "revkl"):
            for scale in (1.0, 1024.0, 65536.0):
                k = f"{name}|{kind}|{int(scale)}"
                try:
                    R[k] = run(rows, layout, kind, scale)
                except Exception as e:
                    R[k] = {"error": f"{type(e).__name__}: {e}"[:300]}
                print("[diag]", k, json.dumps(R[k])[:300], flush=True)
                json.dump(R, open(f"{cfg['out']}/diag_grad.json", "w"), indent=1)
    R["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(R, open(f"{cfg['out']}/diag_grad.json", "w"), indent=1)


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    os.makedirs(cfg["out"], exist_ok=True)
    main(cfg)
