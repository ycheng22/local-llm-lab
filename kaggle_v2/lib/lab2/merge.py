"""
Merge a LoRA adapter into a copy of the original checkpoint, keeping its layout (vLLM loads the original multimodal layout only).
Changed tensors are stored in fp32, so a small delta is not lost in the bf16 of the base file; the engine casts to fp16 when loading,
as HF does. Needs torch and safetensors only (works in both environments).
    python -m lab2.merge <base dir> <adapter dir> <output dir>
"""
import glob
import json
import os
import re
import shutil
import sys
import time


def target_key(adapter_key, names):
    """Adapter module -> base tensor name, matched by the layer path so it does not depend on the wrapper prefix."""
    m = re.search(r"(layers\.\d+\..+)\.lora_A\.weight$", adapter_key)
    assert m, adapter_key
    hits = [n for n in names if n.endswith(m.group(1) + ".weight") and "visual" not in n and "mtp" not in n]
    assert len(hits) == 1, (adapter_key, hits)
    return hits[0]


def merge(base, adapter, out):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    t = time.time()
    cfg = json.load(open(f"{adapter}/adapter_config.json"))
    assert cfg["peft_type"] == "LORA" and not cfg.get("use_dora") and not cfg.get("use_rslora") and not cfg.get("modules_to_save") and cfg["bias"] == "none"
    scale = cfg["lora_alpha"] / cfg["r"]
    A = load_file(f"{adapter}/adapter_model.safetensors")
    shards = sorted(glob.glob(f"{base}/*.safetensors"))
    names = []
    for s in shards:
        with safe_open(s, "pt") as f:
            names += list(f.keys())
    delta = {}
    for k in A:
        if k.endswith("lora_A.weight"):
            delta[target_key(k, names)] = (k, k.replace("lora_A", "lora_B"))
    assert len(delta) * 2 == len(A), (len(delta), len(A))
    os.makedirs(out, exist_ok=False)
    for p in glob.glob(f"{base}/*"):
        if os.path.isfile(p) and not p.endswith(".safetensors"):
            shutil.copy(p, out)
    changed, max_rel = 0, 0.0
    for s in shards:
        with safe_open(s, "pt") as f:
            T = {n: f.get_tensor(n) for n in f.keys()}
        for n in T:
            if n in delta:
                a, b = (A[x].float() for x in delta[n])
                w = T[n].float()
                d = (b @ a) * scale
                assert d.shape == w.shape and torch.isfinite(d).all(), n
                T[n] = w + d
                changed += 1
                max_rel = max(max_rel, float(d.norm() / w.norm()))
        save_file(T, f"{out}/{os.path.basename(s)}", metadata={"format": "pt"})
    assert changed == len(delta), (changed, len(delta))
    info = {"base": base, "adapter": adapter, "tensors_changed": changed, "scale": scale, "max_relative_delta": max_rel, "seconds": round(time.time() - t, 1)}
    json.dump(info, open(f"{out}/merge_info.json", "w"), indent=1)
    return info


if __name__ == "__main__":
    print(json.dumps(merge(*sys.argv[1:4])))
