"""Step 7.4: one LoRA adapter for the best 2B (C1), prepared locally, never uploaded by this script:
    python kaggle_v2/tools/build_release.py   -> kaggle_v2/release/qwen3.5-2b-code-c1/
C1 was trained on top of D1 merged into the base, so its effect is W0 + s*(B_d A_d) + s*(B_c A_c) with s = alpha/r = 2 for both.
That is exactly one rank-32 LoRA with A = [A_d; A_c], B = [B_d, B_c] and alpha 64 (s = 64/32 = 2), so the release loads directly on
Qwen/Qwen3.5-2B. The seed is chosen by dev Pass@1 (seed 42: 57.1%, against 55.9 and 55.3), never by test. Pure tensor concatenation;
no model code runs."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

K = Path(__file__).resolve().parents[1]
SEED = 42
D1, C1 = K / f"adapters/v2_d1_lr2e-4_seed{SEED}", K / f"adapters/v2_c1_seed{SEED}"
OUT = K / "release/qwen3.5-2b-code-c1"
assert not OUT.exists(), f"{OUT} exists; never overwritten"
frozen = {r["experiment_id"]: r for r in json.load(open(K / "reports/frozen_runs.json"))["runs"]}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
for d, e in ((D1, f"v2_d1_lr2e-4_seed{SEED}"), (C1, f"v2_c1_seed{SEED}")):
    assert sha(d / "adapter_model.safetensors") == frozen[e]["adapter_sha256"], f"{e} differs from the frozen hash"
cd, cc = (json.load(open(d / "adapter_config.json")) for d in (D1, C1))
assert cd["r"] == cc["r"] == 16 and cd["lora_alpha"] == cc["lora_alpha"] == 32 and set(cd["target_modules"]) == set(cc["target_modules"])
wd, wc = load_file(D1 / "adapter_model.safetensors"), load_file(C1 / "adapter_model.safetensors")
assert set(wd) == set(wc), "different module sets"
out = {}
for k in wd:
    a, b = wd[k].float(), wc[k].float()
    if ".lora_A." in k:
        out[k] = torch.cat([a, b], 0).contiguous()           # (2r, in)
    elif ".lora_B." in k:
        out[k] = torch.cat([a, b], 1).contiguous()           # (out, 2r)
    else:
        raise ValueError(k)
for k in out:                                                # exactness check: B@A of the combined adapter equals the sum
    if ".lora_A." in k:
        kb = k.replace(".lora_A.", ".lora_B.")
        diff = (out[kb] @ out[k] - (wd[kb].float() @ wd[k].float() + wc[kb].float() @ wc[k].float())).abs().max().item()
        assert diff < 1e-4, (k, diff)
OUT.mkdir(parents=True)
save_file({k: v.to(torch.float16) for k, v in out.items()}, OUT / "adapter_model.safetensors", metadata={"format": "pt"})
cfg = {**cc, "r": 32, "lora_alpha": 64, "base_model_name_or_path": "Qwen/Qwen3.5-2B", "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc"}
json.dump(cfg, open(OUT / "adapter_config.json", "w"), indent=2)
prov = {"built_from": {e: frozen[e]["adapter_sha256"] for e in (f"v2_d1_lr2e-4_seed{SEED}", f"v2_c1_seed{SEED}")},
        "method": "rank concatenation, exact up to fp16 storage", "adapter_sha256": sha(OUT / "adapter_model.safetensors")}
json.dump(prov, open(OUT / "provenance.json", "w"), indent=1)
print(json.dumps(prov, indent=1), f"{len(out)} tensors")
