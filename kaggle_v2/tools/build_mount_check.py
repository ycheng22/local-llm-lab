"""v2-mount-check: CPU only, not an experiment. Checks that the second account can mount every input the window B sessions use."""
from nb import BOOTSTRAP, CACHE, DATA_DS, SRC, USER, UTILS_DS, WHEELS, code, md, write_kernel

write_kernel("v2-mount-check", "v2 Mount Check", [
    md("# Mount check (CPU, not an experiment)"),
    code(BOOTSTRAP),
    code('''
import hashlib
need = {"lib": "setup_env.py", "data": "MANIFEST.sha256", "sets": "sets_info.json", "cache": "CACHE_MANIFEST.json", "wheels": "vllm-*.whl",
        "d1_42": "v2_d1_lr2e-4_seed42/checkpoint-final/adapter_model.safetensors", "d1_43": "v2_d1_lr2e-4_seed43/checkpoint-final/adapter_model.safetensors",
        "d1_44": "v2_d1_lr2e-4_seed44/checkpoint-final/adapter_model.safetensors", "vllm_cache": "vllm_cache.tgz", "model_2b": "models/2B/config.json"}
res = {k: glob.glob(f"/kaggle/input/**/{p}", recursive=True) for k, p in need.items()}
for k, v in res.items(): print(k, len(v), v[:1])
sets = os.path.dirname(res["sets"][0]); info = json.load(open(f"{sets}/sets_info.json"))
bad = [f for f, h in info["sha256"].items() if hashlib.sha256(open(f"{sets}/{f}", "rb").read()).hexdigest() != h]
print("train-set hash mismatches:", bad)
assert all(len(v) == 1 for v in res.values()) and not bad, "missing or duplicate inputs"
print("ALL INPUTS OK")
'''),
], gpu=False, internet=False, datasets=(UTILS_DS, DATA_DS, f"{USER}/llm-lab-v2-train-sets"),
   kernels=(CACHE, WHEELS, f"{SRC}/v2-g03-imitation", f"{SRC}/v2-g08-seeds"))
