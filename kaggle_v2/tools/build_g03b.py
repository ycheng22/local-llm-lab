"""G-03b: the G-03 steps the 5.0 h deadline skipped, unchanged configs and experiment IDs (PLAN section 12, 2026-12-02).
Dev evaluation of the two trained 2e-4 adapters from G-03, D1 at 5e-5, P1, and the base greedy pair for the merge check."""
from nb import BOOTSTRAP, CACHE, DATA_DS, USER, UTILS_DS, code, md, write_kernel

SETS_DS = f"{USER}/llm-lab-v2-train-sets"
write_kernel("v2-g03b-imitation", "v2 G03b Imitation", [
    md("""
# G-03b: rest of the G-03 grid (T4 x2, internet OFF, hard stop 3.3 h)

Same configs and IDs as G-03. Dev evaluation of `v2_s1_lr2e-4_seed42` and `v2_s2_lr2e-4_seed42` (trained in G-03, mounted read-only),
D1 at 5e-5, P1, and the base greedy pair (HF and vLLM) for the merge check. Dev set only.
"""),
    code(BOOTSTRAP),
    code('''
from lab2.setup_env import setup
ENV = setup(need_models=["2B"])
import hashlib
from lab2 import vllm_env
from lab2.generate import code_messages
from lab2.session import run_queues
W = "/kaggle/working"; OUT = f"{W}/gen"; R = f"{W}/req"; os.makedirs(R, exist_ok=True)
DATA = os.path.dirname(glob.glob("/kaggle/input/**/code_train.jsonl", recursive=True)[0])
SETS = os.path.dirname(glob.glob("/kaggle/input/**/sets_info.json", recursive=True)[0])
INFO = json.load(open(f"{SETS}/sets_info.json"))
for f, h in INFO["sha256"].items(): assert hashlib.sha256(open(f"{SETS}/{f}", "rb").read()).hexdigest() == h, f"hash of {f}"
VI = vllm_env.install(); print(VI)
M = ENV["models"]["2B"]["path"]; PARENT = "Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc"
SUM = {"experiment_id": "v2_g03b_imitation", "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}, "vllm_install": VI, "train_sets": INFO}
dev = [json.loads(x) for x in open(f"{DATA}/code_dev.jsonl", encoding="utf-8")]; assert len(dev) == 200
Q = f"{R}/dev.jsonl"
with open(Q, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": code_messages(t)}) + "\\n" for t in dev)
def job(name, n=8, greedy=False): return {"name": name, "req_file": Q, "think": False, "n": n, "greedy": greedy}
def gen(name, model, jobs, engine="vllm", adapter=None, delete=False):
    return {"name": name, "module": "lab2.gen_job", "env": "vllm" if engine == "vllm" else "main", "deadline_cfg": True, "timeout_min": 40,
            "cfg": {"engine": engine, "model": model, "adapter": adapter, "out": OUT, "jobs": jobs, "delete_model_after": delete}}
def evaluate(exp, adapter):
    merged = f"/tmp/merged/{exp}"
    return [{"name": f"merge_{exp}", "module": "lab2.merge", "env": "main", "argv": [M, adapter, merged]}, gen(f"dev_{exp}", merged, [job(f"dev_{exp}")], delete=True)]
def arm(exp, method, sets, hp):
    out = f"{W}/{exp}"
    cfg = {"experiment_id": exp, "output_dir": out, "model_dir": M, "parent_checkpoint": PARENT, "init_adapter": None, "train_file": f"{SETS}/{sets}.jsonl",
           "train_sha256": INFO["sha256"][f"{sets}.jsonl"], "seed": 42, "max_hours": 1.3, "guard_step": 20, "hp": hp}
    return [{"name": f"train_{exp}", "module": f"lab2.{method}", "env": "main", "cfg": cfg}] + evaluate(exp, f"{out}/checkpoint-final")
def trained(exp):
    p = glob.glob(f"/kaggle/input/**/{exp}/checkpoint-final/adapter_model.safetensors", recursive=True); assert len(p) == 1, (exp, p)
    m = json.load(open(os.path.join(os.path.dirname(p[0]), "experiment_meta.json"))); assert m["optimizer_updates"] == 440 and m["lora_B_nonzero"] == 96, m
    return os.path.dirname(p[0])
D1 = arm("v2_d1_lr5e-5_seed42", "sft", "d1", {"lr": 5e-5, "batch": 2, "accum": 4, "epochs": 2, "max_len": 1024, "warmup_ratio": 0.05})
P1 = arm("v2_p1_seed42", "dpo", "p1", {"lr": 5e-5, "batch": 1, "accum": 8, "epochs": 1, "max_len": 1024, "warmup_ratio": 0.05, "beta": 0.1})
OLD = [s for e in ("v2_s1_lr2e-4_seed42", "v2_s2_lr2e-4_seed42") for s in evaluate(e, trained(e))]
BASE = [gen("base_hf_greedy", M, [job("hf_greedy_base", 1, True)], "hf"), gen("base_vllm_greedy", M, [job("vllm_greedy_base", 1, True)])]
QUEUES = {0: D1 + BASE, 1: OLD + P1}
os.makedirs("/tmp/merged", exist_ok=True)
json.dump({g: [s["name"] for s in q] for g, q in QUEUES.items()}, open(f"{W}/queues.json", "w"), indent=1)
run_queues(QUEUES, W, SUM, T0, deadline=T0 + 3.0 * 3600, hard=T0 + 3.3 * 3600)
for f in sorted(glob.glob(f"{W}/v2_*/experiment_meta.json")):
    m = json.load(open(f)); print(m["experiment_id"], {k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in ("steps", "optimizer_updates", "nonfinite_grad_logs", "train_hours", "seconds_per_step", "peak_vram_gb", "stopped_by_guard") if k in m})
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS, SETS_DS), kernels=(CACHE, f"{USER}/v2-vllm-wheels", f"{USER}/v2-g03-imitation"))
