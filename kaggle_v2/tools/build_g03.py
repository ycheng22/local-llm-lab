"""G-03: S1 / S2 / D1 tuning (3 learning rates each) and P1, each evaluated on dev with vLLM; plus the merge check."""
from nb import BOOTSTRAP, CACHE, DATA_DS, USER, UTILS_DS, code, md, write_kernel

SETS_DS = f"{USER}/llm-lab-v2-train-sets"
write_kernel("v2-g03-imitation", "v2 G03 Imitation", [
    md("""
# G-03 imitation tuning and P1 (T4 x2, internet OFF, hard stop 5.3 h)

S1, S2, D1: learning rates 5e-5, 1e-4, 2e-4, 2 epochs, same prompts. P1: DPO, one config. Dev set only. Rules: PLAN section 12.
Merge check: greedy dev answers, HF against vLLM, for the base model and for one adapter.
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
SUM = {"experiment_id": "v2_g03_imitation", "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}, "vllm_install": VI, "train_sets": INFO}
dev = [json.loads(x) for x in open(f"{DATA}/code_dev.jsonl", encoding="utf-8")]; assert len(dev) == 200
Q = f"{R}/dev.jsonl"
with open(Q, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": code_messages(t)}) + "\\n" for t in dev)
def job(name, n=8, greedy=False): return {"name": name, "req_file": Q, "think": False, "n": n, "greedy": greedy}
def gen(name, model, jobs, engine="vllm", adapter=None, delete=False):
    return {"name": name, "module": "lab2.gen_job", "env": "vllm" if engine == "vllm" else "main", "deadline_cfg": True, "timeout_min": 40,
            "cfg": {"engine": engine, "model": model, "adapter": adapter, "out": OUT, "jobs": jobs, "delete_model_after": delete}}
def arm(exp, method, sets, hp, extra_jobs=(), hf_check=False):
    out, merged = f"{W}/{exp}", f"/tmp/merged/{exp}"
    cfg = {"experiment_id": exp, "output_dir": out, "model_dir": M, "parent_checkpoint": PARENT, "init_adapter": None, "train_file": f"{SETS}/{sets}.jsonl",
           "train_sha256": INFO["sha256"][f"{sets}.jsonl"], "seed": 42, "max_hours": 1.3, "guard_step": 20, "hp": hp}
    st = [{"name": f"train_{exp}", "module": f"lab2.{method}", "env": "main", "cfg": cfg}]
    if hf_check: st.append(gen(f"hfgreedy_{exp}", M, [job(f"hf_greedy_{exp}", 1, True)], "hf", adapter=f"{out}/checkpoint-final"))
    st.append({"name": f"merge_{exp}", "module": "lab2.merge", "env": "main", "argv": [M, f"{out}/checkpoint-final", merged]})
    st.append(gen(f"dev_{exp}", merged, [job(f"dev_{exp}"), *extra_jobs], delete=True))
    return st
LR = {"5e-5": 5e-5, "1e-4": 1e-4, "2e-4": 2e-4}
sft = lambda lr: {"lr": LR[lr], "batch": 2, "accum": 4, "epochs": 2, "max_len": 1024, "warmup_ratio": 0.05}
E = lambda a, lr: f"v2_{a}_lr{lr}_seed42"
A = {(a, lr): arm(E(a, lr), "sft", a, sft(lr), [job(f"vllm_greedy_{E(a, lr)}", 1, True)] if (a, lr) == ("s1", "1e-4") else (), hf_check=(a, lr) == ("s1", "1e-4"))
     for a in ("s1", "s2", "d1") for lr in LR}
P1 = arm("v2_p1_seed42", "dpo", "p1", {"lr": 5e-5, "batch": 1, "accum": 8, "epochs": 1, "max_len": 1024, "warmup_ratio": 0.05, "beta": 0.1})
BASE = [gen("base_hf_greedy", M, [job("hf_greedy_base", 1, True)], "hf"), gen("base_vllm_greedy", M, [job("vllm_greedy_base", 1, True)])]
QUEUES = {0: A["s1", "1e-4"] + A["s1", "5e-5"] + A["s2", "1e-4"] + A["s2", "2e-4"] + A["d1", "5e-5"],
          1: A["d1", "1e-4"] + A["d1", "2e-4"] + A["s2", "5e-5"] + A["s1", "2e-4"] + P1 + BASE}
os.makedirs("/tmp/merged", exist_ok=True)
json.dump({g: [s["name"] for s in q] for g, q in QUEUES.items()}, open(f"{W}/queues.json", "w"), indent=1)
run_queues(QUEUES, W, SUM, T0, deadline=T0 + 5.0 * 3600, hard=T0 + 5.3 * 3600)
SUM["vllm_cache_mb"] = vllm_env.save_kernel_cache(); print(SUM["vllm_cache_mb"]); json.dump(SUM, open(f"{W}/summary.json", "w"), indent=1)
for f in sorted(glob.glob(f"{W}/v2_*/experiment_meta.json")):
    m = json.load(open(f)); print(m["experiment_id"], {k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in ("steps", "optimizer_updates", "nonfinite_grad_logs", "train_hours", "seconds_per_step", "peak_vram_gb", "stopped_by_guard")})
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS, SETS_DS), kernels=(CACHE, f"{USER}/v2-vllm-wheels", f"{USER}/v2-g01-baselines"))
