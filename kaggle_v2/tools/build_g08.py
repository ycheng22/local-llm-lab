"""G-08: S1 and D1 seeds 43 and 44 with the G-03 winners frozen (PLAN section 12, 2026-12-02), each evaluated on dev with vLLM."""
from nb import BOOTSTRAP, CACHE, DATA_DS, USER, UTILS_DS, code, md, write_kernel

SETS_DS = f"{USER}/llm-lab-v2-train-sets"
WIN = {"s1": "5e-5", "d1": "2e-4"}
write_kernel("v2-g08-seeds", "v2 G08 Seeds", [
    md(f"""
# G-08: S1 and D1 seeds 43, 44 (T4 x2, internet OFF, hard stop 3.6 h)

Frozen G-03 winners {WIN}; every other setting as in G-03. Dev set only.
"""),
    code(BOOTSTRAP),
    code(f"WIN = {WIN!r}\n" + '''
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
SUM = {"experiment_id": "v2_g08_seeds", "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}, "vllm_install": VI, "train_sets": INFO, "winners": WIN}
dev = [json.loads(x) for x in open(f"{DATA}/code_dev.jsonl", encoding="utf-8")]; assert len(dev) == 200
Q = f"{R}/dev.jsonl"
with open(Q, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": code_messages(t)}) + "\\n" for t in dev)
LR = {"5e-5": 5e-5, "1e-4": 1e-4, "2e-4": 2e-4}
def arm(a, seed):
    exp = f"v2_{a}_lr{WIN[a]}_seed{seed}"; out, merged = f"{W}/{exp}", f"/tmp/merged/{exp}"
    hp = {"lr": LR[WIN[a]], "batch": 2, "accum": 4, "epochs": 2, "max_len": 1024, "warmup_ratio": 0.05}
    cfg = {"experiment_id": exp, "output_dir": out, "model_dir": M, "parent_checkpoint": PARENT, "init_adapter": None, "train_file": f"{SETS}/{a}.jsonl",
           "train_sha256": INFO["sha256"][f"{a}.jsonl"], "seed": seed, "max_hours": 1.3, "guard_step": 20, "hp": hp}
    return [{"name": f"train_{exp}", "module": "lab2.sft", "env": "main", "cfg": cfg},
            {"name": f"merge_{exp}", "module": "lab2.merge", "env": "main", "argv": [M, f"{out}/checkpoint-final", merged]},
            {"name": f"dev_{exp}", "module": "lab2.gen_job", "env": "vllm", "deadline_cfg": True, "timeout_min": 40,
             "cfg": {"engine": "vllm", "model": merged, "adapter": None, "out": OUT, "delete_model_after": True,
                     "jobs": [{"name": f"dev_{exp}", "req_file": Q, "think": False, "n": 8, "greedy": False}]}}]
QUEUES = {0: arm("d1", 43) + arm("s1", 43), 1: arm("d1", 44) + arm("s1", 44)}
os.makedirs("/tmp/merged", exist_ok=True)
json.dump({g: [s["name"] for s in q] for g, q in QUEUES.items()}, open(f"{W}/queues.json", "w"), indent=1)
run_queues(QUEUES, W, SUM, T0, deadline=T0 + 3.3 * 3600, hard=T0 + 3.6 * 3600)
for f in sorted(glob.glob(f"{W}/v2_*/experiment_meta.json")):
    m = json.load(open(f)); print(m["experiment_id"], {k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in ("steps", "optimizer_updates", "nonfinite_grad_logs", "train_hours", "seconds_per_step", "peak_vram_gb", "stopped_by_guard")})
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS, SETS_DS), kernels=(CACHE, f"{USER}/v2-vllm-wheels", f"{USER}/v2-g03-imitation"))
