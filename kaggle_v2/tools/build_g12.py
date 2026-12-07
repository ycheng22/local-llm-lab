"""G-12: F1 (gold-program rationales) and F2 (verified 4B rationales) SFT on FinQA, seed 42, one per GPU, each evaluated on FinQA dev
(n=4 and greedy) with vLLM. Settings fixed in PLAN section 12 (2026-12-03) before this session: lr 2e-4, 2 epochs, micro-batch 1 x 8, max_len 2048."""
from nb import BOOTSTRAP, CACHE, DATA_DS, SRC, USER, UTILS_DS, WHEELS, code, md, write_kernel

SETS_DS = f"{USER}/llm-lab-v2-train-sets"
write_kernel("v2-g12-fin-sft", "v2 G12 Fin SFT", [
    md("# G-12: F1 and F2 SFT on FinQA (T4 x2, internet OFF, hard stop 4.8 h)\n\nF1: rationales built from FinQA gold programs. F2: verified 4B rationales. "
       "Same 1,565 prompts, seed 42, lr 2e-4, 2 epochs, micro-batch 1 x 8, max_len 2048. FinQA dev only."),
    code(BOOTSTRAP),
    code('''
from lab2.setup_env import setup
ENV = setup(need_models=["2B"])
import hashlib
from lab2 import fin, vllm_env
from lab2.session import run_queues
W = "/kaggle/working"; OUT = f"{W}/gen"; R = f"{W}/req"; os.makedirs(R, exist_ok=True)
DATA = os.path.dirname(glob.glob("/kaggle/input/**/fin_dev.jsonl", recursive=True)[0])
SETS = os.path.dirname(glob.glob("/kaggle/input/**/sets_info.json", recursive=True)[0])
INFO, F1I = json.load(open(f"{SETS}/sets_info.json")), json.load(open(f"{SETS}/f1_info.json"))
SHA = {**INFO["sha256"], **F1I["sha256"]}
for f, h in SHA.items(): assert hashlib.sha256(open(f"{SETS}/{f}", "rb").read()).hexdigest() == h, f"hash of {f}"
VI = vllm_env.install(); print(VI)
M = ENV["models"]["2B"]["path"]; PARENT = "Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc"
SUM = {"experiment_id": "v2_g12_fin_sft", "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}, "vllm_install": VI, "train_sets": SHA}
fdev = [json.loads(x) for x in open(f"{DATA}/fin_dev.jsonl", encoding="utf-8")]
FQ = f"{R}/fdev.jsonl"
with open(FQ, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": fin.fin_messages(t)}) + "\\n" for t in fdev)
def arm(a, seed=42):
    exp = f"v2_{a}_seed{seed}"; out, merged = f"{W}/{exp}", f"/tmp/merged/{exp}"
    hp = {"lr": 2e-4, "batch": 1, "accum": 8, "epochs": 2, "max_len": 2048, "warmup_ratio": 0.05}
    cfg = {"experiment_id": exp, "output_dir": out, "model_dir": M, "parent_checkpoint": PARENT, "init_adapter": None, "train_file": f"{SETS}/{a}.jsonl",
           "train_sha256": SHA[f"{a}.jsonl"], "seed": seed, "max_hours": 3.7, "guard_step": 20, "hp": hp}
    return [{"name": f"train_{exp}", "module": "lab2.sft", "env": "main", "cfg": cfg},
            {"name": f"merge_{exp}", "module": "lab2.merge", "env": "main", "argv": [M, f"{out}/checkpoint-final", merged]},
            {"name": f"dev_{exp}", "module": "lab2.gen_job", "env": "vllm", "deadline_cfg": True, "timeout_min": 40,
             "cfg": {"engine": "vllm", "model": merged, "adapter": None, "out": OUT, "delete_model_after": True,
                     "jobs": [{"name": f"fdev_{exp}", "req_file": FQ, "think": False, "n": 4, "greedy": False},
                              {"name": f"fdev_greedy_{exp}", "req_file": FQ, "think": False, "n": 1, "greedy": True}]}}]
QUEUES = {0: arm("f2"), 1: arm("f1")}
os.makedirs("/tmp/merged", exist_ok=True)
json.dump({g: [s["name"] for s in q] for g, q in QUEUES.items()}, open(f"{W}/queues.json", "w"), indent=1)
run_queues(QUEUES, W, SUM, T0, deadline=T0 + 4.4 * 3600, hard=T0 + 4.8 * 3600)
for f in sorted(glob.glob(f"{W}/v2_*/experiment_meta.json")):
    m = json.load(open(f)); print(m["experiment_id"], {k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in ("steps", "optimizer_updates", "nonfinite_grad_logs", "train_hours", "seconds_per_step", "peak_vram_gb", "stopped_by_guard", "n_rows")})
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS, SETS_DS), kernels=(CACHE, WHEELS, f"{SRC}/v2-g03-imitation"))
