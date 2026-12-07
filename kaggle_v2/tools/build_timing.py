"""v2-g10t: FinQA timing, not an experiment (no evaluation, adapters not used). GPU 0: F3 GRPO with the standard GRPO settings and the
fixed generate wrapper (checks the G-10 out-of-memory fix); GPU 1: SFT on f2.jsonl with the imitation settings. Both stop at about 18 min."""
from nb import BOOTSTRAP, CACHE, DATA_DS, USER, UTILS_DS, code, md, write_kernel

SETS_DS = f"{USER}/llm-lab-v2-train-sets"
write_kernel("v2-g10t-timing", "v2 G10t Timing", [
    md("# FinQA timing (T4 x2, internet OFF, hard stop 0.8 h)\n\nNot an experiment: measures s/step and peak memory of F3 (GRPO) and F2-style SFT on FinQA prompts. No evaluation."),
    code(BOOTSTRAP),
    code('''
from lab2.setup_env import setup
ENV = setup(need_models=["2B"])
import hashlib
from lab2.session import run_queues
W = "/kaggle/working"
DATA = os.path.dirname(glob.glob("/kaggle/input/**/code_train.jsonl", recursive=True)[0])
SETS = os.path.dirname(glob.glob("/kaggle/input/**/sets_info.json", recursive=True)[0])
M = ENV["models"]["2B"]["path"]; PARENT = "Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc"
SUM = {"experiment_id": "v2_g10t_timing", "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
F3 = {"experiment_id": "v2_f3_timing", "output_dir": f"{W}/v2_f3_timing", "model_dir": M, "parent_checkpoint": PARENT, "init_adapter": None, "domain": "fin", "method": "grpo",
      "train_file": f"{DATA}/fin_train.jsonl", "train_sha256": sha(f"{DATA}/fin_train.jsonl"), "seed": 42, "max_hours": 0.3, "guard_step": 10,
      "hp": {"lr": 2e-5, "batch": 2, "accum": 8, "max_completion_length": 512, "temperature": 1.0, "top_p": 1.0, "logging_steps": 1, "save_steps": 50, "num_generations": 8, "max_steps": 150}}
F2 = {"experiment_id": "v2_f2_timing", "output_dir": f"{W}/v2_f2_timing", "model_dir": M, "parent_checkpoint": PARENT, "init_adapter": None, "train_file": f"{SETS}/f2.jsonl",
      "train_sha256": sha(f"{SETS}/f2.jsonl"), "seed": 42, "max_hours": 0.3, "guard_step": 20,
      "hp": {"lr": 1e-4, "batch": 2, "accum": 4, "epochs": 2, "max_len": 2048, "warmup_ratio": 0.05}}
QUEUES = {0: [{"name": "train_v2_f3_timing", "module": "lab2.train", "env": "main", "cfg": F3}], 1: [{"name": "train_v2_f2_timing", "module": "lab2.sft", "env": "main", "cfg": F2}]}
run_queues(QUEUES, W, SUM, T0, deadline=T0 + 0.7 * 3600, hard=T0 + 0.8 * 3600)
for f in sorted(glob.glob(f"{W}/v2_*/experiment_meta.json")):
    m = json.load(open(f)); print(m["experiment_id"], {k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in ("steps", "optimizer_updates", "seconds_per_step", "projected_hours", "peak_vram_gb", "stopped_by_guard")})
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS, SETS_DS), kernels=(CACHE,))
