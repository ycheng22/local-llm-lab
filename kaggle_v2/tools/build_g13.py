"""G-13: F3 seed 44 (GPU 0, the same settings as build_grpo.py) and the K track (GPU 1). Settings fixed in PLAN section 12 (2026-12-03) before
this session. GPU 1: the 4B writes and filters the regulation questions (lab2.kq), K0 (base, closed book) and K2 (base + BM25 top-3) are evaluated,
K1 is LoRA continued pre-training on the 723 regulation passages, then K1 (closed book) and K3 (K1 + BM25 top-3) are evaluated.
The 50-item question check happens after this session and before any K score is read; if more than 10% are wrong the K results are not reported."""
from nb import BOOTSTRAP, CACHE, DATA_DS, SRC, USER, UTILS_DS, WHEELS, code, md, write_kernel

SETS_DS = f"{USER}/llm-lab-v2-train-sets"
write_kernel("v2-g13-f3-k", "v2 G13 F3 K", [
    md("# G-13: F3 seed 44 and the K track (T4 x2, internet OFF, hard stop 5.4 h)\n\nGPU 0: F3 GRPO seed 44, the same settings as seeds 42 and 43. "
       "GPU 1: 4B-written regulation questions, then K0 (base, closed book), K2 (base + BM25), K1 (continued pre-training on the regulation "
       "text), K3 (K1 + BM25). Dev-style evaluation only; the questions are hand-checked before any K score is read."),
    code(BOOTSTRAP),
    code('''
from lab2.setup_env import setup
ENV = setup(need_models=["2B", "4B"])
import hashlib
from lab2 import fin, vllm_env
from lab2.session import run_queues
W = "/kaggle/working"; OUT = f"{W}/gen"; R = f"{W}/req"; KQ = f"{W}/kq"; os.makedirs(R, exist_ok=True)
DATA = os.path.dirname(glob.glob("/kaggle/input/**/fin_train.jsonl", recursive=True)[0])
VI = vllm_env.install(); print(VI)
M = ENV["models"]["2B"]["path"]; M4 = ENV["models"]["4B"]["path"]; PARENT = "Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
SUM = {"experiment_id": "v2_g13_f3_k", "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}, "vllm_install": VI}
L = lambda p: [json.loads(x) for x in open(p, encoding="utf-8")]
FQ = f"{R}/fdev.jsonl"
with open(FQ, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": fin.fin_messages(t)}) + "\\n" for t in L(f"{DATA}/fin_dev.jsonl"))
# ---- GPU 0: F3 seed 44, identical to build_grpo.py
HP = {"lr": 2e-5, "batch": 2, "accum": 8, "max_completion_length": 512, "temperature": 1.0, "top_p": 1.0, "logging_steps": 1, "save_steps": 50, "num_generations": 8, "max_steps": 150}
exp = "v2_f3_seed44"; out, merged = f"{W}/{exp}", f"/tmp/merged/{exp}"
f3 = {"experiment_id": exp, "output_dir": out, "model_dir": M, "parent_checkpoint": PARENT, "init_adapter": None, "domain": "fin", "method": "grpo",
      "train_file": f"{DATA}/fin_train.jsonl", "train_sha256": sha(f"{DATA}/fin_train.jsonl"), "seed": 44, "max_hours": 4.5, "guard_step": 15, "hp": HP}
q0 = [{"name": f"train_{exp}", "module": "lab2.train", "env": "main", "cfg": f3},
      {"name": f"merge_{exp}", "module": "lab2.merge", "env": "main", "argv": [M, f"{out}/checkpoint-final", merged]},
      {"name": f"dev_{exp}", "module": "lab2.gen_job", "env": "vllm", "deadline_cfg": True, "timeout_min": 40,
       "cfg": {"engine": "vllm", "model": merged, "adapter": None, "out": OUT, "delete_model_after": True,
               "jobs": [{"name": f"fdev_{exp}", "req_file": FQ, "think": False, "n": 4, "greedy": False},
                        {"name": f"fdev_greedy_{exp}", "req_file": FQ, "think": False, "n": 1, "greedy": True}]}}]
# ---- GPU 1: K track
K1T = f"{R}/k1_text.jsonl"
with open(K1T, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": p["id"], "text": p["title"] + "\\n" + p["text"]}) + "\\n" for p in L(f"{DATA}/reg_passages.jsonl"))
k1 = "v2_k1_seed42"; k1out, k1m = f"{W}/{k1}", f"/tmp/merged/{k1}"
k1cfg = {"experiment_id": k1, "output_dir": k1out, "model_dir": M, "parent_checkpoint": PARENT, "init_adapter": None, "train_file": K1T, "train_sha256": sha(K1T),
         "seed": 42, "max_hours": 1.5, "guard_step": 20, "hp": {"lr": 2e-4, "batch": 1, "accum": 8, "epochs": 3, "max_len": 1024, "warmup_ratio": 0.05}}
kjobs = lambda a, b: [{"name": f"k_{a}", "req_file": f"{KQ}/k_closed.jsonl", "think": False, "n": 4, "greedy": False},
                      {"name": f"k_greedy_{a}", "req_file": f"{KQ}/k_closed.jsonl", "think": False, "n": 1, "greedy": True},
                      {"name": f"k_{b}", "req_file": f"{KQ}/k_rag.jsonl", "think": False, "n": 4, "greedy": False},
                      {"name": f"k_greedy_{b}", "req_file": f"{KQ}/k_rag.jsonl", "think": False, "n": 1, "greedy": True}]
q1 = [{"name": "kq_questions", "module": "lab2.kq", "env": "vllm", "deadline_cfg": True, "timeout_min": 75,
       "cfg": {"model": M4, "passages": f"{DATA}/reg_passages.jsonl", "out": KQ, "seed": 1234, "per_passage": 2, "rag_k": 3}},
      {"name": "eval_k0_k2", "module": "lab2.gen_job", "env": "vllm", "deadline_cfg": True, "timeout_min": 30,
       "cfg": {"engine": "vllm", "model": M, "adapter": None, "out": OUT, "jobs": kjobs("k0", "k2")}},
      {"name": f"train_{k1}", "module": "lab2.sft", "env": "main", "cfg": k1cfg},
      {"name": f"merge_{k1}", "module": "lab2.merge", "env": "main", "argv": [M, f"{k1out}/checkpoint-final", k1m]},
      {"name": "eval_k1_k3", "module": "lab2.gen_job", "env": "vllm", "deadline_cfg": True, "timeout_min": 30,
       "cfg": {"engine": "vllm", "model": k1m, "adapter": None, "out": OUT, "delete_model_after": True, "jobs": kjobs("k1", "k3")}}]
QUEUES = {0: q0, 1: q1}
os.makedirs("/tmp/merged", exist_ok=True)
json.dump({g: [s["name"] for s in q] for g, q in QUEUES.items()}, open(f"{W}/queues.json", "w"), indent=1)
run_queues(QUEUES, W, SUM, T0, deadline=T0 + 5.0 * 3600, hard=T0 + 5.4 * 3600)
for f in sorted(glob.glob(f"{W}/v2_*/experiment_meta.json")):
    m = json.load(open(f)); print(m["experiment_id"], {k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in ("steps", "optimizer_updates", "nonfinite_grad_logs", "train_hours", "seconds_per_step", "peak_vram_gb", "stopped_by_guard")})
if os.path.exists(f"{KQ}/kq_info.json"): print(json.load(open(f"{KQ}/kq_info.json")))
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS, SETS_DS), kernels=(CACHE, WHEELS, f"{SRC}/v2-g03-imitation"))
