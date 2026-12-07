"""GRPO sessions (R1, M1, C1, F3): python build_grpo.py <slug> "<title>" <gpu0 arm:seed> <gpu1 arm:seed>   e.g. v2-g05-r1 "v2 G05 R1" r1:42 r1:43
R1 trains on all code training prompts, M1 on prompts the base model solves 1-7 times of 8, C1 on all code prompts starting from D1 of the same seed
(the frozen G-03 winner; its adapter is merged into the model before LoRA is attached, and into the evaluated copy before the C1 adapter),
F3 on all FinQA training prompts with the binary within-1% reward."""
import sys

from nb import BOOTSTRAP, CACHE, DATA_DS, SRC, USER, UTILS_DS, WHEELS, code, md, write_kernel

slug, title, specs = sys.argv[1], sys.argv[2], [s.split(":") for s in sys.argv[3:5]]
assert len(specs) == 2 and all(a in ("r1", "m1", "c1", "f3") for a, _ in specs)
SETS_DS = f"{USER}/llm-lab-v2-train-sets"
D1_LR = "2e-4"                                   # G-03 winner, PLAN section 12
D1_SRC = {"42": "v2-g03-imitation", "43": "v2-g08-seeds", "44": "v2-g08-seeds"}
kernels = [CACHE, WHEELS, f"{SRC}/v2-g03-imitation"]       # G-03 output also carries the vLLM kernel cache
kernels += sorted({f"{SRC}/{D1_SRC[s]}" for a, s in specs if a == "c1"} - set(kernels))
write_kernel(slug, title, [
    md(f"# {title}: GRPO (T4 x2, internet OFF, hard stop {'5.4' if any(a == 'f3' for a, _ in specs) else '3.9'} h)\n\nArms {specs}. Binary reward (unit tests for code, within 1% of gold for FinQA), G=8, 150 steps, "
       "2 prompts per step. R1: all code training prompts. M1: prompts the base model solves 1-7 times of 8. C1: R1's setup starting from D1 of the same seed. "
       "F3: all FinQA training prompts. Dev evaluation with vLLM."),
    code(BOOTSTRAP),
    code(f"SPECS = {specs!r}; EXP_ID = {slug.replace('-', '_')!r}; D1_LR = {D1_LR!r}\n" + '''
from lab2.setup_env import setup
ENV = setup(need_models=["2B"])
import hashlib
from lab2 import fin, vllm_env
from lab2.generate import code_messages
from lab2.session import run_queues
W = "/kaggle/working"; OUT = f"{W}/gen"; R = f"{W}/req"; os.makedirs(R, exist_ok=True)
DATA = os.path.dirname(glob.glob("/kaggle/input/**/code_train.jsonl", recursive=True)[0])
SETS = os.path.dirname(glob.glob("/kaggle/input/**/sets_info.json", recursive=True)[0])
INFO = json.load(open(f"{SETS}/sets_info.json"))
for f, h in INFO["sha256"].items(): assert hashlib.sha256(open(f"{SETS}/{f}", "rb").read()).hexdigest() == h, f"hash of {f}"
VI = vllm_env.install(); print(VI)
M = ENV["models"]["2B"]["path"]; PARENT = "Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc"
FILES = {"r1": f"{DATA}/code_train.jsonl", "m1": f"{SETS}/m1_tasks.jsonl", "c1": f"{DATA}/code_train.jsonl", "f3": f"{DATA}/fin_train.jsonl"}
SUM = {"experiment_id": EXP_ID, "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}, "vllm_install": VI}
L = lambda p: [json.loads(x) for x in open(p, encoding="utf-8")]
dev, fdev = L(f"{DATA}/code_dev.jsonl"), L(f"{DATA}/fin_dev.jsonl"); assert len(dev) == 200
Q, FQ = f"{R}/dev.jsonl", f"{R}/fdev.jsonl"
with open(Q, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": code_messages(t)}) + "\\n" for t in dev)
with open(FQ, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": fin.fin_messages(t)}) + "\\n" for t in fdev)
def d1_adapter(seed):
    exp = f"v2_d1_lr{D1_LR}_seed{seed}"
    p = glob.glob(f"/kaggle/input/**/{exp}/checkpoint-final/adapter_model.safetensors", recursive=True); assert len(p) == 1, (exp, p)
    d = os.path.dirname(p[0]); m = json.load(open(f"{d}/experiment_meta.json")); assert m["optimizer_updates"] == 440 and m["lora_B_nonzero"] == 96, m
    return exp, d
HP = {"lr": 2e-5, "batch": 2, "accum": 8, "max_completion_length": 512, "temperature": 1.0, "top_p": 1.0, "logging_steps": 1, "save_steps": 50, "num_generations": 8, "max_steps": 150}
QUEUES = {}
for g, (a, seed) in enumerate(SPECS):
    exp = f"v2_{a}_seed{seed}"; out, merged = f"{W}/{exp}", f"/tmp/merged/{exp}"
    init, parent, steps = None, PARENT, []
    if a == "c1":
        d1, init = d1_adapter(seed); parent = f"{PARENT} + {d1}"; base = f"/tmp/merged/{d1}"
        steps.append({"name": f"merge_{d1}", "module": "lab2.merge", "env": "main", "argv": [M, init, base]})
    else:
        base = M
    cfg = {"experiment_id": exp, "output_dir": out, "model_dir": M, "parent_checkpoint": parent, "init_adapter": init, "domain": "fin" if a == "f3" else "code",
           "method": "grpo", "train_file": FILES[a], "train_sha256": hashlib.sha256(open(FILES[a], "rb").read()).hexdigest(), "seed": int(seed),
           "max_hours": 4.5 if a == "f3" else 3.1, "guard_step": 15, "hp": HP}       # F3 98.9 s/step x 150 = 4.12 h (PLAN section 12)
    jobs = ([{"name": f"fdev_{exp}", "req_file": FQ, "think": False, "n": 4, "greedy": False}, {"name": f"fdev_greedy_{exp}", "req_file": FQ, "think": False, "n": 1, "greedy": True}]
            if a == "f3" else [{"name": f"dev_{exp}", "req_file": Q, "think": False, "n": 8, "greedy": False}])
    QUEUES[g] = [{"name": f"train_{exp}", "module": "lab2.train", "env": "main", "cfg": cfg}, *steps,
                 {"name": f"merge_{exp}", "module": "lab2.merge", "env": "main", "argv": [base, f"{out}/checkpoint-final", merged]},
                 {"name": f"dev_{exp}", "module": "lab2.gen_job", "env": "vllm", "deadline_cfg": True, "timeout_min": 40,
                  "cfg": {"engine": "vllm", "model": merged, "adapter": None, "out": OUT, "delete_model_after": True, "jobs": jobs}}]
os.makedirs("/tmp/merged", exist_ok=True)
json.dump({g: [s["name"] for s in q] for g, q in QUEUES.items()}, open(f"{W}/queues.json", "w"), indent=1)
LONG = any(a == "f3" for a, _ in SPECS)
run_queues(QUEUES, W, SUM, T0, deadline=T0 + (5.0 if LONG else 3.5) * 3600, hard=T0 + (5.4 if LONG else 3.9) * 3600)
for f in sorted(glob.glob(f"{W}/v2_*/experiment_meta.json")):
    m = json.load(open(f)); print(m["experiment_id"], {k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in ("steps", "optimizer_updates", "nonfinite_grad_logs", "train_hours", "seconds_per_step", "peak_vram_gb", "stopped_by_guard")})
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS, SETS_DS), kernels=tuple(kernels))
