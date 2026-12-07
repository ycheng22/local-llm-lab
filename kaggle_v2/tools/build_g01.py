"""G-01 baselines on dev (B0-B3, F0) plus the vLLM acceptance check. Generation only; scoring runs on CPU (build_score.py)."""
from nb import BOOTSTRAP, CACHE, DATA_DS, USER, UTILS_DS, code, md, write_kernel

write_kernel("v2-g01-baselines", "v2 G01 Baselines", [
    md("""
# G-01 baselines on dev (T4 x2, internet OFF, planned 4.0 h, hard stop 3.7 h)

B0/B1 = 2B non-thinking/thinking, B2/B3 = 4B, F0 = 2B and 4B on FinQA dev. Dev data only. The 2B code jobs also run with Hugging Face
`generate`, to accept or reject vLLM by the rule in PLAN section 12, written before this run.
"""),
    code(BOOTSTRAP),
    code('''
from lab2.setup_env import setup
ENV = setup(need_models=["2B", "4B"])
import subprocess, hashlib
from lab2 import vllm_env, fin
from lab2.generate import code_messages
W = "/kaggle/working"; OUT = f"{W}/gen"; R = f"{W}/req"; os.makedirs(R, exist_ok=True)
DATA = os.path.dirname(glob.glob("/kaggle/input/**/code_train.jsonl", recursive=True)[0])
VI = vllm_env.install(); print(VI)
SUM = {"experiment_id": "v2_g01_baselines", "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}, "vllm_install": VI}
def save(): json.dump(SUM, open(f"{W}/summary.json", "w"), indent=1)
save(); DEADLINE = T0 + 3.5 * 3600; HARD = T0 + 3.7 * 3600
L = lambda p: [json.loads(x) for x in open(f"{DATA}/{p}", encoding="utf-8")]
dev, fdev = L("code_dev.jsonl"), L("fin_dev.jsonl")
key = lambda t: hashlib.sha256(t["id"].encode()).hexdigest()
sub120 = sorted(dev, key=key)[:120]                        # fixed subset for thinking runs
def req(name, rows, f):
    p = f"{R}/{name}.jsonl"
    with open(p, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": f(t)}) + "\\n" for t in rows)
    return p
Q = {"dev": req("dev", dev, code_messages), "dev120": req("dev120", sub120, code_messages), "fdev": req("fdev", fdev, fin.fin_messages)}
def job(name, q, think, n, greedy=False, max_rows=64): return {"name": name, "req_file": Q[q], "think": think, "n": n, "greedy": greedy, "max_rows": max_rows}
M = {k: v["path"] for k, v in ENV["models"].items()}
QUEUES = {
  0: [("hf_2b", {"engine": "hf", "model": M["2B"], "jobs": [job("hf_2b_nothink", "dev", False, 8), job("hf_2b_think", "dev120", True, 2, max_rows=16)]}),
      ("vllm_4b_a", {"engine": "vllm", "model": M["4B"], "jobs": [job("vllm_4b_nothink", "dev", False, 8), job("vllm_4b_fin", "fdev", False, 4), job("vllm_4b_fin_greedy", "fdev", False, 1, True)]})],
  1: [("vllm_2b", {"engine": "vllm", "model": M["2B"], "jobs": [job("vllm_2b_nothink", "dev", False, 8), job("vllm_2b_think", "dev120", True, 4), job("vllm_2b_fin", "fdev", False, 4), job("vllm_2b_fin_greedy", "fdev", False, 1, True)]}),
      ("vllm_4b_b", {"engine": "vllm", "model": M["4B"], "jobs": [job("vllm_4b_think", "dev120", True, 4)]})]}
def launch(gpu, name, cfg):
    cfg = {**cfg, "out": OUT, "deadline": DEADLINE}; json.dump(cfg, open(f"{W}/{name}.config.json", "w"), indent=1)
    py, env = (vllm_env.PY, vllm_env.env(gpu)) if cfg["engine"] == "vllm" else (sys.executable, {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": "/tmp/_pkg"})
    return subprocess.Popen([py, "-m", "lab2.gen_job", f"{W}/{name}.config.json"], stdout=open(f"{W}/{name}.log", "w"), stderr=subprocess.STDOUT, env=env, cwd="/tmp")
run = {g: None for g in QUEUES}; SUM["processes"] = {}; n = 0
def vram(): return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
SUM["peak_vram_mb_nvidia_smi"] = [0, 0]
import psutil; SUM["peak_ram_gb_system"] = 0
while any(QUEUES[g] or run[g] for g in QUEUES):
    for g in QUEUES:
        if run[g]:
            name, p, t = run[g]
            if p.poll() is None and time.time() > HARD: p.kill(); p.wait(); print("killed", name)
            if p.poll() is not None:
                SUM["processes"][name] = {"rc": p.returncode, "minutes": round((time.time() - t) / 60, 1), "tail": open(f"{W}/{name}.log", errors="ignore").read()[-1500:] if p.returncode else ""}
                save(); run[g] = None; print("finished", name, SUM["processes"][name], flush=True)
        if run[g] is None and QUEUES[g] and time.time() < DEADLINE:
            name, cfg = QUEUES[g].pop(0); run[g] = (name, launch(g, name, cfg), time.time()); print("started", name, "on GPU", g, flush=True)
        elif run[g] is None and QUEUES[g]: print("skipped for time:", [x[0] for x in QUEUES[g]]); SUM["skipped"] = [x[0] for x in QUEUES[g]]; QUEUES[g].clear()
    time.sleep(10); n += 1
    SUM["peak_vram_mb_nvidia_smi"] = [max(a, int(b)) for a, b in zip(SUM["peak_vram_mb_nvidia_smi"], vram())]
    SUM["peak_ram_gb_system"] = max(SUM["peak_ram_gb_system"], round(psutil.virtual_memory().used / 2**30, 2))
    if n % 18 == 0:
        for g in run:
            if run[g]: print(f"[{(time.time() - T0) / 60:5.1f} min] GPU{g} {run[g][0]}:", [l.rstrip()[-200:] for l in open(f"{W}/{run[g][0]}.log", errors="ignore") if l.startswith("[job")][-1:], flush=True)
vllm_env.save_kernel_cache()
SUM["session_hours"] = round((time.time() - T0) / 3600, 3); save()
for f in sorted(glob.glob(f"{OUT}/*.stats.json")):
    s = json.load(open(f)); print(os.path.basename(f), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k in ("n_rows", "seconds_per_sample", "mean_tokens", "tokens_per_s", "truncated_rate", "loop_rate", "think_unclosed_rate", "load_s")}, "unfinished", len(s["unfinished"]))
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS), kernels=(CACHE, f"{USER}/v2-vllm-wheels"))
