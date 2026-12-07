"""G-00 smoke (T4x2, internet off). GPU 0: parity + throughput. GPU 1: GRPO G=8 timing, OPD, then the vLLM spike."""
from nb import BOOTSTRAP, CACHE, DATA_DS, USER, UTILS_DS, code, md, write_kernel

write_kernel("v2-g00-smoke", "v2 G00 Smoke", [
    md("""
# G-00 smoke (T4 x2, internet OFF, planned 2.0 h)

Decides G0 (verifier + batching parity), G2 (on-policy distillation in fp16) and G5 (GRPO G=8 timing). No result here is a model comparison;
only dev and train data are used, never the frozen tests. The vLLM spike is limited to 30 minutes.
"""),
    code(BOOTSTRAP),
    code('''
from lab2.setup_env import setup
ENV = setup(need_models=["2B", "4B"])
import subprocess, shutil
W = "/kaggle/working"; EXP = "v2_g00_smoke"
DATA = os.path.dirname(glob.glob("/kaggle/input/**/code_train.jsonl", recursive=True)[0])
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
SUM = {"experiment_id": EXP, "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks")}}
def save(): json.dump(SUM, open(f"{W}/summary.json", "w"), indent=1)
save(); HARD_END = T0 + 115 * 60            # stop everything before the 2 h plan is used up
'''),
    md("## Run both GPUs"),
    code('''
base = {"model_dir": ENV["models"]["2B"]["path"], "parent_checkpoint": "Qwen/Qwen3.5-2B@15852e8c", "domain": "code", "seed": 42,
        "train_file": f"{DATA}/code_train.jsonl", "max_hours": 0.5, "guard_step": 3}
hp = {"lr": 2e-5, "batch": 2, "accum": 8, "max_completion_length": 512, "temperature": 1.0, "top_p": 1.0, "logging_steps": 1, "save_steps": 1000}
JOBS = [("grpo_g8", {**base, "method": "grpo", "hp": {**hp, "num_generations": 8, "max_steps": 10}}),
        ("opd_fp16_teacher", {**base, "method": "opd", "hp": {**hp, "beta": 1.0, "max_steps": 10}, "teacher_dir": ENV["models"]["4B"]["path"], "teacher_4bit": False}),
        ("opd_4bit_teacher", {**base, "method": "opd", "hp": {**hp, "beta": 1.0, "max_steps": 10}, "teacher_dir": ENV["models"]["4B"]["path"], "teacher_4bit": True})]
def env_for(gpu): return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": "/tmp/_pkg"}
def start(name, mod, cfg, gpu):
    d = f"{W}/{name}"; os.makedirs(d, exist_ok=True); json.dump(cfg, open(f"{d}/run_config.json", "w"), indent=1)
    return subprocess.Popen([sys.executable, "-m", mod, f"{d}/run_config.json"], stdout=open(f"{d}/log.txt", "w"), stderr=subprocess.STDOUT, env=env_for(gpu))
def tail(name, n=1):
    try: return [l.rstrip()[:240] for l in open(f"{W}/{name}/log.txt", errors="ignore") if l.startswith(("[", "{", "parity", "2b", "4b"))][-n:]
    except FileNotFoundError: return []
inf = start("infer", "lab2.smoke_infer", {"out": f"{W}/infer", "dev_file": f"{DATA}/code_dev.jsonl", "m2b": ENV["models"]["2B"]["path"], "m4b": ENV["models"]["4B"]["path"]}, 0)
SUM["gpu1"] = {}
def outcome(name, rc):
    m = f"{W}/{name}/experiment_meta.json"
    if os.path.exists(m):
        x = json.load(open(m)); r = {k: x[k] for k in ("steps", "seconds_per_step", "peak_vram_gb", "peak_ram_gb", "nonfinite_loss_logs", "nonfinite_params", "stopped_by_guard")}
        h = json.load(open(f"{W}/{name}/log_history.json")); r["log"] = [{k: e[k] for k in ("step", "loss", "reward", "entropy", "frac_reward_zero_std", "grad_norm") if k in e} for e in h if "loss" in e]
        return {"rc": rc, **r}
    return {"rc": rc, "error": open(f"{W}/{name}/log.txt", errors="ignore").read()[-1500:]}
for name, cfg in JOBS:
    if name == "opd_4bit_teacher" and SUM["gpu1"]["opd_fp16_teacher"]["rc"] == 0: continue
    p = start(name, "lab2.train", {**cfg, "experiment_id": f"{EXP}_{name}", "output_dir": f"{W}/{name}"}, 1); t = time.time()
    while p.poll() is None:
        time.sleep(60); print(f"[{(time.time() - T0) / 60:5.1f} min]", name, *tail(name), "| infer:", *tail("infer"), flush=True)
        if time.time() - t > 35 * 60 or time.time() > HARD_END: p.kill(); print("killed", name)
    SUM["gpu1"][name] = {**outcome(name, p.wait()), "minutes": round((time.time() - t) / 60, 1)}; save()
    print(name, json.dumps(SUM["gpu1"][name])[:1500])
    shutil.rmtree(f"{W}/{name}/checkpoint-final", ignore_errors=True)
'''),
    md("## vLLM spike (GPU 1, separate venv, 30 minutes at most)"),
    code('''
SUM["vllm"] = {"ok": False}; t = time.time(); LIM = min(t + 30 * 60, HARD_END)
left = lambda: max(5, LIM - time.time())
try:
    wh = os.path.dirname(glob.glob("/kaggle/input/**/vllm_wheels/vllm-*.whl", recursive=True)[0])
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "/tmp/vllm_env"], check=True, timeout=left())
    py = "/tmp/vllm_env/bin/python"
    site = subprocess.run([py, "-c", "import site; print(site.getsitepackages()[0])"], capture_output=True, text=True).stdout.strip()
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", site, *glob.glob(wh + "/*.whl")], capture_output=True, text=True, timeout=left())
    SUM["vllm"]["install_s"] = round(time.time() - t); print("install rc", r.returncode, r.stderr[-800:])
    open("/tmp/vllm_test.py", "w").write("""
import json, sys, time
from vllm import LLM, SamplingParams
if __name__ == "__main__":
    dev = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")][50:74]
    t = time.time()
    llm = LLM(model=sys.argv[1], dtype="half", max_model_len=4096, gpu_memory_utilization=0.85, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0})
    load = time.time() - t
    tok = llm.get_tokenizer()
    ps = [tok.apply_chat_template([{"role": "user", "content": d["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for d in dev]
    t = time.time(); o = llm.generate(ps, SamplingParams(n=8, temperature=0.7, top_p=0.9, max_tokens=512, seed=1234)); dt = time.time() - t
    n = sum(len(c.token_ids) for x in o for c in x.outputs)
    print("RESULT " + json.dumps({"load_s": load, "gen_s": dt, "samples": 8 * len(ps), "s_per_sample": dt / (8 * len(ps)), "tok_per_s": n / dt, "sample": o[0].outputs[0].text[:200]}))
""")
    env = {k: v for k, v in env_for(1).items() if k != "PYTHONPATH"}; env["VLLM_USE_V1"] = "1"
    r = subprocess.run([py, "/tmp/vllm_test.py", ENV["models"]["2B"]["path"], f"{DATA}/code_dev.jsonl"], capture_output=True, text=True, env=env, timeout=left())
    res = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    if res: SUM["vllm"].update(ok=True, **json.loads(res[-1][7:]))
    else: SUM["vllm"]["error"] = (r.stdout[-800:] + "\\n" + r.stderr[-2500:])
except Exception as e:
    SUM["vllm"]["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
SUM["vllm"]["minutes"] = round((time.time() - t) / 60, 1); save(); print(json.dumps(SUM["vllm"], indent=1))
'''),
    md("## Collect"),
    code('''
while inf.poll() is None and time.time() < HARD_END:
    time.sleep(60); print(f"[{(time.time() - T0) / 60:5.1f} min] infer", *tail("infer"), flush=True)
if inf.poll() is None: inf.kill(); print("infer killed at the time limit")
f = f"{W}/infer/smoke_infer.json"
SUM["infer"] = json.load(open(f)) if os.path.exists(f) else {"error": open(f"{W}/infer/log.txt", errors="ignore").read()[-2000:]}
SUM["infer_rc"] = inf.wait()
SUM["session_hours"] = round((time.time() - T0) / 3600, 3); save()
print(json.dumps({k: v for k, v in SUM.items() if k not in ("env",)}, indent=1)[:12000])
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS), kernels=(CACHE, f"{USER}/v2-vllm-wheels"))
