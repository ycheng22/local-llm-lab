"""G-00b: second vLLM attempt inside the 30-minute allowance (5.6 min used in G-00), fp16 gradient diagnostic, weight prefetch timing."""
from nb import BOOTSTRAP, CACHE, DATA_DS, USER, UTILS_DS, code, md, write_kernel

write_kernel("v2-g00b-smoke", "v2 G00b Smoke", [
    md("""
# G-00b smoke (T4 x2, internet OFF, 45 min at most, inside the 2.0 h planned for G-00)

GPU 1: vLLM spike, second attempt. The first one failed while linking (`-lcuda` not found), after 5.6 of 30 minutes. This one gets at most 24.
GPU 0: which batch layouts give non-finite gradients in fp16. Only dev and train data; no optimizer step; no model comparison.
"""),
    code(BOOTSTRAP),
    code('''
from lab2.setup_env import setup, prefetch
ENV = setup(need_models=["2B", "4B"])
import subprocess
W = "/kaggle/working"
DATA = os.path.dirname(glob.glob("/kaggle/input/**/code_train.jsonl", recursive=True)[0])
SUM = {"experiment_id": "v2_g00b_smoke", "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}}
def save(): json.dump(SUM, open(f"{W}/summary.json", "w"), indent=1)
save(); HARD_END = T0 + 43 * 60
def env_for(gpu): return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": "/tmp/_pkg"}
os.makedirs(f"{W}/diag", exist_ok=True)
json.dump({"out": f"{W}/diag", "m2b": ENV["models"]["2B"]["path"], "train_file": f"{DATA}/code_train.jsonl"}, open(f"{W}/diag/run_config.json", "w"))
diag = subprocess.Popen([sys.executable, "-m", "lab2.diag_grad", f"{W}/diag/run_config.json"], stdout=open(f"{W}/diag/log.txt", "w"), stderr=subprocess.STDOUT, env=env_for(0))
'''),
    md("## vLLM, second attempt"),
    code('''
t = time.time(); LIM = min(t + 24 * 60, HARD_END); V = SUM["vllm"] = {"ok": False}
left = lambda: max(5, LIM - time.time())
try:
    wh = os.path.dirname(glob.glob("/kaggle/input/**/vllm_wheels/vllm-*.whl", recursive=True)[0])
    V["wheel_prefetch"] = prefetch(glob.glob(wh + "/*.whl"))
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "/tmp/vllm_env"], check=True, timeout=left())
    py = "/tmp/vllm_env/bin/python"
    site = subprocess.run([py, "-c", "import site; print(site.getsitepackages()[0])"], capture_output=True, text=True).stdout.strip()
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile", "--target", site, *glob.glob(wh + "/*.whl")], capture_output=True, text=True, timeout=left())
    V["install_s"] = round(time.time() - t); print("install rc", r.returncode, r.stderr[-500:])
    so = subprocess.run("ldconfig -p | grep 'libcuda.so.1 ' | awk '{print $NF}'; ls /usr/local/nvidia/lib64/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1 2>/dev/null", shell=True, capture_output=True, text=True).stdout.split()
    V["libcuda"] = so; print("libcuda candidates", so)
    os.makedirs("/tmp/cudalink", exist_ok=True)
    if so and not os.path.exists("/tmp/cudalink/libcuda.so"): os.symlink(so[0], "/tmp/cudalink/libcuda.so")
    open("/tmp/vllm_test.py", "w").write("""
import gc, json, sys, time
from vllm import LLM, SamplingParams
if __name__ == "__main__":
    out, dev_file, m2b, m4b = sys.argv[1:5]
    dev = [json.loads(l) for l in open(dev_file, encoding="utf-8")]
    sys.path.insert(0, "/tmp/_pkg")
    SYS = sys.argv[5]
    for tag, path, jobs in (("2b", m2b, [("nothink", False, 8, 24, 512), ("think", True, 2, 16, 2048)]), ("4b", m4b, [("nothink", False, 4, 16, 512), ("think", True, 1, 16, 2048)])):
        t = time.time()
        llm = LLM(model=path, dtype="half", max_model_len=4096, gpu_memory_utilization=0.85, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0})
        load = time.time() - t; tok = llm.get_tokenizer()
        for name, think, n, k, cap in jobs:
            ds = dev[50:50 + k]
            ps = [tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": d["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=think) for d in ds]
            t = time.time(); o = llm.generate(ps, SamplingParams(n=n, temperature=0.7, top_p=0.9, max_tokens=cap, seed=1234)); dt = time.time() - t
            cs = [(d["id"], c.text, len(c.token_ids)) for d, x in zip(ds, o) for c in x.outputs]
            json.dump({"load_s": load, "gen_s": dt, "think": think, "rows": cs, "s_per_sample": dt / len(cs), "tok_per_s": sum(c[2] for c in cs) / dt, "cap": cap}, open(f"{out}/vllm_{tag}_{name}.json", "w"))
            print("DONE", tag, name, dt / len(cs), flush=True)
        del llm; gc.collect()
        import torch; torch.cuda.empty_cache()
""")
    from lab2.generate import SYSTEM_PROMPT
    env = {k: v for k, v in env_for(1).items() if k not in ("PYTHONPATH",)}
    env["LIBRARY_PATH"] = "/tmp/cudalink:" + env.get("LIBRARY_PATH", ""); env["LDFLAGS"] = "-L/tmp/cudalink " + env.get("LDFLAGS", "")
    p = subprocess.Popen([py, "/tmp/vllm_test.py", W, f"{DATA}/code_dev.jsonl", ENV["models"]["2B"]["path"], ENV["models"]["4B"]["path"], SYSTEM_PROMPT], stdout=open(f"{W}/vllm_log.txt", "w"), stderr=subprocess.STDOUT, env=env)
    while p.poll() is None and time.time() < LIM:
        time.sleep(30)
        print(f"[{(time.time() - T0) / 60:5.1f} min]", [l.rstrip()[-160:] for l in open(f"{W}/vllm_log.txt", errors="ignore").read().replace(chr(13), chr(10)).split(chr(10)) if l.strip()][-1:], flush=True)
    if p.poll() is None: p.kill(); V["killed_at_limit"] = True
    V["rc"] = p.wait()
except Exception as e:
    V["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
from lab2.generate import final_answer, extract_code
from lab2.verifier import Verifier
by = {x["id"]: x for x in (json.loads(l) for l in open(f"{DATA}/code_dev.jsonl", encoding="utf-8"))}; ver = Verifier(workers=4)
for f in sorted(glob.glob(f"{W}/vllm_*b_*.json")):
    x = json.load(open(f)); tag = os.path.basename(f)[5:-5]
    res = ver.verify_many([(by[i], extract_code(final_answer(s, enable_thinking=x["think"])[0], by[i]["entry_point"])) for i, s, n in x["rows"]])
    V[tag] = {**{k: x[k] for k in ("load_s", "gen_s", "s_per_sample", "tok_per_s")}, "samples": len(res), "mean_tokens": sum(r[2] for r in x["rows"]) / len(res), "pass_rate_smoke": sum(r["passed"] for r in res) / len(res), "at_cap": sum(r[2] >= x["cap"] for r in x["rows"]) / len(res)}
    V["ok"] = True
if not V["ok"]: V["log_tail"] = open(f"{W}/vllm_log.txt", errors="ignore").read()[-6000:] if os.path.exists(f"{W}/vllm_log.txt") else None
V["minutes"] = round((time.time() - t) / 60, 1); save(); print(json.dumps(V, indent=1)[:6000])
'''),
    md("## Collect"),
    code('''
while diag.poll() is None and time.time() < HARD_END: time.sleep(15)
if diag.poll() is None: diag.kill()
SUM["diag_rc"] = diag.wait()
f = f"{W}/diag/diag_grad.json"
SUM["diag"] = json.load(open(f)) if os.path.exists(f) else {"error": open(f"{W}/diag/log.txt", errors="ignore").read()[-2000:]}
SUM["session_hours"] = round((time.time() - T0) / 3600, 3); save(); print(json.dumps(SUM["diag"])[:6000])
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS), kernels=(CACHE, f"{USER}/v2-vllm-wheels"))
