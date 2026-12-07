"""Phase 0 notebooks: v2-startup-cache (CPU, internet on, builds wheels + weights) and v2-hello (CPU, internet off)."""
from nb import BOOTSTRAP, CACHE, code, md, write_kernel

write_kernel("v2-startup-cache", "v2 Startup Cache", [
    md("""
# v2 startup cache (CPU, internet ON, no GPU hours)

Built once (PLAN section 7a). Output is mounted by every later notebook through `kernel_sources`, so GPU sessions can run with internet off.

- `wheels/`: the packages the Kaggle image lacks, at the v1 pins. BM25 is written in plain Python, so nothing is added.
- `models/2B`, `models/4B`: Qwen3.5 weights at pinned revisions, with a text-only load check.
- `CACHE_MANIFEST.json`: versions, file sizes and SHA-256.

No candidate code runs in this notebook.
"""),
    code('''
import hashlib, importlib.metadata as md, json, os, platform, shutil, subprocess, sys, time
T0 = time.time()
OUT = "/kaggle/working"
PINS = ["transformers==5.16.1", "trl==1.12.0", "peft==0.20.0", "accelerate==1.15.0", "bitsandbytes==0.50.2",
        "datasets==5.0.1", "pydantic==2.13.5", "pyyaml==6.0.3", "psutil==7.2.2", "tqdm==4.70.0"]
NEVER = ("torch", "nvidia-", "triton", "torchvision", "torchaudio")
MODELS = {"2B": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
          "4B": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")}
print(sys.version, platform.platform())
for p in ("torch", "transformers", "peft", "trl", "accelerate", "datasets", "bitsandbytes", "numpy", "vllm"):
    try: print(f"{p:14s}", md.version(p))
    except md.PackageNotFoundError: print(f"{p:14s} --")
'''),
    md("## 1. Wheels: only what the image lacks"),
    code('''
def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True); return r.returncode, r.stdout, r.stderr
rc, _, err = sh([sys.executable, "-m", "pip", "install", "--dry-run", "--quiet", "--report", "/tmp/report.json", *PINS])
assert rc == 0, err[-2000:]
todo = sorted((i["metadata"]["name"], i["metadata"]["version"]) for i in json.load(open("/tmp/report.json"))["install"])
print(todo)
# The image drifts (v1: transformers 5.16.1 / peft 0.20.0; 2026-12-01: 5.20.2 / 0.21.2), so cache EVERY pin, not only
# what differs today. The CPU and GPU images may also differ.
norm = lambda n: n.lower().replace("_", "-")
pins = {norm(p.split("==")[0]): p.split("==")[1] for p in PINS}
pins.update({norm(n): v for n, v in todo})
todo = sorted(pins.items())
bad = [n for n, _ in todo if n.lower().startswith(NEVER)]
assert not bad, f"pip wants to replace image packages {bad}"
W = f"{OUT}/wheels"; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
for n, v in todo:
    rc, _, err = sh([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:", "-d", W, f"{n}=={v}"])
    assert rc == 0, (n, v, err[-500:])
print(sorted(os.listdir(W)))
# Install them here too, so the load check below tests the stack later notebooks use.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], capture_output=True)
rc, _, err = sh([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *[f"{W}/{f}" for f in sorted(os.listdir(W))]])
assert rc == 0, err[-1500:]
rc, o, _ = sh([sys.executable, "-m", "pip", "check"])
ours = [l for l in o.splitlines() if any(l.lower().startswith(n + " ") for n in pins)]
print("pip check, lines about pinned packages:", ours)
'''),
    md("## 2. Weights at pinned revisions"),
    code('''
from huggingface_hub import snapshot_download
for k, (repo, rev) in MODELS.items():
    t = time.time()
    snapshot_download(repo, revision=rev, local_dir=f"{OUT}/models/{k}", ignore_patterns=["*.md", ".gitattributes"])
    shutil.rmtree(f"{OUT}/models/{k}/.cache", ignore_errors=True)
    print(k, round(time.time() - t, 1), "s", sorted(os.listdir(f"{OUT}/models/{k}")))
print(shutil.disk_usage(OUT))
'''),
    md("## 3. Manifest"),
    code('''
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
man = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": sys.version, "torch": md.version("torch"),
       "wheel_pins": todo, "wheels": {f: sha(f"{W}/{f}") for f in sorted(os.listdir(W))}, "models": {}}
for k, (repo, rev) in MODELS.items():
    d = f"{OUT}/models/{k}"
    fs = sorted(f for f in os.listdir(d) if os.path.isfile(f"{d}/{f}"))
    man["models"][k] = {"repo": repo, "revision": rev, "files": {f: os.path.getsize(f"{d}/{f}") for f in fs},
                        "sha256": {f: sha(f"{d}/{f}") for f in fs}}
json.dump(man, open(f"{OUT}/CACHE_MANIFEST.json", "w"), indent=1)
print(json.dumps({k: v["files"] for k, v in man["models"].items()}, indent=1))
'''),
    md("## 4. Text-only load check, offline, from the saved files"),
    code('''
check = r"""
import gc, json, os, sys, time
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers, peft, trl, accelerate
from trl import SFTTrainer, GRPOTrainer, DPOTrainer
print("stack", transformers.__version__, peft.__version__, trl.__version__, accelerate.__version__)
assert (transformers.__version__, peft.__version__, trl.__version__) == ("5.16.1", "0.20.0", "1.12.0")
for k in ("2B", "4B"):
    d = f"/kaggle/working/models/{k}"; t = time.time()
    tok = AutoTokenizer.from_pretrained(d, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, local_files_only=True)
    print(k, type(m).__name__, "params", sum(p.numel() for p in m.parameters()), "load", round(time.time() - t, 1), "s", "vocab", m.config.vocab_size, len(tok))
    msg = [{"role": "user", "content": "What is 2+3? Answer with the number only."}]
    for think in (False, True):
        s = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=think)
        print("  thinking", think, repr(s[-60:]))
    s = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(s, return_tensors="pt", add_special_tokens=False)
    o = m.generate(**ids, max_new_tokens=8, do_sample=False)
    print("  answer", repr(tok.decode(o[0, ids.input_ids.shape[1]:])))
    del m; gc.collect()
"""
rc, out, err = sh([sys.executable, "-c", check]); print(out); print(err[-3000:] if rc else "")
assert rc == 0
print("total", round((time.time() - T0) / 60, 1), "min")
'''),
], gpu=False, internet=True, datasets=())

write_kernel("v2-hello", "v2 Hello", [
    md("# v2 hello (CPU, internet OFF)\n\nPhase 0 done conditions: library imports, wheels install offline, verifier checks pass, 2B loads from the cache, generation helper runs."),
    code(BOOTSTRAP),
    code('''
from lab2.setup_env import setup
ENV = setup(need_models=["2B"])
'''),
    code('''
import torch
from lab2.generate import code_messages, extract_code, generate, load_model
from lab2.verifier import Verifier
from lab2.codec import encode
t = time.time()
model, tok = load_model(ENV["models"]["2B"]["path"], dtype="bfloat16", device="cpu")
ENV["timings"]["load_2B_cpu"] = round(time.time() - t, 1)
ENV["timings"]["start_to_loaded"] = round(time.time() - T0, 1)
print("2B loaded, checks passed:", ENV["timings"])
'''),
    code('''
TASKS = [
 {"id": "a", "prompt": "Write a Python function add(a, b) that returns the sum.", "entry_point": "add",
  "calls": [{"args": encode([1, 2])}, {"args": encode([-1, 1])}], "expected": [3, 0], "n_visible": 1},
 {"id": "b", "prompt": "Write a Python function rev(s) that returns the string s reversed.", "entry_point": "rev",
  "calls": [{"args": encode(["abc"])}], "expected": ["cba"], "n_visible": 1}]
reqs = [{"id": t["id"], "messages": code_messages(t)} for t in TASKS]
by = {t["id"]: t for t in TASKS}
RES = {}
for mode in ("padded", "equal_length"):
    rows, stats = generate(model, tok, reqs, enable_thinking=False, greedy=True, max_new_tokens=96, batch_mode=mode)
    v = Verifier().verify_many([(by[r["id"]], extract_code(r["answer"], by[r["id"]]["entry_point"])) for r in rows])
    RES[mode] = [(r["id"], x["status"], r["truncated"], r["text"][:120]) for r, x in zip(rows, v)]
    print(mode, RES[mode]); print(stats)
rows, stats = generate(model, tok, reqs[:1], enable_thinking=True, greedy=True, max_new_tokens=48)
print("thinking:", rows[0]["answer"], rows[0]["think_closed"], rows[0]["truncated"], repr(rows[0]["text"][:150]))
assert rows[0]["answer"] is None or rows[0]["think_closed"]
json.dump({"env": {k: ENV[k] for k in ("versions", "timings", "models", "checks")}, "gen": RES, "thinking_stats": stats},
          open("/kaggle/working/summary.json", "w"), indent=1)
print("OK")
'''),
], gpu=False, internet=False, kernels=(CACHE,))
