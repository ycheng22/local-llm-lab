"""v2-vllm-wheels (CPU, internet on): collects wheels for the 30-minute vLLM spike in G-00. Installed into a separate venv there."""
from nb import code, md, write_kernel

write_kernel("v2-vllm-wheels", "v2 Vllm Wheels", [
    md("# v2 vLLM wheels (CPU, internet ON)\n\nDownload only, nothing is installed into the image. The spike installs these into a separate virtual environment."),
    code('''
import json, os, subprocess, sys, time
T0 = time.time()
W = "/kaggle/working/vllm_wheels"; os.makedirs(W, exist_ok=True)
r = subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--only-binary=:all:", "-d", W, "vllm"], capture_output=True, text=True, timeout=2400)
print("rc", r.returncode, r.stderr[-3000:])
fs = sorted(os.listdir(W)); tot = sum(os.path.getsize(f"{W}/{f}") for f in fs) / 1e9
print(len(fs), "files", round(tot, 2), "GB", [f for f in fs if f.lower().startswith(("vllm", "torch", "transformers", "xformers", "flashinfer"))])
json.dump({"rc": r.returncode, "files": fs, "gb": tot, "stderr": r.stderr[-3000:], "minutes": (time.time() - T0) / 60}, open("/kaggle/working/vllm_wheels.json", "w"), indent=1)
'''),
], gpu=False, internet=True, datasets=())
