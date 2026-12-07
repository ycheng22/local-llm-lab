"""vLLM in its own virtual environment (PLAN 7a). Used for generation only; training stays on the pinned stack."""
import glob
import os
import subprocess
import sys
import time

from .setup_env import prefetch

ENV_DIR, PY, LINK = "/tmp/vllm_env", "/tmp/vllm_env/bin/python", "/tmp/cudalink"


def install() -> dict:
    t, info = time.time(), {}
    wheels = glob.glob("/kaggle/input/**/vllm_wheels/*.whl", recursive=True)
    info["wheel_prefetch"] = prefetch(wheels)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", ENV_DIR], check=True)
    site = subprocess.run([PY, "-c", "import site; print(site.getsitepackages()[0])"], capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile", "--target", site, *wheels],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    # The image lacks the libcuda.so development link that the kernel compiler needs.
    so = [p for p in ("/usr/local/nvidia/lib64/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1") if os.path.exists(p)]
    os.makedirs(LINK, exist_ok=True)
    if so and not os.path.lexists(f"{LINK}/libcuda.so"):
        os.symlink(so[0], f"{LINK}/libcuda.so")
    # Compiled kernels take 7.5 min to build; reuse them from an earlier session when mounted. Old source times keep ninja from rebuilding.
    tar = sorted(glob.glob("/kaggle/input/**/vllm_cache.tgz", recursive=True)) or glob.glob("/kaggle/input/**/flashinfer_cache.tgz", recursive=True)
    if tar:
        subprocess.run(["tar", "xzf", tar[0], "-C", os.path.expanduser("~")], check=True)
        subprocess.run(f"find {site}/flashinfer -exec touch -h -d 2020-01-01 {{}} +", shell=True)
    info.update(kernel_cache=bool(tar), libcuda=so, seconds=round(time.time() - t, 1))
    return info


def env(gpu: int) -> dict:
    e = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": "/tmp/_pkg", "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_NO_USAGE_STATS": "1", "CUDA_CACHE_MAXSIZE": "4294967296"}
    e["LIBRARY_PATH"] = f"{LINK}:" + e.get("LIBRARY_PATH", "")
    e["LDFLAGS"] = f"-L{LINK} " + e.get("LDFLAGS", "")
    return e


def save_kernel_cache(dst="/kaggle/working/vllm_cache.tgz"):
    """Everything the first engine start compiles. Returns sizes in MB, so that a missing or empty cache is visible."""
    home, mb, dirs = os.path.expanduser("~"), {}, [".cache/flashinfer", ".nv", ".triton", ".cache/vllm", ".cache/torch_extensions"]
    for d in dirs:
        p = f"{home}/{d}"
        if os.path.isdir(p):
            mb[d] = round(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs if not os.path.islink(os.path.join(r, f))) / 1e6, 1)
    if mb:
        subprocess.run(["tar", "czf", dst, "-C", home, *mb])
    return mb
