"""
Startup helper (PLAN section 7a). One call at the top of every notebook:

    from lab2.setup_env import setup
    ENV = setup(need_models=["2B"])

Installs the cached wheels offline, sets offline flags, finds the mounts, checks versions against the cache manifest
(a mismatch stops the run), runs the verifier checks and records how long each part took.
"""
import glob
import importlib.metadata as md
import json
import os
import shutil
import subprocess
import sys
import time

CACHE_KERNEL = "v2-startup-cache"
INPUT = "/kaggle/input"
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
# The image drifts between sessions, so every pin is installed from the cache. Only torch and numpy come from the image.


def find_mount(*names):
    """First directory below /kaggle/input whose path ends with one of `names`."""
    for name in names:
        hits = [p for p in glob.glob(f"{INPUT}/**/{name}", recursive=True) if os.path.isdir(p)]
        if hits:
            return sorted(hits, key=len)[0]
    raise FileNotFoundError(f"{names} not mounted; inputs: {glob.glob(INPUT + '/*') + glob.glob(INPUT + '/*/*')}")


def version(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def internet_available(timeout=2) -> bool:
    """Direct IPs, no DNS: a failing name lookup took 32 s in v2-hello and ignores the socket timeout."""
    import socket
    for ip in ("1.1.1.1", "8.8.8.8"):
        try:
            socket.create_connection((ip, 443), timeout=timeout).close()
            return True
        except OSError:
            pass
    return False


def parallel_copy(pairs, threads=16, chunk=16 * 2**20):
    """Copies files in parallel to local disk. The page cache alone is not enough: the 4B did not load from it in G-00b."""
    from concurrent.futures import ThreadPoolExecutor
    t, jobs = time.time(), []
    for src, dst in pairs:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        n = os.path.getsize(src)
        with open(dst, "wb") as f:
            f.truncate(n)
        jobs += [(src, dst, o) for o in range(0, n, chunk)]

    def one(job):
        a, b = os.open(job[0], os.O_RDONLY), os.open(job[1], os.O_WRONLY)
        try:
            buf, o = os.pread(a, chunk, job[2]), 0
            while o < len(buf):
                o += os.pwrite(b, buf[o:], job[2] + o)
            return len(buf)
        finally:
            os.close(a), os.close(b)
    with ThreadPoolExecutor(threads) as ex:
        n = sum(ex.map(one, jobs))
    s = time.time() - t
    return {"gb": round(n / 1e9, 2), "seconds": round(s, 1), "mb_per_s": round(n / 1e6 / max(s, 1e-6), 1)}


def prefetch(files, threads=16, chunk=16 * 2**20):
    """Reads files in parallel into the page cache. mmap loading from a mount streamed at about 11 MB/s in G-00 (7 min for the 2B)."""
    from concurrent.futures import ThreadPoolExecutor
    t, jobs = time.time(), [(f, o) for f in files for o in range(0, os.path.getsize(f), chunk)]

    def read(job):
        fd = os.open(job[0], os.O_RDONLY)
        try:
            return len(os.pread(fd, chunk, job[1]))
        finally:
            os.close(fd)
    with ThreadPoolExecutor(threads) as ex:
        n = sum(ex.map(read, jobs))
    s = time.time() - t
    return {"gb": round(n / 1e9, 2), "seconds": round(s, 1), "mb_per_s": round(n / 1e6 / max(s, 1e-6), 1)}


def setup(need_models=(), copy_models_to="/tmp/models", checks=True, require_offline=True) -> dict:
    t0 = time.time()
    os.environ.update(OFFLINE)
    env = {"timings": {}, "models": {}}

    def mark(name, since):
        env["timings"][name] = round(time.time() - since, 1)
        return time.time()

    if require_offline:
        assert not internet_available(), "internet is ON: v2 notebooks must run with internet off (PLAN section 7)"
    env["internet_off"] = require_offline
    t = mark("internet_probe", t0)

    cache = env["cache"] = find_mount(CACHE_KERNEL)
    man = env["manifest"] = json.load(open(glob.glob(f"{cache}/**/CACHE_MANIFEST.json", recursive=True)[0]))
    import threading
    env["prefetch"] = {}
    msrc = {m: os.path.dirname(glob.glob(f"{cache}/**/models/{m}/config.json", recursive=True)[0]) for m in need_models}
    need = sum(sum(man["models"][m]["files"].values()) for m in need_models)
    if copy_models_to and need and shutil.disk_usage("/tmp").free < need + 10e9:
        print("not enough local disk, models are read from the mount")
        copy_models_to = None
    pairs = [(f"{s}/{f}", os.path.join(copy_models_to, m, f)) for m, s in msrc.items() for f in man["models"][m]["files"]] if copy_models_to else []
    files = [f for s in msrc.values() for f in glob.glob(f"{s}/*.safetensors")]
    bg = threading.Thread(target=lambda: env["prefetch"].update(parallel_copy(pairs) if pairs else prefetch(files)), daemon=True)
    bg.start()
    wheels = sorted(glob.glob(f"{cache}/**/wheels/*.whl", recursive=True))
    # The image ships an old torchao that peft refuses to import; it is not used here.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], capture_output=True)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *wheels],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    t = mark("wheels", t)

    want = dict(man["wheel_pins"])
    got = {p: version(p) for p in want}
    bad = {p: (want[p], got[p]) for p in want if got[p] != want[p]}
    assert not bad, f"version mismatch against the startup cache (wanted, found): {bad}"
    env["versions"] = {**got, "python": sys.version.split()[0], "torch": version("torch"), "numpy": version("numpy")}
    base = lambda v: v.split("+")[0]          # the CPU and GPU images differ only in the +cpu/+cuXXX suffix
    assert base(env["versions"]["torch"]) == base(man["torch"]),         f"torch changed: cache built with {man['torch']}, image has {env['versions']['torch']}"
    t = mark("version_check", t)

    for m in need_models:
        info = man["models"][m]
        src = os.path.dirname(glob.glob(f"{cache}/**/models/{m}/config.json", recursive=True)[0])
        for f, size in info["files"].items():
            assert os.path.getsize(f"{src}/{f}") == size, f"{m}/{f}: size differs from the cache manifest"
        dst = src
        if copy_models_to:
            dst = os.path.join(copy_models_to, m)
        env["models"][m] = {"path": dst, "repo": info["repo"], "revision": info["revision"]}
        t = mark(f"model_{m}", t)

    if checks:
        from .checks import run_checks
        res = run_checks()
        env["checks"] = {k: res[k] for k in ("n_good", "n_bad", "failures", "seconds", "verifier")}
        t = mark("verifier_checks", t)
    bg.join()
    if pairs:
        assert "gb" in env["prefetch"], "model copy failed"
        bad = [b for a, b in pairs if os.path.getsize(a) != os.path.getsize(b)]
        assert not bad, f"model copy incomplete: {bad}"
    t = mark("prefetch_wait", t)
    env["timings"]["total"] = round(time.time() - t0, 1)
    print(json.dumps({k: env[k] for k in ("versions", "timings", "models", "prefetch")}, indent=1))
    return env
