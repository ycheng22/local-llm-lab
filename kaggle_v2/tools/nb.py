"""Notebook generator helpers for v2. Run generators from the repo root: python kaggle_v2/tools/build_*.py"""
import ast
import json
import os

USER = os.environ.get("KAGGLE_USER", "zhufeng2016")   # owns new notebooks and the lib/data/train-set datasets (window B on)
SRC = "ycheng22"                                       # window A account: owns the mounted outputs below, shared with USER
UTILS_DS, DATA_DS = f"{USER}/llm-lab-v2-utils", f"{USER}/llm-lab-v2-data"
CACHE, WHEELS = f"{SRC}/v2-startup-cache", f"{SRC}/v2-vllm-wheels"
KERNELS = os.path.join(os.path.dirname(__file__), "..", "kernels")

# Finds lab2 however Kaggle mounted it (flattened or nested) and puts it on sys.path as a package.
BOOTSTRAP = '''
import glob, os, sys, time, json
T0 = time.time()
_hits = [p for p in glob.glob("/kaggle/input/**/setup_env.py", recursive=True)]
assert _hits, "llm-lab-v2-utils not attached"
_src = os.path.dirname(_hits[0])
os.makedirs("/tmp/_pkg", exist_ok=True)
if not os.path.exists("/tmp/_pkg/lab2"):
    os.symlink(_src, "/tmp/_pkg/lab2")
sys.path.insert(0, "/tmp/_pkg")
os.environ["PYTHONPATH"] = "/tmp/_pkg"
import lab2
print("lab2", lab2.__version__, "from", _src)
'''


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def write_kernel(slug, title, cells, *, gpu, internet, datasets=(UTILS_DS,), kernels=()):
    """`title` must slugify to `slug`, or Kaggle silently uses the title's slug."""
    assert title.lower().replace(" ", "-") == slug, (title, slug)
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    folder = os.path.join(KERNELS, slug)
    os.makedirs(folder, exist_ok=True)
    name = slug.replace("-", "_") + ".ipynb"
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    meta = {"id": f"{USER}/{slug}", "title": title, "code_file": name, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": internet,
            "dataset_sources": list(datasets), "competition_sources": [], "kernel_sources": list(kernels), "model_sources": []}
    with open(os.path.join(folder, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("written", folder)
