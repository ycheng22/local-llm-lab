"""Task-level statistics from score files (plain numpy, no model code)."""
import json
from collections import defaultdict
from math import comb

import numpy as np


def load_scores(path, ids=None):
    """{task id: [passed, ...]} in sample order."""
    d = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in sorted((json.loads(x) for x in f), key=lambda r: (r["id"], r["sample"])):
            if ids is None or r["id"] in ids:
                d[r["id"]].append(bool(r["passed"]))
    return dict(d)


def pass_at_k(d, k):
    """Unbiased Pass@k from n samples per task; None if a task has fewer than k."""
    if any(len(v) < k for v in d.values()):
        return None
    return float(np.mean([1 - comb(len(v) - sum(v), k) / comb(len(v), k) for v in d.values()]))


def task_means(d):
    return {t: float(np.mean(v)) for t, v in d.items()}


def paired(a, b, n_boot=10000, seed=1234):
    """Pass@1 of b minus a on the same tasks, with a paired bootstrap 95% CI over tasks."""
    a, b = task_means(a), task_means(b)
    assert set(a) == set(b), f"different tasks: {len(set(a) ^ set(b))}"
    x = np.array([b[t] - a[t] for t in sorted(a)])
    idx = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return {"a": float(np.mean(list(a.values()))), "b": float(np.mean(list(b.values()))), "diff": float(x.mean()), "ci95": [float(lo), float(hi)], "n_tasks": len(x)}
