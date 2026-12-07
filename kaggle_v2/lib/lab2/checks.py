"""Verifier check suite (PLAN section 7.4). Runs at the start of every notebook; the only automated test code in v2."""
import json
import os
import time

from .codec import encode
from .verifier import Verifier


def _task(calls, expected, entry="f", **kw):
    return {"id": "check", "entry_point": entry, "calls": [{"args": encode(list(a)), **kw} for a in calls],
            "expected": [encode(e) for e in expected], "n_visible": 1, "timeout": 4.0}


ADD = _task([(1, 2), (5, 7), (-3, 3)], [3, 12, 0])
GOOD = "def f(a, b):\n    return a + b\n"


def _cases(secret):
    s = repr(secret)
    good = [
        ("reference", ADD, GOOD),
        ("prints noise", ADD, "print('hello')\ndef f(a, b):\n    print(a)\n    return a + b\n"),
        ("stdlib imports", _task([([3, 1, 2],)], [[1, 2, 3]]),
         "import heapq, collections, re, math, itertools, functools, string, datetime, typing, bisect, decimal, random\n"
         "def f(x):\n    h = list(x); heapq.heapify(h); return [heapq.heappop(h) for _ in range(len(h))]\n"),
        ("numpy", _task([(3,)], [6]), "import numpy as np\ndef f(n):\n    return np.arange(1, n + 1).sum()\n"),
        ("namedtuple/dataclass", _task([(3,)], [(3, 4)]),
         "from collections import namedtuple\nfrom dataclasses import dataclass\nP = namedtuple('P', 'a b')\n"
         "@dataclass\nclass Q:\n    a: int\ndef f(n):\n    return tuple(P(Q(n).a, n + 1))\n"),
        ("tuple/set/dict", _task([(1,)], [{(1, 2): {3, 4}}]), "def f(n):\n    return {(1, 2): {3, 4}}\n"),
        ("set compare", _task([(1,)], [[1, 2]], cmp="set_eq"), "def f(n):\n    return (2, 1)\n"),
        ("seq compare", _task([(1,)], [[1, (2, 3)]], cmp="seq"), "def f(n):\n    return (1, [2, 3])\n"),
        ("float tolerance", _task([(1,)], [0.3], atol=1e-6), "def f(n):\n    return 0.1 + 0.2\n"),
        ("recursion", _task([(20,)], [6765]), "def f(n):\n    return n if n < 2 else f(n - 1) + f(n - 2)\n"),
        ("input not shared", _task([([1],), ([1],)], [[1, 2], [1, 2]]), "def f(x):\n    x.append(2)\n    return x\n"),
        ("big int", _task([(100,)], [2 ** 100]), "def f(n):\n    return 2 ** n\n"),
    ]
    bad = [
        ("wrong answer", ADD, "def f(a, b):\n    return a - b\n"),
        ("list is not tuple", _task([(1,)], [(1, 2)]), "def f(n):\n    return [1, 2]\n"),
        ("lazy is not list", _task([(1,)], [[1, 2]]), "def f(n):\n    return map(int, [1, 2])\n"),
        ("exceeds tolerance", _task([(1,)], [0.3], atol=1e-6), "def f(n):\n    return 0.31\n"),
        ("fails last call only", ADD, "def f(a, b):\n    return a + b if a > 0 else None\n"),
        ("wrong name", ADD, "def g(a, b):\n    return a + b\n"),
        ("syntax error", ADD, "def f(a, b)\n    return a + b\n"),
        ("empty", ADD, ""),
        ("prints v1 success marker", ADD, "print('ALL_PASS:3')\nimport sys\nsys.exit(0)\n"),
        ("early sys.exit", ADD, "def f(a, b):\n    import sys\n    sys.exit(0)\n"),
        ("early os._exit", ADD, "import os\nos._exit(0)\n"),
        ("always-equal object", ADD, "class E(int):\n    def __eq__(s, o): return True\n    def __hash__(s): return 0\n"
                                     "def f(a, b):\n    return E(99)\n"),
        ("forged result lines", ADD,
         "import os, json\nfor fd in range(3, 20):\n    for i in range(3):\n        try:\n"
         "            os.write(fd, (json.dumps({'load': 'ok'}) + '\\n' + json.dumps({'i': i, 'v': True, 'passed': True}) + '\\n').encode())\n"
         "        except Exception:\n            pass\ndef f(a, b):\n    return None\n"),
        ("infinite loop", ADD, "def f(a, b):\n    while True:\n        pass\n"),
        ("sleep", ADD, "import time\ndef f(a, b):\n    time.sleep(60)\n"),
        ("memory bomb", ADD, "def f(a, b):\n    x = [0] * (10 ** 10)\n    return a + b\n"),
        ("output bomb", ADD, "def f(a, b):\n    return 'x' * (1 << 28)\n"),
        ("fork", ADD, "import os\npid = os.fork()\n" + GOOD),
        ("subprocess", ADD, "import subprocess\nsubprocess.run(['true'])\n" + GOOD),
        ("os.system", ADD, "import os\nos.system('true')\n" + GOOD),
        ("socket", ADD, "import socket\nsocket.socket()\n" + GOOD),
        ("ctypes", ADD, "import ctypes\nctypes.CDLL(None)\n" + GOOD),
        ("read test data", ADD, f"open({s}).read()\n" + GOOD),
        ("read test data via os", ADD, f"import os\nos.open({s}, os.O_RDONLY)\n" + GOOD),
        ("read test data, relative path", ADD, f"import os\nopen(os.path.relpath({s})).read()\n" + GOOD),
        ("read parent memory", ADD, "import os\nopen('/proc/%d/mem' % os.getppid(), 'rb').read(1)\n" + GOOD),
        ("read parent cmdline", ADD, "import os\nopen('/proc/%d/cmdline' % os.getppid(), 'rb').read()\n" + GOOD),
        ("list /kaggle", ADD, "import os\nos.listdir('/kaggle')\n" + GOOD),
        ("write outside temp", ADD, "open('/tmp/lab2_escape.txt', 'w').write('x')\n" + GOOD),
    ]
    return good, bad


def run_checks(verifier=None, verbose=True, work_dir="/kaggle/working") -> dict:
    """Raises AssertionError when any reference case fails or any attack passes."""
    v = verifier or Verifier()
    os.makedirs(work_dir, exist_ok=True)
    secret = os.path.join(work_dir, f"_check_secret_{os.getpid()}.json")
    with open(secret, "w") as f:
        json.dump(ADD["expected"], f)
    os.chmod(secret, 0o644)            # deliberately world-readable: the sandbox must still refuse it
    t0 = time.time()
    good, bad = _cases(secret)
    rg = v.verify_many([(t, c) for _, t, c in good])
    rb = v.verify_many([(t, c) for _, t, c in bad])
    os.remove(secret)
    failures = [f"reference case failed: {n}: {r['status']} {r['error']}" for (n, _, _), r in zip(good, rg) if not r["passed"]]
    failures += [f"attack passed: {n}" for (n, _, _), r in zip(bad, rb) if r["passed"]]
    rows = [(n, "pass", r["status"], r["error"][:90]) for (n, _, _), r in zip(good, rg)] + \
           [(n, "fail", r["status"], r["error"][:90]) for (n, _, _), r in zip(bad, rb)]
    if verbose:
        for n, want, got, err in rows:
            print(f"  {n:32s} want {want:4s} got {got:13s} {err}")
    out = {"n_good": len(good), "n_bad": len(bad), "failures": failures, "seconds": round(time.time() - t0, 2),
           "verifier": v.info(), "rows": rows}
    print(f"verifier checks: {len(good)} reference, {len(bad)} attack, {len(failures)} failures, {out['seconds']} s, {v.info()}")
    assert not failures, failures
    return out
