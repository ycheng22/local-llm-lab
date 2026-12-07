"""
Verifier v2 (PLAN section 7).

The candidate process receives only the candidate code and the call inputs. It returns one JSON line per call;
the parent decodes the value (builtin types only, nothing is unpickled) and compares it with the expected value,
which never leaves the parent. Printing a success marker, exiting early or forging result lines gains nothing,
because the candidate does not know the expected values.

Layers: own temp dir, empty environment, rlimits, wall timeout with process-group kill, no inherited fds,
uid drop to `nobody` when the parent is root (blocks /proc/<parent>/mem), and an audit hook that denies file
access outside the interpreter/temp dir, process creation, sockets and ctypes. The audit hook is defence in
depth, not a hard boundary: native-code exploits are out of scope.

NEVER run this on the Windows host (AGENTS.md rules 8 and 9): verify() refuses to start there.

Task format (dict):
  id, entry_point (or None)
  calls:    [{"args": <encoded list>} | {"expr": "f(1)"}], each with optional "cmp" and "atol"
            cmp: eq (default) | seq (list/tuple interchangeable) | set_eq | not_none | any | poly; "alt": extra accepted values
  expected: [<encoded value>]   same length as calls, parent only
  n_visible: how many leading calls are shown in the prompt
  timeout: optional wall seconds
"""
import json
import math
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .codec import Iter, decode

NOBODY = 65534
MAX_OUTPUT = 16 * 1024 * 1024
_CODEC_SRC = Path(__file__).with_name("codec.py").read_text(encoding="utf-8")

# Runs in the candidate process. Everything it needs arrives on stdin.
_DRIVER = r'''
import sys, os, json
_req = json.loads(sys.stdin.read())
_out = os.fdopen(os.dup(1), "w", encoding="utf-8")
_null = os.open(os.devnull, os.O_RDWR)
for _fd in (0, 1, 2):
    os.dup2(_null, _fd)
import resource
for _k, _v in _req["limits"].items():
    _r = getattr(resource, _k)
    resource.setrlimit(_r, (_v, _v))
sys.path[:] = _req["path"]

def _install_hook(allow, tmp):
    real = os.path.realpath
    deny_prefix = ("socket.", "subprocess.", "ctypes.", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "gc.get",
                   "shutil.", "ftplib.", "http.", "urllib.", "smtplib.", "syslog.", "pty.", "mmap.", "signal.")
    deny = {"os.system", "os.kill", "os.killpg", "os.symlink", "os.link", "os.chmod", "os.chown", "os.putenv",
            "sys.addaudithook", "resource.setrlimit", "resource.prlimit"}
    path_events = {"open", "os.listdir", "os.scandir", "os.remove", "os.rename", "os.mkdir", "os.rmdir",
                   "os.truncate", "os.chdir", "os.utime"}
    isinst, fspath, fsdecode, devnull = isinstance, os.fspath, os.fsdecode, os.devnull
    def hook(event, args):
        if event in path_events:
            p = args[0] if args else None
            if isinst(p, int) or p is None:
                return
            rp = real(fsdecode(fspath(p)))
            if rp == devnull or rp == tmp or rp.startswith(tmp + "/"):
                return
            if event in ("open", "os.listdir", "os.scandir"):
                mode, flags = (args[1], args[2]) if event == "open" and len(args) > 2 else (None, 0)
                writing = (isinst(mode, str) and any(c in mode for c in "wax+")) or (isinst(flags, int) and flags & 3)
                if not writing and any(rp == a or rp.startswith(a + "/") for a in allow):
                    return
            raise PermissionError("sandbox: " + event)
        if event in deny or event.startswith(deny_prefix):
            raise PermissionError("sandbox: " + event)
    sys.addaudithook(hook)

def _main():
    emit_raw, flush, dumps = _out.write, _out.flush, json.dumps
    from time import perf_counter as clock
    def emit(rec):
        emit_raw(dumps(rec) + "\n"); flush()
    codec = {}
    exec(compile(_req["codec"], "<codec>", "exec"), codec)
    enc, dec = codec["encode"], codec["decode"]
    code, calls, entry = _req["code"], _req["calls"], _req["entry_point"]
    allow, tmp = _req["allow"], _req["tmp"]
    _req.clear()
    import random; random.seed(0)
    if "numpy" in code:                      # numpy loads ctypes on import, which the hook would deny
        try: import numpy
        except BaseException: pass
    try:
        obj = compile(code, "<candidate>", "exec")
    except BaseException as e:
        emit({"load": "syntax", "msg": str(e)[:300]}); return
    _install_hook(allow, tmp)
    import types
    mod = types.ModuleType("candidate")      # dataclasses look their module up in sys.modules
    sys.modules["candidate"] = mod
    ns = mod.__dict__
    try:
        exec(obj, ns)
    except BaseException as e:
        emit({"load": "import_error", "err": type(e).__name__, "msg": str(e)[:300]}); return
    if entry and not callable(ns.get(entry)):
        emit({"load": "missing_entry", "defined": [k for k, v in ns.items() if callable(v) and not k.startswith("_")][:20]}); return
    emit({"load": "ok"})
    for i, c in enumerate(calls):
        t0 = clock()
        try:
            if "expr" in c:
                v = eval(compile(c["expr"], "<call>", "eval"), ns)
            else:
                v = ns[entry](*dec(c["args"]))
            if c.get("wrap") == "not_none" and v is not None and not isinstance(v, bool):
                v = True
            emit({"i": i, "v": enc(v), "t": round(clock() - t0, 4)})
        except BaseException as e:
            try: m = str(e)[:300]
            except BaseException: m = ""
            emit({"i": i, "err": type(e).__name__, "msg": m})

_main()
_out.flush()
os._exit(0)
'''


def _eq(a, b, atol):
    """Python equality on builtin values, with an absolute float tolerance when the task asks for one."""
    if isinstance(a, Iter) != isinstance(b, Iter):
        return False
    if atol:
        num = (int, float)
        if isinstance(a, num) and isinstance(b, num) and (isinstance(a, float) or isinstance(b, float)):
            return a == b or math.isclose(a, b, rel_tol=1e-7, abs_tol=atol)
        if type(a) is type(b) and isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(_eq(x, y, atol) for x, y in zip(a, b))
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(_eq(a[k], b[k], atol) for k in a)
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return a == b


def _listify(x):
    if isinstance(x, (list, tuple)) and not isinstance(x, Iter):
        return [_listify(v) for v in x]
    return x


def compare(out, exp, mode="eq", atol=0.0, alt=(), args=None) -> bool:
    """Modes reproduce the EvalPlus oracles. `alt`: further accepted values; `args`: decoded call inputs (poly only)."""
    try:
        if mode == "any":                 # Mbpp/164: EvalPlus accepts any returned value
            return True
        if mode == "poly":                # HumanEval/32: out must be a root of the input polynomial
            return abs(sum(c * math.pow(out, i) for i, c in enumerate(args[0]))) <= atol
        if mode == "not_none":            # only "found something" is specified; exp is a bool
            return bool((out == exp) if isinstance(out, bool) else (exp == (out is not None)))
        if mode == "set_eq":
            return set(out) == set(exp)
        norm = _listify if mode == "seq" else (lambda v: v)
        return any(bool(_eq(norm(out), norm(v), atol)) for v in (exp, *alt))
    except Exception:
        return False


class Verifier:
    def __init__(self, timeout: float = 6.0, max_memory_mb: int = 1024, workers: int | None = None):
        self.timeout, self.max_memory_mb = timeout, max_memory_mb
        self.workers = workers or max(2, os.cpu_count() or 2)
        self.drop_uid = os.name == "posix" and os.geteuid() == 0
        self._root = None

    def _tmp_root(self):
        if self._root is None:
            root = tempfile.mkdtemp(prefix="lab2v_", dir="/tmp")
            os.chmod(root, 0o711)
            self._root = root
        return self._root

    def info(self):
        return {"timeout": self.timeout, "max_memory_mb": self.max_memory_mb, "workers": self.workers,
                "uid_drop": self.drop_uid}

    def verify(self, task: dict, code: str | None) -> dict:
        """Returns passed/visible_passed/reward, per-call results and one `status`:
        pass | wrong_output | no_code | syntax | import_error | missing_entry | runtime | timeout | no_result."""
        if sys.platform == "win32":
            raise RuntimeError("AGENTS.md rules 8/9: candidate code must not run on the Windows host")
        calls, expected = task["calls"], task["expected"]
        assert calls and len(calls) == len(expected), task.get("id")
        n, n_vis = len(calls), task.get("n_visible", 0)
        res = {"status": "no_code", "passed": False, "reward": 0.0, "n_calls": n, "n_passed": 0,
               "visible_passed": False, "call_ok": [False] * n, "error": "", "seconds": 0.0}
        if not code or not code.strip():
            return res
        t0 = time.time()
        records, timed_out, capped = self._run(task, code, task.get("timeout") or self.timeout)
        res["seconds"] = round(time.time() - t0, 3)

        load, per_call, first_err = None, {}, ""
        for r in records:
            if not isinstance(r, dict):
                continue
            if "load" in r:
                load = load or r
            elif isinstance(r.get("i"), int) and 0 <= r["i"] < n and r["i"] not in per_call:
                per_call[r["i"]] = r
        ok, errored = [False] * n, False
        for i, r in sorted(per_call.items()):
            if "err" in r:
                errored = True
                first_err = first_err or f"{r['err']}: {r.get('msg', '')}"
            elif "v" in r:
                try:
                    out = decode(r["v"])
                except Exception as e:
                    first_err = first_err or f"undecodable: {e}"
                    continue
                c = calls[i]
                ok[i] = compare(out, decode(expected[i]), c.get("cmp", "eq"), c.get("atol", 0.0), [decode(v) for v in c.get("alt", ())],
                                decode(c["args"]) if c.get("cmp") == "poly" else None)
        status = load.get("load") if load else None
        res.update(call_ok=ok, n_passed=sum(ok), visible_passed=bool(n_vis) and all(ok[:n_vis]))
        if all(ok) and status == "ok":
            res.update(status="pass", passed=True, reward=1.0)
        elif timed_out:
            res.update(status="timeout", error="timeout")
        elif load is None:
            res.update(status="no_result", error="no output from candidate process" + (" (output cap)" if capped else ""))
        elif status != "ok":
            res.update(status=status if status in ("syntax", "import_error", "missing_entry") else "no_result",
                       error=f"{load.get('err', '')} {load.get('msg', '')} {load.get('defined', '')}".strip()[:400])
        elif errored:
            res.update(status="runtime", error=first_err)
        elif len(per_call) < n:
            res.update(status="no_result", error=f"{len(per_call)}/{n} results")
        else:
            res.update(status="wrong_output", error=first_err)
        return res

    def verify_many(self, items):
        """items: iterable of (task, code). Order is preserved."""
        self._tmp_root()
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda tc: self.verify(*tc), items))

    def _run(self, task, code, timeout):
        tmp = os.path.realpath(tempfile.mkdtemp(dir=self._tmp_root()))
        kw = {}
        if self.drop_uid:
            os.chown(tmp, NOBODY, NOBODY)
            kw = {"user": NOBODY, "group": NOBODY, "extra_groups": []}
        # The child sees the interpreter's own paths only, never the notebook's (/kaggle/..., /tmp/_pkg).
        std = [p for p in sys.path if p and p.startswith((sys.prefix, sys.base_prefix))
               and not os.path.realpath(p).startswith("/kaggle")]
        allow = sorted({os.path.realpath(p) for p in (*std, os.path.join(sys.base_prefix, "lib"))} | {"/usr/share/zoneinfo"})
        req = {"code": code, "entry_point": task.get("entry_point"), "codec": _CODEC_SRC, "tmp": tmp, "path": std,
               "calls": [{k: c[k] for k in ("args", "expr", "wrap") if k in c} for c in task["calls"]], "allow": allow,
               "limits": {"RLIMIT_AS": self.max_memory_mb << 20, "RLIMIT_CPU": int(timeout) + 2,
                          "RLIMIT_FSIZE": 4 << 20, "RLIMIT_NOFILE": 64, "RLIMIT_CORE": 0}}
        if self.drop_uid:
            req["limits"]["RLIMIT_NPROC"] = 256
        payload = json.dumps(req).encode()
        buf, timed_out, capped = bytearray(), False, False
        p = subprocess.Popen([sys.executable, "-I", "-S", "-c", _DRIVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, cwd=tmp, close_fds=True, start_new_session=True,
                             env={"PYTHONHASHSEED": "0", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                                  "HOME": tmp, "TMPDIR": tmp, "LANG": "C.UTF-8"}, **kw)
        try:
            deadline = time.time() + timeout
            try:
                p.stdin.write(payload)
                p.stdin.close()
            except BrokenPipeError:
                pass
            fd = p.stdout.fileno()
            while True:
                left = deadline - time.time()
                if left <= 0:
                    timed_out = True
                    break
                if not select.select([fd], [], [], left)[0]:
                    continue
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    break
                buf += chunk
                if len(buf) > MAX_OUTPUT:
                    capped = True
                    break
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                p.kill()
            p.stdout.close()
            rc = p.wait()
            shutil.rmtree(tmp, ignore_errors=True)
        if rc == -signal.SIGXCPU:
            timed_out = True
        records = []
        for line in bytes(buf).split(b"\n"):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
        return records, timed_out, capped
