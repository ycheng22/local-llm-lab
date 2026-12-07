"""
Runs queues of subprocess steps, one queue per GPU, with a start deadline and a hard stop. Results are saved after every step.
step: {"name", "module": "lab2.sft", "env": "main"|"vllm", "cfg": {...} or "argv": [...], "deadline_cfg": bool, "timeout_min"}
A step that fails does not stop its queue unless it has "required": True; then the rest of that queue is skipped and reported.
"""
import json
import os
import subprocess
import sys
import time

from . import vllm_env


def _launch(gpu, s, work, deadline):
    if "argv" in s:
        argv = [str(a) for a in s["argv"]]
    else:
        cfg = {**s["cfg"], **({"deadline": deadline} if s.get("deadline_cfg") else {})}
        p = f"{work}/{s['name']}.config.json"
        assert not os.path.exists(p), f"step name used twice: {p}"
        json.dump(cfg, open(p, "w"), indent=1)
        argv = [p]
    v = s["env"] == "vllm"
    env = vllm_env.env(gpu) if v else {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": "/tmp/_pkg", "TOKENIZERS_PARALLELISM": "false"}
    return subprocess.Popen([vllm_env.PY if v else sys.executable, "-m", s["module"], *argv], stdout=open(f"{work}/{s['name']}.log", "w"),
                            stderr=subprocess.STDOUT, env=env, cwd="/tmp")


def run_queues(queues, work, summary, t0, deadline, hard, poll=10, report_min=3):
    import psutil
    run, n = {g: None for g in queues}, 0
    summary.update(processes={}, skipped=[], peak_vram_mb_nvidia_smi=[0, 0], peak_ram_gb_system=0)
    save = lambda: json.dump(summary, open(f"{work}/summary.json", "w"), indent=1)
    while any(queues[g] or run[g] for g in queues):
        for g in queues:
            if run[g]:
                s, p, t = run[g]
                late = time.time() > hard or (s.get("timeout_min") and time.time() - t > 60 * s["timeout_min"])
                if p.poll() is None and late:
                    p.kill(); p.wait(); print("killed", s["name"], flush=True)
                if p.poll() is not None:
                    tail = open(f"{work}/{s['name']}.log", errors="ignore").read()[-1500:]
                    summary["processes"][s["name"]] = {"gpu": g, "rc": p.returncode, "minutes": round((time.time() - t) / 60, 2), "tail": tail if p.returncode else ""}
                    run[g] = None
                    print(f"[{(time.time() - t0) / 60:5.1f} min] finished", s["name"], summary["processes"][s["name"]], flush=True)
                    if p.returncode and s.get("required"):
                        summary["skipped"] += [x["name"] for x in queues[g]]; queues[g].clear()
                    save()
            if run[g] is None and queues[g]:
                if time.time() < deadline:
                    s = queues[g].pop(0)
                    run[g] = (s, _launch(g, s, work, deadline), time.time())
                    print(f"[{(time.time() - t0) / 60:5.1f} min] started", s["name"], "on GPU", g, flush=True)
                else:
                    summary["skipped"] += [x["name"] for x in queues[g]]; queues[g].clear(); save()
        time.sleep(poll); n += 1
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
        summary["peak_vram_mb_nvidia_smi"] = [max(a, int(b)) for a, b in zip(summary["peak_vram_mb_nvidia_smi"], used)]
        summary["peak_ram_gb_system"] = max(summary["peak_ram_gb_system"], round(psutil.virtual_memory().used / 2**30, 2))
        if n % max(1, int(report_min * 60 / poll)) == 0:
            for g in run:
                if run[g]:
                    L = [x.rstrip()[-200:] for x in open(f"{work}/{run[g][0]['name']}.log", errors="ignore") if x.startswith(("[job", "[Progress", "[Guard"))]
                    print(f"[{(time.time() - t0) / 60:5.1f} min] GPU{g} {run[g][0]['name']}:", L[-1:], flush=True)
    summary["session_hours"] = round((time.time() - t0) / 3600, 3)
    save()
