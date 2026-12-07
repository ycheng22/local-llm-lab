"""Phase 6 frozen test sessions (PLAN sections 4.5, 6, 8; settings fixed in reports/frozen_runs.json before any test set was opened):
    python kaggle_v2/tools/build_test.py g14     v2-g14-test-code:   all code arms on MBPP+ (n=8) and HumanEval+ (n=4, OOD); thinking baselines on 120 MBPP+ tasks
    python kaggle_v2/tools/build_test.py g14b    v2-g14b-fin-g15:    all fintech arms on FinQA and TAT-QA (OOD), n=4 + greedy, and G-15 transfer and
                                                                      forgetting: headline code arms on FinQA, fintech arms on MBPP+
Headline arms run first. Every adapter is checked against its frozen SHA-256 before it is merged; C1 gets D1 of the same seed merged first.
Generation only; scoring is the CPU notebook (build_score.py)."""
import sys

from nb import BOOTSTRAP, CACHE, DATA_DS, SRC, USER, UTILS_DS, WHEELS, code, md, write_kernel

ADAPT_DS = f"{USER}/llm-lab-v2-adapters"
S1, D1 = "v2_s1_lr5e-5_seed{}", "v2_d1_lr2e-4_seed{}"
CODE, FIN, XFIN, XCODE = ["mbpp", "he"], ["finqa", "finqa_greedy", "tatqa", "tatqa_greedy"], ["finqa", "finqa_greedy"], ["mbpp"]
seeds = lambda pat, *jobs: [(pat.format(s), list(jobs[0])) for s in (42, 43, 44)]
SESSIONS = {
    "g14": ("v2-g14-test-code", "v2 G14 Test Code", 4.5, 4.9, {
        0: [("2B", CODE), (S1.format(42), CODE), (D1.format(42), CODE), ("v2_r1_seed42", CODE), ("v2_c1_seed42", CODE), (S1.format(43), CODE),
            (D1.format(43), CODE), ("4B", CODE), ("v2_p1_seed42", CODE), ("v2_m1_seed42", CODE), ("2B", ["mbpp_think"])],
        1: [("v2_r1_seed43", CODE), ("v2_c1_seed43", CODE), (S1.format(44), CODE), (D1.format(44), CODE), ("v2_r1_seed44", CODE), ("v2_c1_seed44", CODE),
            ("v2_s2_lr2e-4_seed42", CODE), ("v2_m1_seed43", CODE), ("v2_m1_seed44", CODE), ("4B", ["mbpp_think"])]}),
    "g14b": ("v2-g14b-fin-g15", "v2 G14b Fin G15", 4.7, 5.1, {
        0: [("2B", FIN), ("v2_f3_seed42", FIN + XCODE), ("v2_f3_seed43", FIN + XCODE), ("v2_f3_seed44", FIN + XCODE), ("v2_f1_seed42", FIN + XCODE), ("4B", FIN)],
        1: [(e.format(s), XFIN) for s in (42, 43, 44) for e in (S1, D1, "v2_r1_seed{}", "v2_c1_seed{}")] + [("v2_f2_seed42", FIN + XCODE)]}),
}
slug, title, dl, hard, queues = SESSIONS[sys.argv[1]]
write_kernel(slug, title, [
    md(f"# {title}: frozen test evaluation (T4 x2, internet OFF, hard stop {hard} h)\n\nEvery configuration and adapter hash was frozen in "
       "`reports/frozen_runs.json` before this notebook was written. vLLM, T=0.7, top-p 0.9, seed 1234, cap 512 (2,048 thinking). Headline arms first."),
    code(BOOTSTRAP),
    code(f"QUEUE_SPEC = {queues!r}; EXP_ID = {slug.replace('-', '_')!r}; DEADLINE_H, HARD_H = {dl}, {hard}\n" + '''
from lab2.setup_env import setup
ENV = setup(need_models=["2B", "4B"])
import hashlib, zipfile
from lab2 import fin, vllm_env
from lab2.generate import code_messages
from lab2.session import run_queues
W = "/kaggle/working"; OUT = f"{W}/gen"; R = f"{W}/req"; os.makedirs(R, exist_ok=True); os.makedirs("/tmp/merged", exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
L = lambda p: [json.loads(x) for x in open(p, encoding="utf-8")]
DATA = os.path.dirname(glob.glob("/kaggle/input/**/code_test_mbppplus.jsonl", recursive=True)[0])
FROZEN = json.load(open(glob.glob("/kaggle/input/**/frozen_runs.json", recursive=True)[0]))
for f, h in FROZEN["test_sha256"].items(): assert sha(f"{DATA}/{f}") == h, f"hash of {f}"
RUNS = {r["experiment_id"]: r for r in FROZEN["runs"]}
VI = vllm_env.install(); print(VI)
MODEL = {"2B": ENV["models"]["2B"]["path"], "4B": ENV["models"]["4B"]["path"]}
SUM = {"experiment_id": EXP_ID, "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}, "vllm_install": VI, "frozen_utc": FROZEN["frozen_utc"]}
# request files
mbpp, he, fq, tq = (L(f"{DATA}/{f}") for f in ("code_test_mbppplus.jsonl", "code_test_humanevalplus.jsonl", "fin_test_finqa.jsonl", "fin_test_tatqa.jsonl"))
assert (len(mbpp), len(he), len(fq), len(tq)) == (378, 164, 400, 200)
sub120 = sorted(mbpp, key=lambda t: hashlib.sha256(t["id"].encode()).hexdigest())[:120]
REQ = {}
for name, rows, msg in (("mbpp", mbpp, code_messages), ("he", he, code_messages), ("mbpp120", sub120, code_messages), ("finqa", fq, fin.fin_messages), ("tatqa", tq, fin.fin_messages)):
    REQ[name] = f"{R}/{name}.jsonl"
    with open(REQ[name], "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": msg(t)}) + "\\n" for t in rows)
SUM["requests_sha256"] = {k: sha(p) for k, p in REQ.items()}
JOB = {"mbpp": ("mbpp", False, 8, False), "he": ("he", False, 4, False), "mbpp_think": ("mbpp120", True, 4, False),
       "finqa": ("finqa", False, 4, False), "finqa_greedy": ("finqa", False, 1, True), "tatqa": ("tatqa", False, 4, False), "tatqa_greedy": ("tatqa", False, 1, True)}
def adapter(exp):
    p = glob.glob(f"/kaggle/input/**/{exp}/adapter_model.safetensors", recursive=True)
    if not p:                                    # dataset uploaded with --dir-mode zip and not unpacked
        z = glob.glob(f"/kaggle/input/**/{exp}.zip", recursive=True); assert len(z) == 1, (exp, z)
        zipfile.ZipFile(z[0]).extractall(f"/tmp/adapters/{exp}")
        p = glob.glob(f"/tmp/adapters/{exp}/**/adapter_model.safetensors", recursive=True)
    assert len(p) == 1, (exp, p)
    d = os.path.dirname(p[0]); r = RUNS[exp]
    assert sha(p[0]) == r["adapter_sha256"] and sha(f"{d}/adapter_config.json") == r["adapter_config_sha256"], f"{exp}: adapter differs from the frozen hash"
    return d
def model_steps(src, jobs):
    label = {"2B": "b0_2b", "4B": "b1_4b"}.get(src, src)
    if jobs == ["mbpp_think"]: label = {"2B": "b2_2b", "4B": "b3_4b"}[src]
    elif jobs[0] == "finqa" and src in MODEL: label = {"2B": "f0_2b", "4B": "f0_4b"}[src]
    steps, extra = [], []
    if src in MODEL:
        model = MODEL[src]
    else:
        base, r = MODEL["2B"], RUNS[src]
        if r["init_adapter"]:                    # C1: D1 of the same seed, merged first
            base = f"/tmp/merged/{r['init_adapter']}_for_{src}"; extra = [base]
            steps.append({"name": f"merge_{r['init_adapter']}_for_{src}", "module": "lab2.merge", "env": "main", "argv": [MODEL["2B"], adapter(r["init_adapter"]), base]})
        model = f"/tmp/merged/{src}"
        steps.append({"name": f"merge_{src}_{jobs[0]}", "module": "lab2.merge", "env": "main", "argv": [base, adapter(src), model]})
    js = [{"name": f"{j}_{label}", "req_file": REQ[JOB[j][0]], "think": JOB[j][1], "n": JOB[j][2], "greedy": JOB[j][3]} for j in jobs]
    mins = 30 + 25 * ("mbpp" in jobs) + 20 * ("finqa" in jobs) + 60 * (jobs == ["mbpp_think"])
    steps.append({"name": f"gen_{label}_{jobs[0]}", "module": "lab2.gen_job", "env": "vllm", "deadline_cfg": True, "timeout_min": mins * (2 if src == "4B" else 1),
                  "cfg": {"engine": "vllm", "model": model, "adapter": None, "out": OUT, "delete_model_after": src not in MODEL, "delete_also": extra, "jobs": js}})
    return steps
QUEUES = {g: [s for src, jobs in q for s in model_steps(src, jobs)] for g, q in QUEUE_SPEC.items()}
json.dump({g: [s["name"] for s in q] for g, q in QUEUES.items()}, open(f"{W}/queues.json", "w"), indent=1)
run_queues(QUEUES, W, SUM, T0, deadline=T0 + DEADLINE_H * 3600, hard=T0 + HARD_H * 3600)
for f in sorted(glob.glob(f"{OUT}/*.stats.json")):
    s = json.load(open(f)); print(os.path.basename(f)[:-11], s["n_rows"], len(s["unfinished"]), round(s["seconds"] / 60, 1), "min", "trunc", round(s["truncated_rate"], 3))
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS, ADAPT_DS), kernels=(CACHE, WHEELS, f"{SRC}/v2-g03-imitation"))
