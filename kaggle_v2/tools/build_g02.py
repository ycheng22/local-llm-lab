"""G-02: self and teacher samples on the training prompts (code and FinQA). Generation only; verified on CPU (build_score.py)."""
from nb import BOOTSTRAP, CACHE, DATA_DS, USER, UTILS_DS, code, md, write_kernel

write_kernel("v2-g02-samples", "v2 G02 Samples", [
    md("""
# G-02 training samples (T4 x2, internet OFF, planned 4.0 h, hard stop 3.8 h)

2B self samples (code, n=8; also used for mining and preference pairs) and non-thinking 4B teacher samples (code n=4, FinQA n=2).
Training prompts only. Engine vLLM (accepted after G-01), sampling as in PLAN section 6.
"""),
    code(BOOTSTRAP),
    code('''
from lab2.setup_env import setup
ENV = setup(need_models=["2B", "4B"])
from lab2 import fin, vllm_env
from lab2.generate import code_messages
from lab2.session import run_queues
W = "/kaggle/working"; OUT = f"{W}/gen"; R = f"{W}/req"; os.makedirs(R, exist_ok=True)
DATA = os.path.dirname(glob.glob("/kaggle/input/**/code_train.jsonl", recursive=True)[0])
VI = vllm_env.install(); print(VI)
SUM = {"experiment_id": "v2_g02_samples", "env": {k: ENV[k] for k in ("versions", "timings", "models", "checks", "prefetch")}, "vllm_install": VI}
L = lambda p: [json.loads(x) for x in open(f"{DATA}/{p}", encoding="utf-8")]
ct, ft = L("code_train.jsonl"), L("fin_train.jsonl"); assert (len(ct), len(ft)) == (2434, 2101)
assert all(t["split"] == "train" for t in ct + ft)
def req(name, rows, f):
    p = f"{R}/{name}.jsonl"
    with open(p, "w", encoding="utf-8") as h: h.writelines(json.dumps({"id": t["id"], "messages": f(t)}) + "\\n" for t in rows)
    return p
Q = {"code": req("code", ct, code_messages), "fin_a": req("fin_a", ft[:500], fin.fin_messages), "fin_b": req("fin_b", ft[500:], fin.fin_messages)}
M = {k: v["path"] for k, v in ENV["models"].items()}
def gen(name, model, jobs):
    return {"name": name, "module": "lab2.gen_job", "env": "vllm", "deadline_cfg": True, "cfg": {"engine": "vllm", "model": M[model], "out": OUT,
            "jobs": [{"name": n, "req_file": Q[q], "think": False, "n": k, "greedy": False} for n, q, k in jobs]}}
QUEUES = {0: [gen("vllm_4b_a", "4B", [("t4b_code", "code", 4), ("t4b_fin_a", "fin_a", 2)])],
          1: [gen("vllm_2b", "2B", [("s2b_code", "code", 8)]), gen("vllm_4b_b", "4B", [("t4b_fin_b", "fin_b", 2)])]}
run_queues(QUEUES, W, SUM, T0, deadline=T0 + 3.5 * 3600, hard=T0 + 3.8 * 3600)
for f in sorted(glob.glob(f"{OUT}/*.stats.json")):
    s = json.load(open(f)); print(os.path.basename(f), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k in ("n_rows", "seconds_per_sample", "mean_tokens", "truncated_rate", "loop_rate", "load_s")}, "unfinished", len(s["unfinished"]))
'''),
], gpu=True, internet=False, datasets=(UTILS_DS, DATA_DS), kernels=(CACHE, f"{USER}/v2-vllm-wheels", f"{USER}/v2-g01-baselines"))
