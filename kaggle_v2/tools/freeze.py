"""Step 6.1: freeze every evaluated configuration before any test set is opened (PLAN section 4 rule 5). Run from the repo root:
    python kaggle_v2/tools/freeze.py
Writes reports/frozen_runs.json (never overwritten) and stages kaggle_v2/adapters/ (one folder per run: adapter, adapter config,
experiment_meta) for the llm-lab-v2-adapters dataset. The test notebooks check every adapter hash against frozen_runs.json."""
import datetime
import glob
import hashlib
import json
import os
import shutil

V2 = "kaggle_v2"
OUT, STAGE, REPORT = f"{V2}/outputs", f"{V2}/adapters", f"{V2}/reports/frozen_runs.json"
assert not os.path.exists(REPORT), f"{REPORT} exists; never overwritten"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ZHU = {"v2-g09-c1", "v2-g11-f3", "v2-g12-fin-sft", "v2-g13-f3-k"}      # window B account; the others ran on ycheng22

# Frozen arms (PLAN sections 5 and 12): G-03 winners S1 5e-5, S2 2e-4, D1 2e-4; C1 starts from D1 of the same seed.
RUNS = {"s1": ["v2_s1_lr5e-5_seed42", "v2_s1_lr5e-5_seed43", "v2_s1_lr5e-5_seed44"],
        "d1": ["v2_d1_lr2e-4_seed42", "v2_d1_lr2e-4_seed43", "v2_d1_lr2e-4_seed44"],
        "r1": ["v2_r1_seed42", "v2_r1_seed43", "v2_r1_seed44"],
        "c1": ["v2_c1_seed42", "v2_c1_seed43", "v2_c1_seed44"],
        "s2": ["v2_s2_lr2e-4_seed42"], "p1": ["v2_p1_seed42"],
        "m1": ["v2_m1_seed42", "v2_m1_seed43", "v2_m1_seed44"],
        "f3": ["v2_f3_seed42", "v2_f3_seed43", "v2_f3_seed44"],
        "f1": ["v2_f1_seed42"], "f2": ["v2_f2_seed42"]}
HEADLINE = {"s1", "d1", "r1", "c1", "f3"}

# Integrity of the frozen data, checked before anything is written
man = {}
for line in open(f"{V2}/data/MANIFEST.sha256", encoding="utf-8"):
    h, f = line.split()
    man[f.lstrip("*")] = h
tests = {f: man[f] for f in ("code_test_mbppplus.jsonl", "code_test_humanevalplus.jsonl", "fin_test_finqa.jsonl", "fin_test_tatqa.jsonl")}
for f, h in tests.items():
    assert sha(f"{V2}/data/{f}") == h, f"{f} does not match MANIFEST.sha256"

runs = []
for arm, ids in RUNS.items():
    for exp in ids:
        hits = glob.glob(f"{OUT}/*/{exp}/checkpoint-final/adapter_model.safetensors")
        assert len(hits) == 1, (exp, hits)
        d = os.path.dirname(hits[0])
        m = json.load(open(f"{d}/experiment_meta.json"))
        assert m["experiment_id"] == exp and m["optimizer_updates"] > 0 and m["lora_B_nonzero"] > 0 and not m.get("stopped_by_guard"), (exp, m)
        session = os.path.basename(os.path.dirname(os.path.dirname(d)))
        kernel = session.rsplit("_", 2)[0]
        cfg = m["config"]
        init = cfg.get("init_adapter")
        runs.append({"experiment_id": exp, "arm": arm, "headline": arm in HEADLINE, "seed": m["seed"], "method": m.get("method"),
                     "kernel": f"{'zhufeng2016' if kernel in ZHU else 'ycheng22'}/{kernel}", "output_folder": session,
                     "parent_checkpoint": m["parent_checkpoint"],
                     "init_adapter": None if not init else init.rstrip("/").split("/")[-2],
                     "train_file": os.path.basename(cfg["train_file"]), "train_sha256": cfg.get("train_sha256"), "hp": cfg["hp"], "lora": m["lora"],
                     "steps": m["steps"], "optimizer_updates": m["optimizer_updates"], "train_hours": m["train_hours"], "peak_vram_gb": m["peak_vram_gb"],
                     "adapter_sha256": sha(f"{d}/adapter_model.safetensors"), "adapter_config_sha256": sha(f"{d}/adapter_config.json")})
        dst = f"{STAGE}/{exp}"
        os.makedirs(dst, exist_ok=True)
        for f in ("adapter_model.safetensors", "adapter_config.json", "experiment_meta.json"):
            shutil.copyfile(f"{d}/{f}", f"{dst}/{f}")
for r in runs:
    if r["arm"] == "c1":
        assert r["init_adapter"] == f"v2_d1_lr2e-4_seed{r['seed']}", r

lib = {os.path.basename(p): sha(p) for p in sorted(glob.glob(f"{V2}/lib/lab2/*.py"))}
frozen = {
    "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "rule": "Frozen before any test set was opened (PLAN section 4 rule 5). Nothing below is tuned on test results.",
    "base_models": {"2B": "Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc", "4B": "Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"},
    "baselines": {"B0": "2B non-thinking", "B1": "4B non-thinking", "B2": "2B thinking, 120-task MBPP+ test subset", "B3": "4B thinking, 120-task MBPP+ test subset",
                  "F0_2B": "2B non-thinking, FinQA/TAT-QA", "F0_4B": "4B non-thinking, FinQA/TAT-QA"},
    "protocol": {"engine": "vLLM 0.34.0, fp16, adapters merged into the base before loading (C1: D1 of the same seed merged first)",
                 "sampling": {"temperature": 0.7, "top_p": 0.9, "request_seed": 1234}, "token_cap": {"non_thinking": 512, "thinking": 2048},
                 "code": "MBPP+ test n=8 (Pass@1/4/8), HumanEval+ n=4 (OOD Pass@1); thinking baselines on the 120 MBPP+ test tasks with the lowest SHA-256 of id, n=4",
                 "fin": "FinQA test (400) n=4 + greedy, TAT-QA (200) n=4 + greedy (OOD)",
                 "transfer_forgetting": "G-15: code arms on FinQA test n=4 + greedy, fintech arms on MBPP+ test n=8",
                 "headline": "H1 S1 vs B0, H2 D1 vs S1, H3 R1 vs B0, H4 C1 vs R1 (MBPP+ Pass@1); H5 F3 vs F0 (FinQA accuracy); paired bootstrap over tasks, Holm across the five; "
                             "a claim needs the corrected CI to exclude zero and the same sign in every seed"},
    "test_sha256": tests, "lib_sha256": lib, "runs": runs,
    "tools_sha256": {f: sha(f"{V2}/tools/{f}") for f in ("build_test.py", "build_score.py", "nb.py")},
    "not_evaluated_on_test": {"G-03 non-winning learning rates": "dev tuning only", "v2_f3_timing": "timing run", "v2_k1_seed42": "K track cut (PLAN section 12)",
                              "D2": "dropped at G2"},
}
os.makedirs(os.path.dirname(REPORT), exist_ok=True)
json.dump(frozen, open(REPORT, "w"), indent=1)
json.dump({"title": "llm-lab-v2-adapters", "id": "zhufeng2016/llm-lab-v2-adapters", "licenses": [{"name": "other"}]}, open(f"{STAGE}/dataset-metadata.json", "w"), indent=1)
shutil.copyfile(REPORT, f"{STAGE}/frozen_runs.json")
print(f"{len(runs)} runs frozen; {REPORT}; staged {STAGE} ({sum(os.path.getsize(p) for p in glob.glob(f'{STAGE}/**', recursive=True) if os.path.isfile(p)) / 2**30:.2f} GB)")
