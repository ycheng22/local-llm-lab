"""v2-data-fetch (CPU, internet on): downloads pinned raw sources only. No third-party code is executed here."""
from nb import code, md, write_kernel

write_kernel("v2-data-fetch", "v2 Data Fetch", [
    md("# v2 data fetch (CPU, internet ON)\n\nDownloads pinned raw sources and records SHA-256. Nothing from the sources is executed; conversion and "
       "reference checks happen in `v2-data-audit` with internet off."),
    code('''
import gzip, hashlib, json, os, time, urllib.request
OUT = "/kaggle/working/raw"; os.makedirs(OUT, exist_ok=True)
HF, GH = "https://huggingface.co/datasets", "https://raw.githubusercontent.com"
FINQA, TAT = "0f16e2867befa6840783e58be38c9efb9229d742", "870accc41953dcde885aabeb963d94aabdc0fbc3"
MBPP, OCI = "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d"
CFR_DATE = "2026-11-02"
S = {
 "MbppPlus.jsonl.gz": "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
 "HumanEvalPlus.jsonl.gz": "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
 **{f"mbpp_{s}.parquet": f"{HF}/google-research-datasets/mbpp/resolve/{MBPP}/full/{s}-00000-of-00001.parquet" for s in ("train", "test", "validation", "prompt")},
 "oci_00000.parquet": f"{HF}/nvidia/OpenCodeInstruct/resolve/{OCI}/data/train-00000-of-00050.parquet",
 **{f"finqa_{s}.json": f"{GH}/czyssrs/FinQA/{FINQA}/dataset/{s}.json" for s in ("train", "dev", "test")},
 **{f"tatqa_{s}.json": f"{GH}/NExTplusplus/TAT-QA/{TAT}/dataset_raw/tatqa_dataset_{s}.json" for s in ("train", "dev", "test_gold")},
 "FINQA_LICENSE": f"{GH}/czyssrs/FinQA/{FINQA}/LICENSE",
 "TATQA_README.md": f"{GH}/NExTplusplus/TAT-QA/{TAT}/README.md",
 "evalplus_special_oracle.py": f"{GH}/evalplus/evalplus/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e/evalplus/eval/_special_oracle.py",
 "evalplus_mbpp_data.py": f"{GH}/evalplus/evalplus/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e/evalplus/data/mbpp.py",
 **{f"cfr_12_{p}.xml": f"https://www.ecfr.gov/api/versioner/v1/full/{CFR_DATE}/title-12.xml?part={p}" for p in (1002, 1022, 1026)},
}
man, fails = {"fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cfr_date": CFR_DATE, "files": {}}, {}
for name, url in S.items():
    for attempt in range(3):
        try:
            cfr = name.startswith("cfr_")            # eCFR answers 406 unless gzip is accepted
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib", **({"Accept-Encoding": "gzip"} if cfr else {})})
            with urllib.request.urlopen(req, timeout=300) as r:
                src = gzip.GzipFile(fileobj=r) if r.headers.get("Content-Encoding") == "gzip" else r
                with open(f"{OUT}/{name}", "wb") as f:
                    h, n = hashlib.sha256(), 0
                    while b := src.read(1 << 20):
                        f.write(b); h.update(b); n += len(b)
            man["files"][name] = {"url": url, "bytes": n, "sha256": h.hexdigest()}; print(name, n); break
        except Exception as e:
            fails[name] = str(e); print("FAIL", name, attempt, e); time.sleep(5)
    else: continue
    fails.pop(name, None)
json.dump(man, open("/kaggle/working/RAW_MANIFEST.json", "w"), indent=1)
print("failed:", fails)
'''),
    md("## Shapes"),
    code('''
import pandas as pd
for n in sorted(os.listdir(OUT)):
    if n.endswith(".parquet"):
        d = pd.read_parquet(f"{OUT}/{n}"); print(n, d.shape, list(d.columns))
        if n.startswith("oci"):
            print(d.iloc[0].to_dict())
            d.sample(60, random_state=0).to_json("/kaggle/working/oci_sample.jsonl", orient="records", lines=True)
assert not fails, fails
'''),
], gpu=False, internet=True, datasets=())
