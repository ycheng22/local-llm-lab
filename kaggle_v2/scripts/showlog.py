"""showlog.py <output dir> [chars]: print the tail of a pulled Kaggle log (stdout, plus stderr if it holds a traceback)."""
import glob, json, sys
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
for p in glob.glob(sys.argv[1] + "/*.log"):
    recs = json.load(open(p, encoding="utf-8"))
    out = "".join(r["data"] for r in recs if r.get("stream_name") == "stdout")
    err = "".join(r["data"] for r in recs if r.get("stream_name") == "stderr")
    sys.stdout.reconfigure(encoding="utf-8")
    print(out[-n:])
    if "Traceback" in err or "Error" in err:
        print("--- stderr ---\n" + err[-2500:])
