"""K track, two steps, run from the repo root (plain text parsing only; no generated code runs):
    python kaggle_v2/tools/score_k.py sample <g13 output dir>   writes kq_check.md: 50 random kept items (seed 1234) with their source passages
    python kaggle_v2/tools/score_k.py score  <g13 output dir>   needs kq_check.json {"checked": 50, "wrong": [...]}, and refuses if more than 10% are
                                                                 wrong (PLAN section 7); writes scores_k/*.jsonl and prints K0-K3 with paired CIs
"""
import json
import os
import random
import sys

sys.path.insert(0, "kaggle_v2/lib")
from lab2.kq import letter, mcq_text, score  # noqa: E402
from lab2.stats import load_scores, paired, pass_at_k  # noqa: E402

mode, d = sys.argv[1], sys.argv[2]
L = lambda p: [json.loads(x) for x in open(p, encoding="utf-8")]
items = {x["id"]: x for x in L(f"{d}/kq/kq_items.jsonl")}
if mode == "sample":
    out = f"{d}/kq_check.md"
    assert not os.path.exists(out), f"{out} exists; never overwritten"
    psg = {p["id"]: p for p in L("kaggle_v2/data/reg_passages.jsonl")}
    pick = random.Random(1234).sample(sorted(items), 50)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# K track: 50-item question check (random sample, seed 1234)\n\nEach item is read against its source passage. "
                "Wrong = the keyed answer is not supported by the passage, another option is also correct, or the question cannot be answered as written.\n\n")
        for n, i in enumerate(pick, 1):
            q, p = items[i], psg[items[i]["passage_id"]]
            f.write(f"## {n}. {i} ({q['passage_id']})\n\n{mcq_text(q)}\n\n**Keyed answer: {q['answer']}**\n\n<details><summary>Source passage: {p['title']}</summary>\n\n{p['text']}\n\n</details>\n\n")
    print(out)
elif mode == "score":
    chk = json.load(open(f"{d}/kq_check.json"))
    assert chk["checked"] == 50, chk
    rate = len(chk["wrong"]) / chk["checked"]
    print(f"question check: {len(chk['wrong'])} of 50 wrong ({rate:.0%})")
    assert rate <= 0.10, "more than 10% wrong: the K track is cut (PLAN section 7), scores are not computed"
    sd = f"{d}/scores_k"
    os.makedirs(sd, exist_ok=False)
    S = {}
    for a in ("k0", "k1", "k2", "k3"):
        for name in (f"k_{a}", f"k_greedy_{a}"):
            rows = L(f"{d}/gen/{name}.jsonl")
            with open(f"{sd}/{name}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps({"id": r["id"], "sample": r["sample"], "n_tokens": r["n_tokens"], "truncated": r["truncated"],
                                        "passed": score(items[r["id"]], r["answer"]), "no_letter": letter(r["answer"]) is None}) + "\n")
            S[name] = load_scores(f"{sd}/{name}.jsonl")
            assert set(S[name]) == set(items), name
    for a in ("k0", "k1", "k2", "k3"):
        s, g = S[f"k_{a}"], S[f"k_greedy_{a}"]
        print(a.upper(), f"n=4 {pass_at_k(s, 1):.3f} pass@4 {pass_at_k(s, 4):.3f} greedy {pass_at_k(g, 1):.3f}")
    for x, y in (("k0", "k1"), ("k0", "k2"), ("k0", "k3"), ("k2", "k3"), ("k1", "k2")):
        print(f"{y.upper()} minus {x.upper()}", "n=4", paired(S[f"k_{x}"], S[f"k_{y}"]), "greedy", paired(S[f"k_greedy_{x}"], S[f"k_greedy_{y}"]))
