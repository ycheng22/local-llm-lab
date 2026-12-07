"""
K track: regulation multiple-choice questions written by the 4B (PLAN section 7), and the K0-K3 request files.
    python -m lab2.kq config.json        (vLLM environment, one GPU)
config: {"model": 4B dir, "passages": reg_passages.jsonl, "out": dir, "deadline": unix time, "seed": 1234, "per_passage": 2, "rag_k": 3}
Stages, all greedy and non-thinking:
  1. the 4B paraphrases each passage in plain English (questions are written from the paraphrase, not from the text K1 trains on);
  2. the 4B writes `per_passage` four-option questions from the paraphrase (JSON);
  3. the options are shuffled with a seeded RNG, so the correct letter is not where the writer put it;
  4. keep an item only if the 4B answers it correctly given the original passage, and
  5. does NOT pick the correct option when shown the options alone (no question, no passage).
Writes kq_all.jsonl (every candidate with its drop reason), kq_items.jsonl (kept), kq_info.json, and the request files
k_closed.jsonl (question only) and k_rag.jsonl (top-`rag_k` BM25 passages, retrieved with the question text, then the question).
"""
import hashlib
import json
import os
import random
import re
import sys
import time

L = "ABCD"
SYSTEM_TOPIC = "US consumer-lending regulation (12 CFR part 1002 Regulation B, part 1022 Regulation V, part 1026 Regulation Z)"
REG = {1002: "Regulation B (12 CFR part 1002)", 1022: "Regulation V (12 CFR part 1022)", 1026: "Regulation Z (12 CFR part 1026)"}


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def user(text):
    return [{"role": "user", "content": text}]


def mcq_text(q):
    return q["question"].strip() + "\n" + "\n".join(f"{L[i]}. {o}" for i, o in enumerate(q["options"]))


def eval_messages(q, passages=None):
    ctx = ""
    if passages:
        ctx = "Regulation excerpts:\n\n" + "\n\n".join(f"[{k}] {p['title']}\n{p['text']}" for k, p in enumerate(passages, 1)) + "\n\n"
    return user(f"{ctx}Answer this multiple-choice question about {SYSTEM_TOPIC}.\n\n{mcq_text(q)}\n\n"
                "Think briefly if needed, then end with a line of the form 'Answer: <letter>'.")


def letter(text):
    """The chosen option: the last 'Answer: X', else a reply that is only a letter. None if neither."""
    m = re.findall(r"Answer\s*[:：]\s*\**\(?([ABCD])\b", text or "")
    if m:
        return m[-1]
    t = (text or "").strip().strip("*().").strip()
    return t if len(t) == 1 and t in L else None


def score(item, text):
    return letter(text) == item["answer"]


def parse_questions(text):
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return None
    try:
        qs = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    good = []
    for q in qs if isinstance(qs, list) else []:
        if not isinstance(q, dict):
            continue
        opts, a = q.get("options"), q.get("answer")
        if (isinstance(q.get("question"), str) and len(q["question"]) > 15 and isinstance(opts, list) and len(opts) == 4
                and all(isinstance(o, str) and o.strip() for o in opts) and len({o.strip().lower() for o in opts}) == 4
                and isinstance(a, int) and 0 <= a < 4):
            good.append({"question": q["question"].strip(), "options": [o.strip() for o in opts], "correct": opts[a].strip()})
    return good


def main(cfg):
    from vllm import LLM, SamplingParams

    from .fin import BM25
    from .generate import render
    t0, out, seed = time.time(), cfg["out"], cfg.get("seed", 1234)
    os.makedirs(out, exist_ok=True)
    psg = load_jsonl(cfg["passages"])
    llm = LLM(model=cfg["model"], dtype="half", max_model_len=6144, gpu_memory_utilization=0.85, enforce_eager=True,
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    info = {"model": cfg["model"], "passages": len(psg), "seed": seed, "per_passage": cfg["per_passage"], "stage_seconds": {}}

    def run(msgs, cap, stage):
        if time.time() > cfg["deadline"]:
            raise TimeoutError(f"deadline before stage {stage}")
        t = time.time()
        texts = [render(tok, m, enable_thinking=False) for m in msgs]
        res = [o.outputs[0].text for o in llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=cap, skip_special_tokens=True), use_tqdm=False)]
        info["stage_seconds"][stage] = round(time.time() - t, 1)
        print(f"[kq] {stage}: {len(msgs)} prompts, {time.time() - t:.0f} s", flush=True)
        return res

    para = run([user(f"Rewrite this passage from {REG[p['part']]}, {p['title']}, in plain English. Keep every rule, condition, number, deadline and "
                     f"exception, but use your own wording and do not copy sentences.\n\nPassage:\n{p['text']}") for p in psg], 1024, "paraphrase")
    k = cfg["per_passage"]
    raw = run([user(f"Below is a plain-English summary of part of {REG[p['part']]}, {p['title']}.\n\nSummary:\n{s}\n\n"
                    f"Write {k} multiple-choice questions that each test one specific fact stated in the summary (a rule, condition, number, deadline or "
                    "exception). Each question must make sense on its own, without the summary: name the regulation and the topic. Give exactly four "
                    "options with exactly one correct; the wrong options must be plausible. Do not use 'all of the above' or 'none of the above'.\n"
                    'Reply with JSON only: [{"question": "...", "options": ["...", "...", "...", "..."], "answer": <index 0-3 of the correct option>}]')
               for p, s in zip(psg, para)], 1200, "write")
    cands = []
    for p, s, r in zip(psg, para, raw):
        qs = parse_questions(r)
        if qs is None:
            cands.append({"passage_id": p["id"], "drop": "unparsable", "raw": r[:500]})
            continue
        for j, q in enumerate(qs[:k]):
            cid = f"{p['id']}#q{j}"
            opts = list(q["options"])
            random.Random(hashlib.sha256(f"{seed}|{cid}".encode()).hexdigest()).shuffle(opts)
            cands.append({"cid": cid, "passage_id": p["id"], "section": p["section"], "part": p["part"], "question": q["question"], "options": opts,
                          "answer": L[opts.index(q["correct"])], "paraphrase": s, "drop": None})
    seen = set()
    for c in cands:
        if c["drop"] is None:
            key = re.sub(r"\W+", " ", c["question"].lower()).strip()
            if key in seen:
                c["drop"] = "duplicate"
            seen.add(key)
    live = [c for c in cands if c["drop"] is None]
    by = {p["id"]: p for p in psg}
    withp = run([user(f"Regulation passage ({REG[by[c['passage_id']]['part']]}, {by[c['passage_id']]['title']}):\n{by[c['passage_id']]['text']}\n\n"
                      f"Using the passage, answer the question.\n\n{mcq_text(c)}\n\nReply with the letter only.") for c in live], 8, "check_with_passage")
    for c, r in zip(live, withp):
        c["with_passage"] = letter(r)
        if c["with_passage"] != c["answer"]:
            c["drop"] = "4B wrong with passage"
    live = [c for c in live if c["drop"] is None]
    opt_only = run([user("One of these four statements is the correct answer to a question you cannot see. Which is most likely correct?\n\n"
                         + "\n".join(f"{L[i]}. {o}" for i, o in enumerate(c["options"])) + "\n\nReply with the letter only.") for c in live], 8, "check_options_only")
    for c, r in zip(live, opt_only):
        c["options_only"] = letter(r)
        if c["options_only"] == c["answer"]:
            c["drop"] = "answerable from options alone"
    kept = [c for c in cands if c["drop"] is None]
    for n, c in enumerate(kept):
        c["id"] = f"kq_{n:04d}"
    with open(f"{out}/kq_all.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(c) + "\n" for c in cands)
    with open(f"{out}/kq_items.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({x: c[x] for x in ("id", "cid", "passage_id", "section", "part", "question", "options", "answer")}) + "\n" for c in kept)
    bm = BM25([p["title"] + " " + p["text"] for p in psg])
    rk = cfg.get("rag_k", 3)
    with open(f"{out}/k_closed.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": c["id"], "messages": eval_messages(c)}) + "\n" for c in kept)
    hit = 0
    with open(f"{out}/k_rag.jsonl", "w", encoding="utf-8") as f:
        for c in kept:
            top = [psg[i] for i in bm.top(c["question"], rk)]
            hit += any(p["id"] == c["passage_id"] for p in top)
            f.write(json.dumps({"id": c["id"], "messages": eval_messages(c, top), "retrieved": [p["id"] for p in top]}) + "\n")
    drops = {}
    for c in cands:
        drops[c["drop"] or "kept"] = drops.get(c["drop"] or "kept", 0) + 1
    info.update({"candidates": len(cands), "outcomes": drops, "kept": len(kept), "answer_letters": {x: sum(c["answer"] == x for c in kept) for x in L},
                 "rag_k": rk, "rag_source_passage_recall": hit / max(len(kept), 1), "minutes": (time.time() - t0) / 60,
                 "sha256": {f: hashlib.sha256(open(f"{out}/{f}", "rb").read()).hexdigest() for f in ("kq_items.jsonl", "k_closed.jsonl", "k_rag.jsonl")}})
    json.dump(info, open(f"{out}/kq_info.json", "w"), indent=1)
    print(json.dumps({x: v for x, v in info.items() if x != "sha256"}), flush=True)
    assert len(kept) >= 100, f"only {len(kept)} questions kept"


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])))
