"""Fintech sets: prompts, answer normaliser and scorer. One binary score, used as both reward and metric."""
import math
import re

FIN_SYSTEM = ("You are a financial analyst. Answer the question using the report excerpt. Reason briefly, then give the final answer on the "
              "last line in the form 'Answer: <value>'. The value is a single number (use % for percentages) or yes/no.")
REL_TOL = 0.01
_CORE = r"(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_NUM = re.compile(r"(?P<pre>[-−–(\s$€£+]*)(?P<core>" + _CORE + r")(?P<post>\s*\)?\s*%?\s*\)?)")


def fin_messages(task):
    return [{"role": "system", "content": FIN_SYSTEM}, {"role": "user", "content": task["prompt"]}]


def parse_number(s):
    """-> (value, is_percent) for the first number in s, or None. Accounting parentheses and minus signs are negative."""
    m = _NUM.search(s)
    if not m:
        return None
    try:
        v = float(m["core"].replace(",", ""))
    except ValueError:
        return None
    neg = bool(re.search(r"[-−–]", m["pre"])) or ("(" in m["pre"] and ")" in m["post"])
    pct = "%" in m["post"] or re.match(r"\s*(percent|per cent)", s[m.end():], re.I) is not None
    return (-v if neg else v), pct


def answer_line(answer):
    """Text after the last 'Answer:'; None when the model gave no such line."""
    if not answer:
        return None
    hits = re.findall(r"answer\s*(?:is)?\s*[:=]\s*\**\s*(.+)", answer, re.I)
    return hits[-1].strip().strip("*").strip() if hits else None


def close(a, b, tol=REL_TOL):
    return math.isfinite(a) and (abs(a - b) <= tol * abs(b) if b else abs(a) <= 1e-9)


def score_value(gold, text):
    """gold: {"kind": "bool", "value": "yes"|"no"} | {"kind": "pct", "value": fraction} | {"kind": "num", "value": x}."""
    if not text:
        return False
    if gold["kind"] == "bool":
        m = re.match(r"\W*(yes|no)\b", text, re.I)
        return bool(m) and m.group(1).lower() == gold["value"]
    p = parse_number(text)
    if p is None:
        return False
    v, pct = p
    for g in (gold["value"], *gold.get("alt", ())):      # alt: the rounded answer FinQA prints
        if gold["kind"] == "pct":        # '14.5%', '0.145' and '14.5' all state the same percentage
            if close(v / 100, g) or (not pct and close(v, g)):
                return True
        elif close(v, g):
            return True
    return False


def score(task, answer):
    return score_value(task["gold"], answer_line(answer))


def finqa_gold(qa):
    """(gold, reason). Items whose printed answer and executed program disagree beyond rounding are rejected."""
    exe, ans = qa["exe_ans"], str(qa["answer"]).strip()
    if isinstance(exe, str):
        return ({"kind": "bool", "value": exe.lower()}, None) if exe.lower() in ("yes", "no") else (None, "non-numeric program result")
    if not ans:
        return None, "no printed answer"
    p = parse_number(ans)
    if p is None:
        return None, "printed answer not numeric"
    v, pct = p
    core = re.search(_CORE, ans).group(0)
    unit = 10.0 ** -(len(core.split(".")[1]) if "." in core else 0) * 1.001      # one unit in the last printed decimal
    if pct:
        for frac in (exe, exe / 100):
            if abs(frac * 100 - v) <= unit:
                return {"kind": "pct", "value": frac, "alt": [v / 100]}, None
    elif abs(exe - v) <= unit:
        return {"kind": "num", "value": exe, "alt": [v]}, None
    elif abs(exe * 100 - v) <= unit:     # a percentage printed without its sign
        return {"kind": "pct", "value": exe, "alt": [v / 100]}, None
    return None, "printed answer and program disagree"


def table_text(rows):
    return "\n".join(" | ".join(str(c).strip() for c in r) for r in rows)


def finqa_prompt(x):
    return (f"Report excerpt:\n{' '.join(x['pre_text']).strip()}\n\nTable:\n{table_text(x['table'])}\n\n"
            f"{' '.join(x['post_text']).strip()}\n\nQuestion: {x['qa']['question'].strip()}")


def tatqa_prompt(ctx, q):
    para = " ".join(p["text"].strip() for p in sorted(ctx["paragraphs"], key=lambda p: p["order"]))
    unit = {"percent": " Give the answer as a percentage.", "thousand": " Give the answer in thousands.",
            "million": " Give the answer in millions.", "billion": " Give the answer in billions."}.get(q["scale"], "")
    return f"Report excerpt:\n{para}\n\nTable:\n{table_text(ctx['table']['table'])}\n\nQuestion: {q['question'].strip()}{unit}"


def tatqa_gold(q):
    if q["answer_type"] != "arithmetic":
        return None
    a = q["answer"][0] if isinstance(q["answer"], list) and q["answer"] else q["answer"]
    try:
        v = float(str(a).replace(",", "").replace("$", "").replace("%", ""))
    except ValueError:
        return None
    return {"kind": "pct", "value": v / 100} if q["scale"] == "percent" else {"kind": "num", "value": v}


# ---------- regulation text ----------

def cfr_sections(xml_path, part):
    import xml.etree.ElementTree as ET
    out = []
    for div in ET.parse(xml_path).getroot().iter("DIV8"):
        head = " ".join("".join(div.find("HEAD").itertext()).split())
        ps = [" ".join("".join(p.itertext()).split()) for p in div.iter() if p.tag in ("P", "FP", "FP-1", "FP-2", "PSPACE")]
        ps = [p for p in ps if p]
        if ps:
            out.append({"id": f"12 CFR {div.get('N')}", "part": part, "title": head, "paragraphs": ps})
    return out


class BM25:
    """Plain-Python Okapi BM25 (no extra wheel needed)."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf, self.df = [], {}
        for d in docs:
            c = {}
            for w in re.findall(r"[a-z0-9]+", d.lower()):
                c[w] = c.get(w, 0) + 1
            self.tf.append(c)
            for w in c:
                self.df[w] = self.df.get(w, 0) + 1
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)

    def top(self, query, k=3):
        n, scores = len(self.tf), []
        qs = re.findall(r"[a-z0-9]+", query.lower())
        for i, c in enumerate(self.tf):
            s = 0.0
            for w in qs:
                if w in c:
                    idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    s += idf * c[w] * (self.k1 + 1) / (c[w] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append((s, i))
        return [i for s, i in sorted(scores, key=lambda t: (-t[0], t[1]))[:k] if s > 0]
