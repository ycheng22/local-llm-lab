"""Code-set conversion (Phase 1.1). Reference code runs only through the verifier sandbox."""
import ast
import gzip
import json
import math
import re

from .codec import decode, encode
from .verifier import compare

# ---- EvalPlus (Apache-2.0): per-task input conversions and oracles, reproduced from evalplus 26d6d00 ----
NOT_NONE = {"check_str", "text_match_three", "text_starta_endb"}
SET_EQ = {"similar_elements", "find_char_long", "common_in_nested_lists", "extract_singly", "larg_nnum", "intersection_array",
          "find_dissimilar", "Diff"}
_T1 = {2, 116, 132, 143, 222, 261, 273, 394, 399, 421, 424, 429, 470, 560, 579, 596, 616, 630, 726, 740, 744, 809}
_T2 = {63, 64, 70, 94, 120, 237, 272, 299, 400, 409, 417, 438, 473, 614, 780}


def mbpp_inputs(tid, inputs):
    if tid in _T1:
        return [[tuple(x) for x in inp] for inp in inputs]
    if tid in _T2:
        return [[[tuple(x) for x in xs] for xs in inp] for inp in inputs]
    if tid in {75, 413, 444, 753}:
        return [[[tuple(x) for x in inp[0]]] + [inp[1]] for inp in inputs]
    if tid in {106, 750}:
        return [[inp[0]] + [tuple(inp[1])] for inp in inputs]
    if tid == 115:
        return [[[set(i) if isinstance(i, list) and len(i) else {} for i in inp[0]]] for inp in inputs]
    if tid == 124:
        return [(float(inp[0]), complex(inp[1])) for inp in inputs]
    if tid in {250, 405, 446, 617, 720, 763, 808}:
        return [[tuple(inp[0])] + [inp[1]] for inp in inputs]
    if tid in {259, 401, 445}:
        return [[tuple(tuple(x) for x in xs) for xs in inp] for inp in inputs]
    if tid == 278:
        m = [[[tuple(i) if isinstance(i, list) else i for i in inp[0]]] for inp in inputs]
        return [[tuple(x) for x in inp] for inp in m]
    if tid == 307:
        return [[tuple(inp[0])] + [inp[1], inp[2]] for inp in inputs]
    if tid == 722:
        return [[{k: tuple(v) for k, v in inp[0].items()}] + inp[1:] for inp in inputs]
    if tid == 252:
        return [[complex(inp[0])] for inp in inputs]
    if tid in {580, 615, 791}:
        def f(x):
            return tuple(f(i) for i in x) if isinstance(x, list) else x
        return [f(inp) for inp in inputs]
    return inputs


def is_floats(x):
    return isinstance(x, float) or (isinstance(x, (list, tuple)) and len(x) > 0 and all(isinstance(i, float) for i in x))


def surface_area(b, h):
    return round(b ** 2 + 4 * (b * math.sqrt((b / 2) ** 2 + h ** 2)) / 2)


def digit_distance(a, b):
    a, b = str(a), str(b)
    n = max(len(a), len(b))
    return sum(abs(int(x) - int(y)) for x, y in zip(a.zfill(n), b.zfill(n)))


CODE_PROMPT = "Write a Python function to solve the following problem:\n{text}\n\nYour function must satisfy this example:\n{ex}"
HE_PROMPT = "Complete the following Python function. Return the complete function, including its imports.\n```python\n{p}\n```"


def load_mbpp_plus(path):
    for t in map(json.loads, gzip.open(path, "rt", encoding="utf-8")):
        tid = int(t["task_id"].split("/")[1])
        body = t["prompt"].strip().strip('"').strip()
        i = body.index("\nassert")
        text, ex = body[:i].strip(), body[i + 1:].strip()
        yield {"id": f"mbppplus_{tid}", "source": "mbppplus", "entry_point": t["entry_point"], "text": text,
               "prompt": CODE_PROMPT.format(text=text, ex=ex), "reference": t["canonical_solution"].strip("\n"), "n_visible": 1,
               "_inputs": list(mbpp_inputs(tid, t["base_input"])) + list(mbpp_inputs(tid, t["plus_input"])),
               "n_base": len(t["base_input"]), "_atol": t["atol"]}


def load_humaneval_plus(path):
    for t in map(json.loads, gzip.open(path, "rt", encoding="utf-8")):
        yield {"id": t["task_id"].replace("HumanEval/", "humanevalplus_"), "source": "humanevalplus", "entry_point": t["entry_point"],
               "text": t["prompt"], "prompt": HE_PROMPT.format(p=t["prompt"].strip("\n")), "reference": t["prompt"] + t["canonical_solution"],
               "n_visible": 0, "_inputs": t["base_input"] + t["plus_input"], "n_base": len(t["base_input"]), "_atol": t["atol"]}


MAX_CALL_S = 0.5


def build_evalplus(t, verifier, ref_timeout=240):
    """
    Expected values come from running the reference in the sandbox. Returns (task, dropped, problem).
    Single inputs are dropped (and listed) when the reference cannot finish them inside the sandbox limits, its output is too
    large to transfer, the call takes over MAX_CALL_S, or the reference fails its own oracle. Tasks are kept.
    """
    name = t["entry_point"]
    calls, atol0 = [], t.pop("_atol")
    for a in t.pop("_inputs"):
        c = {"args": encode(list(a))}
        if t["source"] == "mbppplus":
            if name in NOT_NONE:
                c.update(cmp="not_none", wrap="not_none")
            elif name in SET_EQ:
                c["cmp"] = "set_eq"
            elif name == "are_equivalent":
                c["cmp"] = "any"
            elif name == "sum_div":
                c["alt"] = [0]
            elif name == "surface_Area":
                c["alt"] = [surface_area(*a)]
            elif name == "digit_distance_nums":
                c["alt"] = [digit_distance(*a)]
        elif name == "find_zero":
            c["cmp"] = "poly"
        calls.append(c)
    # Chunks, so one huge output cannot use up the transfer cap of the whole task.
    by = {}
    for lo in range(0, len(calls), 25):
        recs, _, _ = verifier._run({"entry_point": name, "calls": calls[lo:lo + 25]}, t["reference"], ref_timeout)
        for r in recs:
            if isinstance(r, dict) and "i" in r:
                by[lo + r["i"]] = r
    dropped, kept, expected = [], [], []
    for i, c in enumerate(calls):
        r = by.get(i, {})
        why = None if "v" in r else (r.get("err") or "no output within limits")
        if not why and r["t"] > MAX_CALL_S:
            why = "slow reference call"
        if not why and len(json.dumps(r["v"])) > 200_000:
            why = "output over 200 kB"
        if why:
            dropped.append({"i": i, "why": why, "base": i < t["n_base"]})
            continue
        v = decode(r["v"])
        if c.get("cmp") == "not_none":
            v = v if isinstance(v, bool) else v is not None
        atol = atol0 or (1e-6 if is_floats(v) else 0)
        if atol:
            c["atol"] = atol
        if not compare(v if c.get("cmp") != "not_none" else decode(r["v"]), v, c.get("cmp", "eq"), atol, (),
                       decode(c["args"]) if c.get("cmp") == "poly" else None):
            dropped.append({"i": i, "why": "reference fails its own oracle", "base": i < t["n_base"]})
            continue
        kept.append(c)
        expected.append(encode(v))
    t["n_base"] -= sum(d["base"] for d in dropped)
    if t["n_visible"] and dropped and dropped[0]["i"] == 0:
        return None, dropped, {"id": t["id"], "why": "visible example dropped"}
    if len(kept) < 3:
        return None, dropped, {"id": t["id"], "why": "fewer than 3 inputs left"}
    t.update(calls=kept, expected=expected)
    return t, dropped, None


# ---- assert-style tests (MBPP full, OpenCodeInstruct) ----

def parse_assert(src, names):
    """`assert f(..) == literal` (or a bare/negated call) -> (expr, value). None when the form is not supported."""
    try:
        tree = ast.parse(src.strip())
    except (SyntaxError, ValueError):
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None

    def is_call(n):
        return isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names
    t = tree.body[0].test
    if is_call(t):
        return ast.unparse(t), True
    if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not) and is_call(t.operand):
        return ast.unparse(t.operand), False
    if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], (ast.Eq, ast.Is)):
        if not any(is_call(n) for n in ast.walk(t.left)):
            return None
        try:
            return ast.unparse(t.left), ast.literal_eval(t.comparators[0])
        except (ValueError, SyntaxError, TypeError, MemoryError):
            return None
    return None


def assert_task(tid, source, text, tests, code, n_visible=1):
    """Returns (task, reason). The first test is the visible example, as in MBPP+."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None, "reference syntax"
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    parsed = [parse_assert(s, names) for s in tests]
    if any(p is None for p in parsed):
        return None, "unsupported test form"
    if len(parsed) < 2:
        return None, "fewer than 2 tests"
    entry = next(n.func.id for n in ast.walk(ast.parse(parsed[0][0]))
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names)
    if not all(re.search(rf"\b{re.escape(entry)}\(", e) for e, _ in parsed):
        return None, "tests call different functions"
    calls, expected = [], []
    for e, v in parsed:
        c = {"expr": e}
        if is_floats(v):
            c["atol"] = 1e-6
        calls.append(c)
        try:
            expected.append(encode(v))
        except Exception:
            return None, "unencodable expected value"
    return {"id": tid, "source": source, "entry_point": entry, "text": text, "prompt": CODE_PROMPT.format(text=text, ex=tests[0].strip()),
            "reference": code.strip("\n"), "n_visible": n_visible, "calls": calls, "expected": expected}, None


# ---- leakage ----

def norm_text(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def grams(s, n=13):
    w = norm_text(s).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
