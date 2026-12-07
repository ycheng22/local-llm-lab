"""
Generation helper: explicit thinking flag, answer = text after </think>, cross-task batching,
truncation and loop counters. `enable_thinking` has no default on purpose (v1 errata 1).
"""
import hashlib
import json
import re
import time

SYSTEM_PROMPT = ("You are a helpful programming assistant. Write Python code to solve the user's problem. "
                 "Only return the python code inside markdown code blocks.")
TOKEN_CAP = {False: 512, True: 2048}             # PLAN section 6: cap by thinking mode
SAMPLING = {"temperature": 0.7, "top_p": 0.9}    # PLAN section 6: fixed for every arm
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)(?:\n[ \t]*```|\Z)", re.S)


# ---------- text handling ----------

def render(tok, messages, *, enable_thinking: bool) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=bool(enable_thinking))


def code_messages(task):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task["prompt"]}]


def final_answer(text: str, *, enable_thinking: bool):
    """Graded text. Returns (answer, think_closed). In thinking mode an unfinished think block has no answer (None)."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip(), True
    if enable_thinking:
        return None, False
    return text.strip(), True


def extract_code(answer, entry_point=None):
    """Last fenced block that defines `entry_point`, else the last block, else the whole answer when nothing is fenced."""
    if not answer:
        return None
    blocks = [b for _, b in _FENCE.findall(answer)]
    if not blocks:
        return answer if "```" not in answer else answer.replace("```python", "").replace("```", "").strip()
    if entry_point:
        pat = re.compile(rf"^\s*(?:async\s+def|def|class)\s+{re.escape(entry_point)}\b|^{re.escape(entry_point)}\s*=", re.M)
        hits = [b for b in blocks if pat.search(b)]
        if hits:
            return hits[-1].strip("\n")
    return blocks[-1].strip("\n")


def function_only(code):
    """Secondary score (PLAN 12): drops top-level self-tests and usage code; keeps imports, definitions and assignments.
    Returns None when nothing is dropped or the code does not parse."""
    import ast
    try:
        body = ast.parse(code or "").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    ok = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.AugAssign)
    keep = [n for n in body if isinstance(n, ok) or (isinstance(n, ast.Try) and all(isinstance(x, (ast.Import, ast.ImportFrom)) for x in n.body))
            or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    return None if len(keep) == len(body) else ast.unparse(ast.Module(body=keep, type_ignores=[]))


def is_looping(ids, window=240, max_period=80, min_repeats=3) -> bool:
    """True when the tail of a token sequence is one segment repeated (thinking loops of small models)."""
    tail = ids[-window:]
    n = len(tail)
    for p in range(1, max_period + 1):
        if n < p * max(min_repeats, 1) or n < 48:
            break
        span = max(p * min_repeats, 48)
        if n >= span and all(tail[-i] == tail[-i - p] for i in range(1, span - p + 1)):
            return True
    return False


# ---------- model ----------

def load_model(model_dir, *, dtype="float16", device="cuda:0", adapter=None, merge=True, load_in_4bit=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=getattr(torch, dtype))
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=getattr(torch, dtype), device_map={"": device},
                                                 local_files_only=True, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        if merge:
            model = model.merge_and_unload()
    return model.eval(), tok


def eos_ids(model, tok):
    cfg = getattr(model.generation_config, "eos_token_id", None)
    ids = set(cfg) if isinstance(cfg, (list, tuple)) else ({cfg} if cfg is not None else set())
    ids.add(tok.eos_token_id)
    return ids


# ---------- batching ----------

def plan_batches(lengths, n, *, max_rows, mode):
    """Groups request indices into batches of at most max_rows // n prompts.
    mode="padded": sorted by length (little padding). mode="equal_length": only identical token lengths share a batch,
    so no padding at all (the G0 fallback: Qwen3.5 mixes linear and full attention, padding may change outputs)."""
    per = max(1, max_rows // n)
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) >= per or (mode == "equal_length" and lengths[i] != lengths[cur[0]])):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def generate(model, tok, requests, *, enable_thinking: bool, n=1, max_new_tokens=None, greedy=False, seed=1234,
             max_rows=32, batch_mode="padded", sampling=None, on_batch=None, log_every=10, deadline=None):
    """
    requests: [{"id": ..., "messages": [...]}]. Returns (rows, stats); one row per sample, ordered by (request, sample).
    Deterministic given the same requests, batch settings and seed: each batch is seeded from its own request ids.
    on_batch(rows) is called after every batch so results can be written out before any timeout.
    deadline: time.time() value after which no new batch starts (stats["unfinished"] lists the skipped request ids).
    """
    import torch
    cap = max_new_tokens or TOKEN_CAP[bool(enable_thinking)]
    samp = {**SAMPLING, **(sampling or {})}
    texts = [render(tok, r["messages"], enable_thinking=enable_thinking) for r in requests]
    enc = [tok(t, add_special_tokens=False).input_ids for t in texts]
    stop = eos_ids(model, tok)
    dev = next(model.parameters()).device
    batches = plan_batches([len(e) for e in enc], n, max_rows=max_rows, mode=batch_mode)
    out, unfinished = [], []
    t_start, gen_tokens, gen_s = time.time(), 0, 0.0
    for bi, idx in enumerate(batches):
        if deadline and time.time() > deadline:
            unfinished += [requests[i]["id"] for i in idx]
            continue
        h = hashlib.sha256(json.dumps([seed, [str(requests[i]["id"]) for i in idx]]).encode()).digest()
        torch.manual_seed(int.from_bytes(h[:4], "big"))
        L = max(len(enc[i]) for i in idx)
        ids = torch.tensor([[tok.pad_token_id] * (L - len(enc[i])) + enc[i] for i in idx], device=dev)
        att = torch.tensor([[0] * (L - len(enc[i])) + [1] * len(enc[i]) for i in idx], device=dev)
        kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None) if greedy else \
            dict(do_sample=True, temperature=samp["temperature"], top_p=samp["top_p"], top_k=0)
        t0 = time.time()
        with torch.inference_mode():
            g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=cap, num_return_sequences=n,
                               pad_token_id=tok.pad_token_id, **kw)
        dt = time.time() - t0
        gen_s += dt
        rows = []
        for j, seq in enumerate(g[:, L:].tolist()):
            r, k = requests[idx[j // n]], j % n
            cut = next((p for p, t in enumerate(seq) if t in stop), None)
            toks = seq if cut is None else seq[:cut]
            gen_tokens += len(toks)
            text = tok.decode(toks, skip_special_tokens=True)
            ans, closed = final_answer(text, enable_thinking=enable_thinking)
            rows.append({"id": r["id"], "sample": k, "text": text, "answer": ans, "enable_thinking": bool(enable_thinking),
                         "n_prompt": len(enc[idx[j // n]]), "n_tokens": len(toks), "truncated": cut is None,
                         "looping": cut is None and is_looping(toks), "think_closed": closed})
        out += rows
        if on_batch:
            on_batch(rows)
        if log_every and (bi % log_every == 0 or bi == len(batches) - 1):
            el = time.time() - t_start
            print(f"[gen {bi + 1}/{len(batches)}] rows {len(out)} | {gen_tokens / max(gen_s, 1e-9):.0f} tok/s | "
                  f"ETA {el / (bi + 1) * (len(batches) - bi - 1) / 60:.1f} min", flush=True)
    pos = {str(r["id"]): i for i, r in enumerate(requests)}
    out.sort(key=lambda r: (pos[str(r["id"])], r["sample"]))
    m = max(len(out), 1)
    stats = {"n_rows": len(out), "enable_thinking": bool(enable_thinking), "max_new_tokens": cap, "batch_mode": batch_mode,
             "max_rows": max_rows, "greedy": greedy, "n": n, "seed": seed, "sampling": None if greedy else samp,
             "truncated_rate": sum(r["truncated"] for r in out) / m, "loop_rate": sum(r["looping"] for r in out) / m,
             "think_unclosed_rate": sum(not r["think_closed"] for r in out) / m,
             "mean_tokens": gen_tokens / m, "tokens_per_s": gen_tokens / max(gen_s, 1e-9),
             "seconds_per_sample": gen_s / m, "gen_seconds": gen_s, "unfinished": unfinished}
    return out, stats
