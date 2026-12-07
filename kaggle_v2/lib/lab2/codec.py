"""
Tagged JSON encoding for plain Python values. Used to move test inputs into the candidate process and
candidate outputs back, without pickle: decoding can only ever produce builtin types.

The same source is embedded in the candidate driver (verifier.py), so keep it dependency-free.
"""
MAX_DEPTH = 60
MAX_NODES = 400_000
BIG_INT = 1 << 60


class Unencodable(Exception):
    pass


def encode(x, _d=0, _n=None):
    _n = _n if _n is not None else [0]
    _n[0] += 1
    if _d > MAX_DEPTH or _n[0] > MAX_NODES:
        raise Unencodable("too large")
    if x is None or x is True or x is False:
        return x
    if type(x).__module__ == "numpy":                      # numpy scalars/arrays -> builtin equivalents
        x = x.tolist()
        return encode(x, _d + 1, _n)
    if isinstance(x, bool):
        return bool(x)
    if isinstance(x, int):
        x = int(x)
        return x if -BIG_INT < x < BIG_INT else {"!": "i", "v": hex(x)}
    if isinstance(x, float):
        x = float(x)
        if x != x or x in (float("inf"), float("-inf")):
            return {"!": "f", "v": repr(x)}
        return x
    if isinstance(x, str):
        return str(x)
    if isinstance(x, complex):
        return {"!": "c", "v": [encode(x.real), encode(x.imag)]}
    if isinstance(x, (bytes, bytearray)):
        return {"!": "b", "v": bytes(x).hex()}
    if isinstance(x, list):
        return [encode(v, _d + 1, _n) for v in x]
    if isinstance(x, tuple):
        return {"!": "t", "v": [encode(v, _d + 1, _n) for v in x]}
    if isinstance(x, (set, frozenset)):
        return {"!": "s", "v": [encode(v, _d + 1, _n) for v in x]}
    if isinstance(x, dict):                                # also Counter, defaultdict, OrderedDict
        return {"!": "d", "v": [[encode(k, _d + 1, _n), encode(v, _d + 1, _n)] for k, v in x.items()]}
    if type(x).__module__ == "collections" and type(x).__name__ == "deque":
        return [encode(v, _d + 1, _n) for v in x]
    if type(x).__name__ in ("map", "filter", "zip", "generator", "range", "dict_keys", "dict_values",
                            "dict_items", "list_iterator", "reversed", "list_reverseiterator", "enumerate"):
        out = []                                           # lazy results: materialise, tagged as an iterator
        for v in x:
            out.append(v)
            if len(out) > MAX_NODES:
                raise Unencodable("iterator too long")
        return {"!": "it", "v": [encode(v, _d + 1, _n) for v in out]}
    raise Unencodable("unsupported type " + type(x).__name__)


class Iter(list):
    """A lazily produced sequence. Equal only to another iterator result, not to a list (as in Python)."""


def decode(x, _d=0):
    if _d > 2 * MAX_DEPTH:
        raise Unencodable("too deep")
    if isinstance(x, list):
        return [decode(v, _d + 1) for v in x]
    if not isinstance(x, dict):
        return x
    t, v = x.get("!"), x.get("v")
    if t == "i":
        return int(v, 16)
    if t == "f":
        return float(v)
    if t == "c":
        return complex(decode(v[0]), decode(v[1]))
    if t == "b":
        return bytes.fromhex(v)
    if t == "t":
        return tuple(decode(e, _d + 1) for e in v)
    if t == "s":
        return set(decode(e, _d + 1) for e in v)
    if t == "d":
        return {decode(k, _d + 1): decode(e, _d + 1) for k, e in v}
    if t == "it":
        return Iter(decode(e, _d + 1) for e in v)
    raise Unencodable("bad tag")
