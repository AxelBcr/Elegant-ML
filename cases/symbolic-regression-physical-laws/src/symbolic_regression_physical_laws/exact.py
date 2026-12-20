"""Exact recovery: SRBench's symbolic check (Definition 4.1), the numeric check, the strict rule (A11), constant
snapping (A12), the scorer audit forms, and a process pool that kills slow sympy checks.

The symbolic check ports SRBench at commit 2aabbb60: `experiment/symbolic_utils.py` (`round_floats`, `get_sym_model`,
`clean_pred_model`, PLOG and PSQRT) and `experiment/assess_symbolic_model.py` (the r2_test > 0.5 gate, sym_diff,
sym_frac, the conditional simplify), then `postprocessing/collate_groundtruth_results.py` (any of the three flags, and a
simplified model that is neither missing, "0" nor "nan"). Variables are x0..x{d-1} on both sides.

SRBench (https://github.com/cavalab/srbench) is GPL-3.0, so this case folder is GPL-3.0 too (see its LICENSE).
"""

import json
import math
import multiprocessing as mp
import queue
import time

import numpy as np
import sympy as sp
from sympy import Float, Integer, Symbol, preorder_traversal, simplify
from sympy.parsing.sympy_parser import parse_expr

PI_STR = "3.1415926535"
SCORE_TIMEOUT = 120.0  # s per formula: SRBench's two simplifications at 60 s each, enforced on the whole check


def round_floats(ex1):
    ex2 = ex1
    for a in preorder_traversal(ex1):
        if isinstance(a, Float):
            if abs(a) < 0.0001:
                ex2 = ex2.subs(a, Integer(0))
            else:
                ex2 = ex2.subs(a, Float(round(a, 3), 3))
    return ex2


def PLOG(x, base=None):
    if isinstance(x, sp.Float) and x < 0:
        x = sp.Abs(x)
    return sp.log(x, base) if base else sp.log(x)


def PSQRT(x):
    if isinstance(x, sp.Float) and x < 0:
        return sp.sqrt(sp.Abs(x))
    return sp.sqrt(x)


def xsyms(d):
    return {f"x{j}": Symbol(f"x{j}") for j in range(d)}


def true_model(law):
    """SRBench's get_sym_model: 'pi' replaced by 3.1415926535 in the string, parsed, floats rounded."""
    assert not any("pi" in f for f in law.features), law.features
    local = {f: Symbol(f"x{j}") for j, f in enumerate(law.features)}
    return round_floats(parse_expr(law.formula.replace("pi", PI_STR), local_dict=local))


def clean_model(model_str, d):
    """SRBench's clean_pred_model for a sympy string in x0..x{d-1}: PLOG, PSQRT, pi, round, simplify(ratio=1)."""
    s = model_str.strip().replace("^", "**")
    s = s.replace("log", "PLOG").replace("sqrt", "PSQRT").replace("pi", PI_STR)
    local = xsyms(d)
    local.update({"PLOG": PLOG, "PSQRT": PSQRT})
    return simplify(round_floats(parse_expr(s, local_dict=local)), ratio=1)


def assess(model_str, law, r2_in, seed=0):
    """Flags of SRBench's assessment and the resulting hit (lenient, Definition 4.1) and strict hit (A11)."""
    from sympy.core.random import seed as sympy_seed

    sympy_seed(seed)  # is_constant() evaluates at random points; fixed here for reruns
    r = {"simplified": None, "error_zero": False, "error_const": False, "frac_const": False, "exception": None}
    try:
        truth = true_model(law)
        cleaned = clean_model(model_str, law.d)
        r["simplified"] = str(cleaned)
        if not r2_in > 0.5:
            raise ValueError("Model isnt accurate enough to check")
        sym_diff = round_floats(truth - cleaned)
        sym_frac = round_floats(cleaned / truth)
        if not sym_diff.is_constant() or sym_frac.is_constant():
            sym_diff = round_floats(simplify(sym_diff, ratio=1))
        r["error_zero"] = str(sym_diff) == "0"
        r["error_const"] = bool(sym_diff.is_constant())
        r["frac_const"] = bool(sym_frac.is_constant())
    except Exception as ex:  # SRBench counts any failure as a miss
        r["exception"] = f"{type(ex).__name__}: {ex}"[:300]
    valid = r["simplified"] not in (None, "0", "nan")
    r["hit"] = bool(valid and (r["error_zero"] or r["error_const"] or r["frac_const"]))
    r["strict"] = bool(valid and r["error_zero"])
    return r



def evaluate(model_str, X):
    """Values of a formula string in x0..x{d-1} on rows X; non-finite values stay as nan/inf."""
    d = X.shape[1]
    expr = parse_expr(model_str, local_dict=xsyms(d))
    fn = sp.lambdify([Symbol(f"x{j}") for j in range(d)], expr, "numpy")
    with np.errstate(all="ignore"):
        v = np.asarray(fn(*X.T), dtype=complex)
    out = np.where(np.abs(v.imag) > 0, np.nan, v.real)
    return np.broadcast_to(out, (X.shape[0],)).astype(float)


def r2(y, yhat):
    if not np.all(np.isfinite(yhat)):
        return -np.inf
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2))


def numeric_check(f, fh, tol=1e-3):
    """Hit when the relative SD of f - fh (scaled by RMS(f)) or of fh / f is below tol, fh not constant."""
    if not np.all(np.isfinite(fh)) or np.ptp(fh) == 0:
        return False, np.inf
    d = np.std(f - fh) / np.sqrt(np.mean(f ** 2))
    with np.errstate(all="ignore"):
        ratio = fh / f
    q = np.std(ratio) / abs(np.mean(ratio)) if np.all(np.isfinite(ratio)) and np.mean(ratio) != 0 else np.inf
    m = float(min(d, q))
    return m < tol, m


def numeric_points(law, e, n=1_000):
    """The numeric check's 2,000 points: 1,000 in the training box and 1,000 in the extrapolation box."""
    from .data import stream

    g = stream(e, 0, 4)
    a, b = law.ext_box()
    return np.vstack([g.uniform(law.lo, law.hi, size=(n, law.d)), g.uniform(a, b, size=(n, law.d))])



def snap_value(c, rel=0.01, qmax=12):
    """The first (p/q) pi^k within rel of c, q = 1..qmax in order, k in {-1, 0, 1}, p a nonzero integer; within
    one q the smallest relative error wins. None when no such value exists."""
    if c == 0 or not math.isfinite(c):
        return None
    for q in range(1, qmax + 1):
        best = None
        for k in (-1, 0, 1):
            m = math.pi ** k / q
            p = round(c / m)
            if p == 0:
                continue
            err = abs(p * m - c) / abs(c)
            if err <= rel and (best is None or err < best[0]):
                best = (err, p, k)
        if best:
            return sp.Rational(best[1], q) * sp.pi ** best[2]
    return None


def snap(model_str, d):
    """The formula with each float constant snapped (A12); pi is kept symbolic here and becomes 3.1415926535 in the
    scorer, as in the truth."""
    expr = parse_expr(model_str, local_dict=xsyms(d))
    reps = {a: v for a in expr.atoms(sp.Float) if (v := snap_value(float(a))) is not None}
    return str(expr.xreplace(reps))



def _f32(c, digits):
    v = np.float32(float(c))
    return float(f"{float(v):.{digits}g}") if digits else float(str(v))


def _f32_ulp(c):
    v = np.float32(float(c))
    return float(str(np.nextafter(v, np.float32(np.inf), dtype=np.float32)))


def constants_as_floats(expr, conv):
    """Every numeric constant outside exponents written as one Float through conv. Exponents and coefficients of
    +-1 stay exact: PySR builds those from operators (x*x, a - b), with no constant node."""
    if expr.is_number:
        return sp.Float(conv(expr))
    if expr.is_Pow:
        return sp.Pow(constants_as_floats(expr.base, conv), expr.exp)
    if expr.is_Mul or expr.is_Add:
        c, rest = expr.as_independent(*expr.free_symbols, as_Add=expr.is_Add)
        terms = rest.args if rest.func == expr.func else (rest,)
        if expr.is_Add:
            head = [sp.Float(conv(c))] if c != 0 else []
        else:
            head = [] if c == 1 else [c] if c == -1 else [sp.Float(conv(c))]
        return expr.func(*head, *(constants_as_floats(a, conv) for a in terms))
    if expr.args:
        return expr.func(*(constants_as_floats(a, conv) for a in expr.args))
    return expr


def audit_forms(law):
    """The law written as PySR would print it: constants at 5 significant digits of their float32 value (PySR's
    print_precision), at full float32 precision, and one float32 step above; plus the review's constant-free I.15.3x."""
    expr = law.expr()
    forms = {
        "pysr_5_digits": str(constants_as_floats(expr, lambda c: _f32(c, 5))),
        "float32": str(constants_as_floats(expr, lambda c: _f32(c, None))),
        "float32_next": str(constants_as_floats(expr, _f32_ulp)),
    }
    if law.name == "feynman_I_15_3x":  # x, u, c, t -> x0, x1, x2, x3
        forms["constant_free"] = "x2*(x0 - x1*x3)/sqrt(x2*x2 - x1*x1)"
    return forms



def score_task(model_str, law_name, r2_in):
    from .laws import all_laws

    return assess(model_str, all_laws()[law_name], r2_in)


def _worker(inq, outq):
    while True:
        item = inq.get()
        if item is None:
            return
        i, args = item
        try:
            res = score_task(*args)
        except Exception as ex:
            res = {"hit": False, "strict": False, "exception": f"{type(ex).__name__}: {ex}"[:300]}
        outq.put((i, res))


def run_pool(tasks, workers=8, timeout=SCORE_TIMEOUT):
    """score_task(*t) for each t in tasks in worker processes; a task over `timeout` seconds is killed and counted
    as a miss with timeout=True."""
    if not tasks:
        return []
    ctx = mp.get_context("spawn")
    outq = ctx.Queue()
    results = [None] * len(tasks)
    todo = list(range(len(tasks)))[::-1]

    def new_slot():
        q = ctx.Queue()
        p = ctx.Process(target=_worker, args=(q, outq), daemon=True)
        p.start()
        return {"p": p, "q": q, "task": None, "t0": 0.0}

    slots = [new_slot() for _ in range(min(workers, len(tasks)))]
    left = len(tasks)
    while left:
        for s in slots:
            if s["task"] is None and todo:
                s["task"] = todo.pop()
                s["t0"] = time.perf_counter()
                s["q"].put((s["task"], tasks[s["task"]]))
        try:
            i, res = outq.get(timeout=0.5)
            if results[i] is None:
                res["seconds"] = round(time.perf_counter() - next(s["t0"] for s in slots if s["task"] == i), 2)
                results[i] = res
                left -= 1
            for s in slots:
                if s["task"] == i:
                    s["task"] = None
        except queue.Empty:
            pass
        for k, s in enumerate(slots):
            if s["task"] is not None and time.perf_counter() - s["t0"] > timeout:
                results[s["task"]] = {"hit": False, "strict": False, "timeout": True, "seconds": timeout,
                                      "exception": "timeout"}
                left -= 1
                s["p"].kill()
                slots[k] = new_slot()
    for s in slots:
        s["q"].put(None)
    for s in slots:
        s["p"].join(timeout=5)
    return results


class ScoreCache:
    """Scores keyed by law, gate outcome and formula string, kept in data/cache/scores.json between runs."""

    def __init__(self, path):
        self.path = path
        self.d = json.loads(path.read_text()) if path.exists() else {}

    @staticmethod
    def key(model_str, law_name, r2_in):
        return f"{law_name}|{int(r2_in > 0.5)}|{model_str}"

    def score(self, items, workers=8):
        """items: list of (model_str, law_name, r2_in); returns their score dicts in order."""
        keys = [self.key(*it) for it in items]
        need = sorted({k: it for k, it in zip(keys, items) if k not in self.d}.items())
        if need:
            for (k, _), res in zip(need, run_pool([it for _, it in need], workers)):
                self.d[k] = res
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.d))
        return [self.d[k] for k in keys]
