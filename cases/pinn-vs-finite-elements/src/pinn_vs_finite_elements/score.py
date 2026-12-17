"""The comparison statistics: FEM time to reach an error, dominance ratios, convergence slopes, Richardson estimates."""

import math

import numpy as np
from scipy import stats


def fem_time_to(e, fem_e, fem_t):
    """T_F(e) = min{t_i : e_i <= e}, or None when every FEM error lies above e."""
    ok = np.asarray(fem_e) <= e
    return float(np.min(np.asarray(fem_t)[ok])) if ok.any() else None


def log_ratio(t, e, fem_e, fem_t):
    """log10(t / T_F(e)); -inf when the state lies below every FEM error (undominated)."""
    T = fem_time_to(e, fem_e, fem_t)
    return -math.inf if T is None else math.log10(t / T)


def dominance(states, fem_e, fem_t):
    """L = min over states of log10(t / T_F(e)), and the state attaining it; NaN errors (diverged runs) are skipped."""
    best, arg = math.inf, None
    for s in states:
        if not math.isfinite(s["e"]):
            continue
        v = log_ratio(s["t"], s["e"], fem_e, fem_t)
        if v < best:
            best, arg = v, s
    return best, arg


def reading(L):
    return "dominated" if L >= 0.3 else ("tie zone" if L > -0.3 else "contradicted")


def slope(h, e):
    """Least-squares slope of log10 e on log10 h with its 95 % confidence interval."""
    r = stats.linregress(np.log10(h), np.log10(e))
    q = stats.t.ppf(0.975, len(h) - 2) * r.stderr if len(h) > 2 else math.nan
    return float(r.slope), (float(r.slope - q), float(r.slope + q))


def rel_norm(a, b, ac=False):
    """Relative l2 distance as the judged error measures it (AC: mean over the output times)."""
    if ac:
        return float(np.mean(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)))
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def richardson(u_h, u_h2, p, ac=False):
    """Estimated error of u_h from u_h and u_{h/2}: 2^p / (2^p - 1) * |u_h - u_{h/2}| / |u_{h/2}|."""
    return 2**p / (2**p - 1) * rel_norm(u_h, u_h2, ac)
