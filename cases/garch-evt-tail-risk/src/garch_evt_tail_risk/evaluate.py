"""Backtest statistics: exact binomial test, Christoffersen tests with Monte Carlo p-values, the bootstrap test of
exceedance residuals, block-bootstrap comparison of FZ0 scores, Diebold-Mariano, Holm."""

import numpy as np
from scipy import special, stats


def binom_p(v, n, alpha):
    """Exact two-sided binomial p-value: min(1, 2 min(P(B <= v), P(B >= v)))."""
    return float(min(1.0, 2.0 * min(stats.binom.cdf(v, n, alpha), stats.binom.sf(v - 1, n, alpha))))


def binom_power(n, alpha, level=0.05, mult=1.3):
    """Power of the exact test at `level` against a violation rate mult * alpha."""
    v = np.arange(n + 1)
    p = np.minimum(1.0, 2.0 * np.minimum(stats.binom.cdf(v, n, alpha), stats.binom.sf(v - 1, n, alpha)))
    return float(stats.binom.pmf(v[p <= level], n, min(1.0, mult * alpha)).sum())


def holm(p):
    """Holm step-down adjusted p-values (NaN entries are left out of the family)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m = order.size
    running = 0.0
    for j, i in enumerate(order):
        running = max(running, min(1.0, (m - j) * p[i]))
        out[i] = running
    return out


def lr_from_counts(n00, n01, n10, n11, V, T, alpha):
    """LR_uc, LR_ind, LR_cc of Christoffersen (1998) from transition counts, with 0 ln 0 = 0 and pi = V/T."""
    xl = special.xlogy
    pi = V / T
    ll_alpha = xl(T - V, 1 - alpha) + xl(V, alpha)
    ll_pi = xl(T - V, 1 - pi) + xl(V, pi)
    lr_uc = -2.0 * (ll_alpha - ll_pi)
    pi0 = np.divide(n01, n00 + n01, out=np.zeros_like(n01, dtype=float), where=(n00 + n01) > 0)
    pi1 = np.divide(n11, n10 + n11, out=np.zeros_like(n11, dtype=float), where=(n10 + n11) > 0)
    ll_null = xl(n00 + n10, 1 - pi) + xl(n01 + n11, pi)
    ll_alt = xl(n00, 1 - pi0) + xl(n01, pi0) + xl(n10, 1 - pi1) + xl(n11, pi1)
    lr_ind = np.maximum(-2.0 * (ll_null - ll_alt), 0.0)
    return lr_uc, lr_ind, lr_uc + lr_ind


def counts(hits):
    h = np.asarray(hits, dtype=bool)
    a, b = h[:-1], h[1:]
    return (int(np.sum(~a & ~b)), int(np.sum(~a & b)), int(np.sum(a & ~b)), int(np.sum(a & b)),
            int(h.sum()), int(h.size))


def christoffersen(hits, alpha):
    n00, n01, n10, n11, V, T = counts(hits)
    return tuple(float(v) for v in lr_from_counts(np.float64(n00), np.float64(n01), np.float64(n10),
                                                   np.float64(n11), V, T, alpha))


def christoffersen_null(T, alpha, rng, reps=9999):
    """LR_ind and LR_cc of `reps` i.i.d. Bernoulli(alpha) sequences of length T, simulated through geometric gaps
    between hits (only transition counts matter). Simulate once per (T, alpha) and reuse."""
    m = int(np.ceil(T * alpha + 10 * np.sqrt(T * alpha) + 20))
    gaps = rng.geometric(alpha, size=(reps, m))
    pos = np.cumsum(gaps, axis=1)
    while np.any(pos[:, -1] <= T):
        extra = rng.geometric(alpha, size=(reps, m))
        pos = np.concatenate([pos, pos[:, -1:] + np.cumsum(extra, axis=1)], axis=1)
        gaps = np.concatenate([gaps, extra], axis=1)
    inside = pos <= T
    V = inside.sum(axis=1).astype(float)
    n11 = (inside[:, 1:] & (gaps[:, 1:] == 1)).sum(axis=1).astype(float)
    first = (pos[:, 0] == 1).astype(float)
    last = np.any(pos == T, axis=1).astype(float)
    n01 = V - n11 - first
    n10 = V - n11 - last
    n00 = (T - 1) - n01 - n10 - n11
    _, lr_ind, lr_cc = lr_from_counts(n00, n01, n10, n11, V, T, alpha)
    return lr_ind, lr_cc


def mc_p(stat, null):
    """Monte Carlo p-value (Dufour 2006): (1 + #{null >= stat}) / (N + 1)."""
    return float((1 + np.sum(null >= stat - 1e-12)) / (null.size + 1))


def es_boot_p(r, rng, reps=9999):
    """One-sided bootstrap test of mean 0 against mean > 0 (Efron and Tibshirani 1993, p. 224): centre the
    exceedance residuals, resample, compare studentised means."""
    r = np.asarray(r, dtype=float)
    n = r.size
    if n < 3:
        return np.nan
    sd = r.std(ddof=1)
    t_obs = r.mean() / (sd / np.sqrt(n))
    b = (r - r.mean())[rng.integers(0, n, size=(reps, n))]
    t_star = b.mean(axis=1) / (b.std(axis=1, ddof=1) / np.sqrt(n))
    return float((1 + np.sum(t_star >= t_obs)) / (reps + 1))


def block_starts(n, L, reps, rng):
    """Moving-block bootstrap on n dates: n // L full blocks plus one partial block, same draws for all statistics."""
    nb, rem = divmod(n, L)
    lens = np.full(nb + (rem > 0), L)
    if rem:
        lens[-1] = rem
    starts = rng.integers(0, n - L + 1, size=(reps, lens.size))
    return starts, lens


def block_boot(d, starts, lens):
    """d: (units, n) daily score differences on the union calendar, NaN where a unit has no test day.

    Returns the statistic (equal-weight mean over units of per-unit means) and its bootstrap draws."""
    d = np.atleast_2d(d)
    D = np.nan_to_num(d)
    C = (~np.isnan(d)).astype(float)
    csD = np.concatenate([np.zeros((d.shape[0], 1)), np.cumsum(D, axis=1)], axis=1)
    csC = np.concatenate([np.zeros((d.shape[0], 1)), np.cumsum(C, axis=1)], axis=1)
    ends = starts + lens
    sums = (csD[:, ends] - csD[:, starts]).sum(axis=2)
    cnts = (csC[:, ends] - csC[:, starts]).sum(axis=2)
    stat = np.mean(D.sum(axis=1) / C.sum(axis=1))
    return float(stat), np.mean(sums / cnts, axis=0)


def boot_summary(stat, draws, level=0.90):
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    p = min(1.0, 2.0 * min(np.mean(draws <= 0), np.mean(draws >= 0)))
    return {"mean": stat, "lo": float(lo), "hi": float(hi), "half_width": float((hi - lo) / 2), "p": float(p)}


def dm_t(d, lags=20):
    """Diebold-Mariano t-statistic with a Newey-West (Bartlett) long-run variance."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = d.size
    e = d - d.mean()
    s = e @ e / n
    for lag in range(1, lags + 1):
        s += 2.0 * (1.0 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return float(d.mean() / np.sqrt(s / n))
