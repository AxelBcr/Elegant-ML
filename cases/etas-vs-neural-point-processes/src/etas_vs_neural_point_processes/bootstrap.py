"""Circular moving-block bootstrap over test days for the information gain per event, and Holm's procedure."""

import math

import numpy as np

B = 10_000


def day_sums(diff, day, n_days):
    """S_d (sum of per-event differences) and n_d (events) per test day."""
    S = np.bincount(day, weights=diff, minlength=n_days)
    n = np.bincount(day, minlength=n_days).astype(float)
    return S, n


def resample_index(n_days, block, B=B, seed=0):
    """Day indices of B circular moving-block resamples (ceil(D/block) blocks each), shared across comparisons."""
    rng = np.random.default_rng(seed)
    nb = math.ceil(n_days / block)
    starts = rng.integers(0, n_days, (B, nb))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1) % n_days


def gain(S, n, idx=None):
    """Delta = sum S / sum n, for the sample or for each resample."""
    if idx is None:
        return float(S.sum() / n.sum())
    return S[idx].sum(axis=1) / n[idx].sum(axis=1)


def compare(diff, day, n_days, idx):
    """Point estimate, percentile intervals and the one-sided p-value p = (1 + #{Delta* <= 0}) / (B + 1)."""
    S, n = day_sums(diff, day, n_days)
    est = gain(S, n)
    boot = gain(S, n, idx)
    return {
        "delta": est,
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "ci975": [float(np.percentile(boot, 1.25)), float(np.percentile(boot, 98.75))],
        "se": float(boot.std(ddof=1)),
        "p_one_sided": float((1 + np.sum(boot <= 0)) / (len(boot) + 1)),
        "n_events": int(n.sum()),
    }


def compare_unpaired(values, day, n_days, idx, reference):
    """Mean of ``values`` minus a fixed published ``reference``, with the block-bootstrap interval of the mean."""
    r = compare(values - reference, day, n_days, idx)
    r["unpaired"] = True
    return r


def holm(results):
    """C3 decision on two comparisons: match when the smaller p <= 0.0125 and the larger p <= 0.025;
    contradicted when either two-sided 95 % interval lies below 0; inconclusive otherwise."""
    ps = sorted(r["p_one_sided"] for r in results)
    if any(r["ci95"][1] < 0 for r in results):
        return "contradicted"
    if ps[0] <= 0.0125 and ps[1] <= 0.025:
        return "match"
    return "inconclusive"
