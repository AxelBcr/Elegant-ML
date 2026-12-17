"""Quantile grids: pinball loss, conformal calibration (CQR), rearrangement and inverse transform sampling."""

import numpy as np

LEVELS = np.r_[0.01, 0.025, np.round(np.arange(0.05, 0.951, 0.05), 2), 0.975, 0.99]  # 23 levels of pipeline A
C1_LEVELS = np.round(np.arange(0.05, 0.951, 0.05), 2)  # the 19 levels of the C1 statistic


def pinball(q: np.ndarray, y: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Pinball loss of quantile forecasts q (..., levels) for outcomes y (...)."""
    diff = y[..., None] - q
    return np.maximum(tau * diff, (tau - 1) * diff)


def conformal_offsets(q_cal: np.ndarray, y_cal: np.ndarray, scale: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """One-sided CQR per level (Romano et al. 2019, Theorem 2): the ceil(tau (n + 1))-th smallest scaled score
    E = (y - q_tau) / scale, so that P(y <= q_tau + E_tau scale) >= tau.  q_cal: (n, levels)."""
    E = np.sort((y_cal[:, None] - q_cal) / scale[:, None], axis=0)
    n = len(E)
    k = np.minimum(np.ceil(levels * (n + 1)).astype(int), n) - 1
    return E[k, np.arange(len(levels))]


def two_sided_offsets(q_lo, q_hi, y, scale, coverage):
    """Two-sided CQR (Romano et al. 2019, Theorem 1) for one central interval; returns the common widening."""
    E = np.sort(np.maximum(q_lo - y, y - q_hi) / scale)
    n = len(E)
    return E[min(int(np.ceil(coverage * (n + 1))), n) - 1]


def rearrange(q: np.ndarray) -> np.ndarray:
    """Monotone rearrangement of a quantile grid (Chernozhukov, Fernandez-Val, Galichon): sort the levels."""
    return np.sort(q, axis=-1)


def inverse_sample(grid: np.ndarray, levels: np.ndarray, u: np.ndarray, tail: str = "exp") -> np.ndarray:
    """Draws from the distribution whose quantiles at `levels` are `grid` (..., n_levels), for uniforms u (..., S).

    Linear between levels; below the lowest level its value; above the top level an exponential tail matching the last
    segment's slope in log(1 - u) ('exp'), or the top value ('clamp').  Demand is clamped at 0.
    """
    k = np.clip(np.searchsorted(levels, u), 1, len(levels) - 1)
    lo, hi = levels[k - 1], levels[k]
    g_lo = np.take_along_axis(grid, k - 1, axis=-1)
    g_hi = np.take_along_axis(grid, k, axis=-1)
    w = np.clip((u - lo) / (hi - lo), 0.0, 1.0)
    out = g_lo + w * (g_hi - g_lo)
    top = u > levels[-1]
    if tail == "exp" and top.any():
        slope = (grid[..., -1] - grid[..., -2]) / np.log((1 - levels[-2]) / (1 - levels[-1]))
        extra = slope[..., None] * np.log((1 - levels[-1]) / (1 - u))
        out = np.where(top, out + np.maximum(extra, 0.0), out)
    return np.maximum(out, 0.0)


def grid_cdf(grid: np.ndarray, levels: np.ndarray, y: np.ndarray) -> np.ndarray:
    """PIT of y under a monotone grid (rows, n_levels): linear between levels, the middle of a flat step when y
    equals several grid values (zero demand), and the middle of the outer interval outside the grid."""
    out = np.empty(len(y))
    for i, (g, v) in enumerate(zip(grid, y)):
        below, above = np.searchsorted(g, v, "left"), np.searchsorted(g, v, "right")
        if above > below:
            out[i] = 0.5 * (levels[below] + levels[above - 1])
        else:
            out[i] = np.interp(v, g, levels, left=levels[0] / 2, right=(1 + levels[-1]) / 2)
    return out
