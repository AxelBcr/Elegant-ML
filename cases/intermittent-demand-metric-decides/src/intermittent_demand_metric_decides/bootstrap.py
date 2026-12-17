"""Two-way pigeonhole bootstrap (Owen 2007): parts and months resampled independently, as weights on score arrays."""

import numpy as np


def weights(n_parts: int, n_months: int, B: int = 2000, seed: int = 2026, mode: str = "two-way"):
    """Multinomial resampling counts W (B, parts) and V (B, months).

    mode "parts": months keep weight 1; "quarters": months resampled in blocks of three consecutive months.
    """
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_parts, np.full(n_parts, 1 / n_parts), size=B).astype(float)
    if mode == "parts":
        V = np.ones((B, n_months))
    elif mode == "quarters":
        q = np.arange(n_months) // 3
        nq = q.max() + 1
        Vq = rng.multinomial(nq, np.full(nq, 1 / nq), size=B).astype(float)
        V = Vq[:, q]
    else:
        V = rng.multinomial(n_months, np.full(n_months, 1 / n_months), size=B).astype(float)
    return W, V


def mean_of_series_means(A: np.ndarray, W: np.ndarray, V: np.ndarray, root: bool = False) -> np.ndarray:
    """Mean over parts of each part's month-weighted mean of A (N, M); with root, the square root of each part's mean
    is taken first (RMSSE). Returns (B,)."""
    per = (A @ V.T) / V.sum(1)  # (N, B)
    if root:
        per = np.sqrt(per)
    return (W * per.T).sum(1) / W.sum(1)


def total(C: np.ndarray, W: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Sum over parts and months of C (N, M) under the weights, rescaled to the original counts. Returns (B,)."""
    return ((W @ C) * V).sum(1)


def interval(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def reading(lo: float, hi: float, margin: float) -> str:
    """Reading of an interval of (method minus comparator), lower being better, with a relative margin."""
    if hi < 0:
        return "superior"
    if hi < margin:
        return "non-inferior"
    if lo > margin:
        return "contradicted"
    return "inconclusive"
