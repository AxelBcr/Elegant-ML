"""Tests of a strategy against 1/N on the same months: JK-Memmel, CEQ delta method, HAC, block bootstrap.

Every p-value is one-sided, p = 1 - Phi(|z|), with z > 0 when strategy i beats the benchmark n.
"""

import numpy as np
from scipy.stats import norm


def _p(z: float) -> float:
    return float(norm.sf(abs(z)))


def jk_memmel(ri: np.ndarray, rn: np.ndarray) -> tuple[float, float]:
    """RFS footnote 16: Jobson-Korkie test with Memmel's correction."""
    T = len(ri)
    mi, mn = ri.mean(), rn.mean()
    C = np.cov(ri, rn)
    si, sn, sin = np.sqrt(C[0, 0]), np.sqrt(C[1, 1]), C[0, 1]
    theta = (2 * si**2 * sn**2 - 2 * si * sn * sin + 0.5 * mi**2 * sn**2 + 0.5 * mn**2 * si**2
             - mi * mn / (si * sn) * sin**2) / T
    z = (sn * mi - si * mn) / np.sqrt(theta)
    return float(z), _p(z)


def ceq_delta(ri: np.ndarray, rn: np.ndarray, gamma: float = 1.0) -> tuple[float, float]:
    """RFS footnote 18: delta-method test of the CEQ difference."""
    T = len(ri)
    C = np.cov(ri, rn)
    vi, vn, cin = C[0, 0], C[1, 1], C[0, 1]
    f = (ri.mean() - gamma / 2 * vi) - (rn.mean() - gamma / 2 * vn)
    var = (vi + vn - 2 * cin + gamma**2 / 4 * (2 * vi**2 + 2 * vn**2 - 4 * cin**2)) / T
    z = f / np.sqrt(var)
    return float(z), _p(z)


def bandwidth(T: int) -> int:
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def _hac(Y: np.ndarray) -> np.ndarray:
    """Newey-West long-run covariance of the rows of Y (Bartlett kernel)."""
    T = len(Y)
    D = Y - Y.mean(0)
    L = bandwidth(T)
    out = D.T @ D / T
    for j in range(1, L + 1):
        G = D[j:].T @ D[:-j] / T
        out += (1 - j / (L + 1)) * (G + G.T)
    return out


def hac_tests(ri: np.ndarray, rn: np.ndarray, gamma: float = 1.0) -> dict[str, float]:
    """Ledoit and Wolf (2008): delta method on the first two moments of both series, HAC covariance."""
    T = len(ri)
    Y = np.column_stack([ri, rn, ri**2, rn**2])
    n1, n2, n3, n4 = Y.mean(0)
    Psi = _hac(Y)
    vi, vn = n3 - n1**2, n4 - n2**2
    d_sr = n1 / np.sqrt(vi) - n2 / np.sqrt(vn)
    g_sr = np.array([n3 / vi**1.5, -n4 / vn**1.5, -n1 / (2 * vi**1.5), n2 / (2 * vn**1.5)])
    d_ceq = (n1 - gamma / 2 * vi) - (n2 - gamma / 2 * vn)
    g_ceq = np.array([1 + gamma * n1, -(1 + gamma * n2), -gamma / 2, gamma / 2])
    z_sr = d_sr / np.sqrt(g_sr @ Psi @ g_sr / T)
    z_ceq = d_ceq / np.sqrt(g_ceq @ Psi @ g_ceq / T)
    return {"z_sharpe": float(z_sr), "p_sharpe": _p(z_sr), "z_ceq": float(z_ceq), "p_ceq": _p(z_ceq)}


def block_indices(T: int, n_boot: int = 5000, block: int = 12, seed: int = 20261216) -> np.ndarray:
    """Circular block bootstrap of the months: n_boot x T indices, blocks of `block` consecutive months."""
    rng = np.random.default_rng(seed)
    k = -(-T // block)
    starts = rng.integers(0, T, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)) % T
    return idx.reshape(n_boot, -1)[:, :T]


def bootstrap_diff(ri: np.ndarray, rn: np.ndarray, idx: np.ndarray, gamma: float = 1.0) -> dict[str, list[float]]:
    """Paired percentile 90 % intervals for the Sharpe and CEQ differences (strategy minus benchmark)."""
    a, b = ri[idx], rn[idx]
    ma, mb = a.mean(1), b.mean(1)
    va, vb = a.var(1, ddof=1), b.var(1, ddof=1)
    d_sr = ma / np.sqrt(va) - mb / np.sqrt(vb)
    d_ceq = (ma - gamma / 2 * va) - (mb - gamma / 2 * vb)
    q = [5, 95]
    return {"sharpe_90": np.percentile(d_sr, q).tolist(), "ceq_90": np.percentile(d_ceq, q).tolist()}


def sig_class(z: float, p: float, alpha: float = 0.05) -> str:
    if p < alpha:
        return "above" if z > 0 else "below"
    return "neither"
