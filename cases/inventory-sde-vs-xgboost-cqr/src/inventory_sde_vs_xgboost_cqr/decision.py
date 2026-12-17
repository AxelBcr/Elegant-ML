"""The shared decision step: a finite-horizon Bellman recursion on the inventory position, by sample average.

G_k(y) = mean_s [ l_s(y) + C_{k+1}(y - d(s, k)) ],  C_k(x) = min_{y >= x} { K 1{y > x} + G_k(y) },  C_H = 0.

Both expectations are computed exactly for the sample on a uniform grid: the holding/backorder term by binning each
scenario's break-even position, the cost-to-go term by binning the one-day demand between grid nodes (which is linear
interpolation of C_{k+1}) and one convolution. A stage costs O(P (S + n log n)) instead of O(P S n).
"""

import numpy as np

from .env import L

N_GRID = 200


def lead_sums(D: np.ndarray, H: int) -> np.ndarray:
    """W[..., k] = sum of D[..., k .. k + L], k = 0 .. H - 1: the demand a position at stage k must cover."""
    c = np.concatenate([np.zeros(D.shape[:-1] + (1,)), np.cumsum(D, axis=-1)], axis=-1)
    return c[..., L + 1:L + 1 + H] - c[..., :H]


def expected_holding_backorder(a, c, lo, delta, n, h, b):
    """mean_s l(a_s y + c_s) at the grid nodes y_i = lo + i delta, with l(z) = h z^+ + b z^-.  a: (P, S) or None."""
    P, S = c.shape
    y = lo[:, None] + delta[:, None] * np.arange(n)
    if a is None:
        a = np.ones_like(c)
        thr = -c
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            thr = np.where(a > 0, -c / a, np.where(c < 0, np.inf, -np.inf))
    # shortfall at node i iff y_i < thr; u = the largest such i
    u = np.clip(np.ceil((thr - lo[:, None]) / delta[:, None]) - 1, -1, n - 1).astype(np.int64) + 1
    idx = (u + (n + 1) * np.arange(P)[:, None]).ravel()
    sa = np.bincount(idx, a.ravel(), P * (n + 1)).reshape(P, n + 1)
    sc = np.bincount(idx, c.ravel(), P * (n + 1)).reshape(P, n + 1)
    sa = np.cumsum(sa[:, ::-1], axis=1)[:, ::-1][:, 1:]
    sc = np.cumsum(sc[:, ::-1], axis=1)[:, ::-1][:, 1:]
    mean_z = a.mean(1)[:, None] * y + c.mean(1)[:, None]
    return h * mean_z + (h + b) * (-(y * sa + sc)) / S


def expected_cost_to_go(C, d, delta):
    """mean_s C(y_i - d_s) with C linear between nodes and constant below the first node (ordering is free there)."""
    P, n = C.shape
    S = d.shape[1]
    r = np.maximum(d, 0) / delta[:, None]
    m = np.floor(r)
    f = r - m
    m = np.minimum(m, n).astype(np.int64)
    off = (n + 1) * np.arange(P)[:, None]
    w = np.bincount((m + off).ravel(), (1 - f).ravel(), P * (n + 1))
    w += np.bincount((np.minimum(m + 1, n) + off).ravel(), f.ravel(), P * (n + 1))
    w = w.reshape(P, n + 1)[:, :n]
    nfft = 1 << (2 * n - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(w, nfft) * np.fft.rfft(C, nfft), nfft)[:, :n]
    return (conv + C[:, :1] * (S - np.cumsum(w, axis=1))) / S


def cost_to_go(G, K):
    """C(x_i) = min(G_i, K + min_{j >= i} G_j)."""
    suffix = np.minimum.accumulate(G[:, ::-1], axis=1)[:, ::-1]
    return np.minimum(G, K + suffix)


def position_grid(W, x, n=N_GRID):
    """(lo, delta) of the n-node grid: from below min(x, 0) to 1.5 times the 99.9 % quantile of the lead sums."""
    top = np.maximum(np.quantile(W.max(axis=2), 0.999, axis=1), x)
    base = np.minimum(x, 0.0)
    hi = base + 1.5 * (top - base) + 1.0
    lo = base - 0.05 * (hi - base)
    return lo, (hi - lo) / (n - 1)


def saa_order(D, R, rho_hat, net, transit, h, b, K, n=N_GRID):
    """First-stage order of the rolling-horizon recursion.

    D: (P, S, H + L) demand scenarios for days t .. t + H + L - 1; R: same shape, yield scenarios, or None for yield 1.
    rho_hat: (P, H + L) expected yield per day; net: (P,) net inventory after today's receipt;
    transit: (L - 1, P) orders arriving on days t + 1 .. t + L - 1.  Returns q (P,).
    """
    P, S, HL = D.shape
    H = HL - L
    W = lead_sums(D, H)
    x = net + (rho_hat[:, 1:L].T * transit).sum(0)
    lo, delta = position_grid(W, x, n)
    C = np.zeros((P, n))
    for k in range(H - 1, 0, -1):
        G = expected_holding_backorder(None, -W[:, :, k], lo, delta, n, h, b) + expected_cost_to_go(C, D[:, :, k], delta)
        C = cost_to_go(G, K)
    if R is None:
        a, c = None, -W[:, :, 0]
    else:
        # I_s = net + sum_j R_s,j transit_j + R_s,L (y - x) / rho_hat_L - W_s: linear in y
        a = R[:, :, L] / rho_hat[:, L:L + 1]
        c = net[:, None] + np.einsum("psj,jp->ps", R[:, :, 1:L], transit) - a * x[:, None] - W[:, :, 0]
    G0 = expected_holding_backorder(a, c, lo, delta, n, h, b) + expected_cost_to_go(C, D[:, :, 0], delta)
    y = lo[:, None] + delta[:, None] * np.arange(n)
    pos = (x - lo) / delta
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, n - 2)
    frac = pos - i0
    rows = np.arange(P)
    stay = (1 - frac) * G0[rows, i0] + frac * G0[rows, i0 + 1]
    best = np.argmin(np.where(y > x[:, None], G0, np.inf), axis=1)
    go = K + G0[rows, best] < stay
    return np.where(go, (y[rows, best] - x) / rho_hat[:, L], 0.0)


def path_quantile_order(D, rho_hat, net, transit, tau):
    """Ablation 1: order up to the tau quantile of the scenarios' (L + 1)-day sums."""
    W0 = D[:, :, :L + 1].sum(2)
    x = net + (rho_hat[:, 1:L].T * transit).sum(0)
    return np.maximum(np.quantile(W0, tau, axis=1) - x, 0.0) / rho_hat[:, L]
