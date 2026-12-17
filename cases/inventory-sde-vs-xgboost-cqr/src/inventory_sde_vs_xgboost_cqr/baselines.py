"""Baselines: seasonal naive, cost-tuned base-stock, and the Wagner-Whitin oracle for K > 0."""

import numpy as np
import pandas as pd

from .env import L, order_up_to, simulate

WEEKS = 8
BS_SAFETY = (0.0, 0.5, 1.0, 1.5, 2.0)  # a in units of the SKU's training mean (L + 1)-day demand
BS_SLOPE = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)  # c
# wider grid for the arms added after the results; the pre-registered arm keeps the 30 pairs above
BS_SAFETY_WIDE = tuple(np.round(np.arange(-1.0, 7.01, 0.25), 2))
BS_SLOPE_WIDE = tuple(np.round(np.arange(-8.0, 4.01, 0.125), 3))


def same_weekday_sums(demand: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """(T, WEEKS, J): demand over the L + 1 trading days starting on the same weekday w = 1..8 weeks before day t;
    NaN where the history is too short.  A start date that is not a trading day moves to the next trading day."""
    T, J = demand.shape
    c = np.vstack([np.zeros(J), np.cumsum(demand, 0)])
    out = np.full((T, WEEKS, J), np.nan)
    for w in range(1, WEEKS + 1):
        start = np.searchsorted(dates, dates - pd.Timedelta(days=7 * w))
        ok = (dates - pd.Timedelta(days=7 * w) >= dates[0]) & (start + L + 1 <= np.arange(T))
        out[ok, w - 1] = c[start[ok] + L + 1] - c[start[ok]]
    return out


def seasonal_naive(sums: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """(level, mean) per day and SKU: the tau quantile (linear interpolation) and the mean of the 8 sums, over the
    weeks whose window is known (after the Christmas closure a window can end on or after day t).
    sums: (..., WEEKS, J)."""
    return np.nanquantile(sums, tau, axis=-2), np.nanmean(sums, axis=-2)


def tune_base_stock(demand, sums, rho, n_train, rho_bar, h, b, K, safety=BS_SAFETY, slope=BS_SLOPE, end=None):
    """(a, c) per (seed, SKU) among the (safety, slope) pairs by simulated cost over the days before `end` (default
    n_train: the training period).  a is in units of the training mean (L + 1)-day demand.  demand (T, J),
    rho (seeds, T), rho_bar (seeds,).  Returns a, c with shape (seeds, J)."""
    first = int(np.flatnonzero(~np.isnan(sums).any(axis=(1, 2)))[0])
    days = np.arange(first, n_train if end is None else end)
    _, mean = seasonal_naive(sums[days], 0.5)
    m_bar = (L + 1) * demand[:n_train].mean(0)
    level0, _ = seasonal_naive(sums[days[:1]], b / (b + h))
    n_seed, J = rho.shape[0], demand.shape[1]
    pairs = [(a, c) for a in safety for c in slope]
    A = np.repeat([p[0] for p in pairs], n_seed * J).reshape(len(pairs), n_seed, J) * m_bar
    C = np.repeat([p[1] for p in pairs], n_seed * J).reshape(len(pairs), n_seed, J)
    shape = (len(pairs), n_seed, J)
    d = np.broadcast_to(demand[days][:, None, None, :], (len(days),) + shape).reshape(len(days), -1)
    r = np.broadcast_to(rho[:, days].T[:, None, :, None], (len(days),) + shape).reshape(len(days), -1)
    rb = np.broadcast_to(rho_bar[None, :, None], shape).reshape(-1)
    levels = (A[None] + C[None] * mean[:, None, None, :]).reshape(len(days), -1)
    net0 = np.broadcast_to(level0[0], shape).reshape(-1)
    out = simulate(lambda t, net, tr: order_up_to(levels[t], net, tr, rb), d, r, net0, h, b, K)
    cost = out.cost[L:].sum(0).reshape(shape)
    best = cost.argmin(0)
    return np.take_along_axis(A, best[None], 0)[0], np.take_along_axis(C, best[None], 0)[0]


def lot_sizing_backlog(d: np.ndarray, h: float, b: float, K: float) -> float:
    """Minimum cost of serving demands d_0..d_{n-1} with instant arrivals (cost K each), holding h and backorder b
    per unit and day on the end-of-day net inventory; unserved demand stays backordered to the end.
    Zangwill's interval DP: each order serves a block of consecutive demands."""
    n = len(d)
    t = np.arange(n)
    D = np.r_[0, np.cumsum(d)]
    Wt = np.r_[0, np.cumsum(t * d)]
    F = np.full(n + 1, np.inf)
    F[0] = 0.0
    i = t[:, None]
    j = t[None, :]
    back = b * (j * (D[j] - D[i]) - (Wt[j] - Wt[i]))  # demands i..j-1 wait until the arrival on day j
    for k in range(n):
        hold = h * ((Wt[k + 1] - Wt[t + 1]) - t * (D[k + 1] - D[t + 1]))  # demands j+1..k held since day j
        cand = np.where((j >= i) & (j <= k), back + hold[None, :], np.inf).min(1)
        best = F[:k + 1] + K + cand[:k + 1]
        if k == n - 1:  # the last block may stay unserved
            best = np.minimum(best, F[:n] + b * ((n * (D[n] - D[:n])) - (Wt[n] - Wt[:n])))
        F[k + 1] = best.min()
    return float(F[n])


def oracle_cost(demand: np.ndarray, net0: float, h: float, b: float, K: float) -> float:
    """Perfect foresight from day L (the first possible arrival) to the end; yields are irrelevant because the
    oracle sizes each order by the known yield of its arrival day."""
    stock = net0 - demand[:L].sum()
    d = demand[L:].astype(float).copy()
    if stock < 0:
        d[0] += -stock
        return lot_sizing_backlog(d, h, b, K)
    cum = np.cumsum(d)
    held = h * np.maximum(stock - cum, 0).sum()
    need = np.diff(np.r_[0, np.maximum(cum - stock, 0)])
    return held + lot_sizing_backlog(need, h, b, K)
