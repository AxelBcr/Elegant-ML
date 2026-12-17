"""Rolling-window backtest and the source's metrics: Sharpe ratio, CEQ, turnover, return-loss (RFS eqs. 12-17)."""

from dataclasses import dataclass, field

import numpy as np

from .data import Dataset
from .strategies import Log, moments, weights


def sharpe(r: np.ndarray) -> float:
    return float(r.mean() / r.std(ddof=1))


def ceq(r: np.ndarray, gamma: float = 1.0) -> float:
    return float(r.mean() - gamma / 2 * r.var(ddof=1))


def drift(w: np.ndarray, R: np.ndarray, rf: float) -> np.ndarray:
    """Weights just before rebalancing: a zero-cost factor earns RF on its collateral plus its return."""
    g = w * (1 + rf + R)
    return g / abs(g.sum())


def turnover_and_net(W: np.ndarray, R: np.ndarray, rf: np.ndarray, cost: float = 0.005):
    """W: weights held over each evaluation month (T' x N), R, rf: that month's returns.

    Turnover (eq. 15) sums the T'-1 trades between consecutive months over T'; the net excess return of month s
    pays the proportional cost of the trade made at its start (eq. 16), the initial purchase excluded.
    """
    trades = np.zeros(len(W))
    for s in range(1, len(W)):
        trades[s] = np.abs(W[s] - drift(W[s - 1], R[s - 1], rf[s - 1])).sum()
    gross = (W * R).sum(1)
    net = (1 + gross) * (1 - cost * trades) - 1
    return trades.sum() / len(W), net


def return_loss(net_k: np.ndarray, net_ew: np.ndarray) -> float:
    """Eq. 17: extra monthly return strategy k needs to match the net Sharpe ratio of 1/N."""
    return float(net_ew.mean() / net_ew.std(ddof=1) * net_k.std(ddof=1) - net_k.mean())


@dataclass
class Backtest:
    dates: np.ndarray  # evaluation months
    returns: dict[str, np.ndarray]
    weights: dict[str, np.ndarray]
    log: Log = field(default_factory=Log)


def backtest(ds: Dataset, m: int, arms: list[str], first: int | None = None, last: int | None = None,
             convention: str = "A", expanding: bool = False) -> Backtest:
    """Evaluation months first..last (0-based indices into ds, default m..T-1), each estimated on its previous m months
    (all previous months from index first-m on when expanding)."""
    T = len(ds.R)
    first = m if first is None else first
    last = T - 1 if last is None else last
    log = Log()
    W = {a: [] for a in arms}
    for s in range(first, last + 1):
        X = ds.R[first - m: s] if expanding else ds.R[s - m: s]
        mu, S = moments(X)
        w = weights(mu, S, len(X), arms, ds.mkt, X, convention, log)
        for a in arms:
            W[a].append(w[a])
    Rs = ds.R[first: last + 1]
    Wd = {a: np.array(v) for a, v in W.items()}
    return Backtest(ds.dates[first: last + 1], {a: (Wd[a] * Rs).sum(1) for a in arms}, Wd, log)


def near_zero_counts(log: Log) -> dict[str, int]:
    """Windows where |1'x| falls below 1 % of its median across windows (the normalisation explodes there)."""
    out = {}
    for k, v in log.denominators.items():
        if v:
            a = np.abs(np.array(v))
            out[k] = int((a < 0.01 * np.median(a)).sum())
    return out
