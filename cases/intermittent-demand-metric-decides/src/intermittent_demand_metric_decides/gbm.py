"""LightGBM arms: 22 features per (part, target month t), all from months before t; random search on validation."""

import lightgbm as lgb
import numpy as np

LAGS = 15
N_FEATURES = 22
GRID = {"num_leaves": [7, 15, 31, 63], "min_data_in_leaf": [20, 50, 100, 200], "learning_rate": [0.02, 0.05, 0.1],
        "feature_fraction": [0.6, 0.8, 1.0], "bagging_fraction": [0.7, 0.9, 1.0], "lambda_l2": [0, 1, 10]}
POWERS = [1.1, 1.3, 1.5, 1.7]


class Features:
    """Precomputed cumulative quantities of y (parts x months) for fast feature rows."""

    def __init__(self, y: np.ndarray):
        self.y = y.astype(float)
        n, T = y.shape
        self.cum = np.concatenate([np.zeros((n, 1)), np.cumsum(self.y, 1)], 1)       # cum[:, m] = sum of months 1..m
        self.cpos = np.concatenate([np.zeros((n, 1)), np.cumsum(self.y > 0, 1)], 1)
        last = np.zeros((n, T + 1))
        for m in range(1, T + 1):
            last[:, m] = np.where(self.y[:, m - 1] > 0, m, last[:, m - 1])
        self.last = last                                                                # last demand month <= m

    def rows(self, parts: np.ndarray, months: np.ndarray, horizon: int = 1):
        """Feature matrix, target (NaN past the data) for every part x target month."""
        P, M = np.meshgrid(parts, months, indexing="ij")
        P, M = P.ravel(), M.ravel()
        o = M - 1  # last month observed before the target
        X = np.empty((P.size, N_FEATURES))
        for k in range(1, LAGS + 1):
            X[:, k - 1] = self.y[P, o - k]
        for j, w in enumerate((3, 6, 12)):
            X[:, LAGS + j] = (self.cum[P, o] - self.cum[P, o - w]) / w
        X[:, 18] = (self.cpos[P, o] - self.cpos[P, o - 12]) / 12
        X[:, 19] = o - self.last[P, o]
        X[:, 20] = self.cum[P, o] / o
        X[:, 21] = (M - 1) % 12 + 1
        T = self.y.shape[1]
        tgt = np.full(P.size, np.nan)
        ok = M + horizon - 1 <= T
        tgt[ok] = sum(self.y[P[ok], M[ok] - 1 + j] for j in range(horizon))
        return X, tgt, P, M


def configs(objective: str, n: int = 30, seed: int = 2026) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = {k: v[rng.integers(len(v))] for k, v in GRID.items()}
        if objective == "tweedie":
            c["tweedie_variance_power"] = POWERS[rng.integers(len(POWERS))]
        out.append(c)
    return out


def params(cfg: dict, objective: str, tau: float | None, threads: int, seed: int = 2026) -> dict:
    p = dict(cfg, objective=objective, bagging_freq=1, deterministic=True, force_col_wise=True, num_threads=threads,
             seed=seed, verbose=-1)
    if objective == "quantile":
        p.update(alpha=tau, metric="quantile")
    else:
        p.update(metric="l2")
    return p


def loss(pred: np.ndarray, t: np.ndarray, tau: float | None) -> float:
    if tau is None:
        return float(np.mean((t - pred) ** 2))
    u = t - pred
    return float(np.mean(u * (tau - (u < 0))))


def try_config(Xtr, ttr, Xva, tva, cfg, objective: str, tau: float | None, threads: int, cols=None):
    """One configuration of the random search: up to 2,000 rounds, early stopping after 50 rounds without a
    validation gain. Returns (stopped round count, validation loss)."""
    cols = slice(None) if cols is None else cols
    dtr = lgb.Dataset(Xtr[:, cols], ttr, free_raw_data=False)
    dva = lgb.Dataset(Xva[:, cols], tva, reference=dtr)
    b = lgb.train(params(cfg, objective, tau, threads), dtr, 2000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    return b.best_iteration, loss(b.predict(Xva[:, cols], num_iteration=b.best_iteration), tva, tau)


def fit(X, t, cfg, rounds, objective, tau, threads, cols=None, seed: int = 2026):
    cols = slice(None) if cols is None else cols
    return lgb.train(params(cfg, objective, tau, threads, seed), lgb.Dataset(X[:, cols], t), rounds)
