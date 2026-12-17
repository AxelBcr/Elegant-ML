"""Gradient-boosted quantile regression of the next day's loss (LightGBM), the case's machine-learning arm."""

import os

import lightgbm as lgb
import numpy as np
import pandas as pd

GBM_LEVELS = np.array([0.95, 0.975, 0.99, 0.995])
REFIT_EVERY = 250
TRIALS = 30


def features(x):
    """Fifteen features of losses up to and including day s (row s predicts x[s + 1])."""
    s = pd.Series(np.asarray(x, dtype=float))
    a = s.abs()
    f = {f"lag{j}": s.shift(j) for j in range(5)}
    f.update({f"mabs{w}": a.rolling(w).mean() for w in (5, 22, 66, 250)})
    f.update({f"sd{w}": s.rolling(w).std() for w in (22, 66, 250)})
    f["ewma"] = np.sqrt((s**2).ewm(alpha=0.06, adjust=False).mean())  # RiskMetrics lambda = 0.94
    f.update({f"max{w}": s.rolling(w).max() for w in (22, 250)})
    return pd.DataFrame(f).to_numpy()


def _params(cfg, q):
    return {"objective": "quantile", "alpha": q, "learning_rate": cfg["learning_rate"],
            "num_leaves": cfg["num_leaves"], "min_data_in_leaf": cfg["min_child_samples"],
            "lambda_l2": cfg["lambda_l2"], "deterministic": True, "force_row_wise": True, "seed": 0,
            "num_threads": int(os.environ.get("GARCH_EVT_THREADS", "1")), "verbose": -1}


def fit_predict(F, y, train_rows, pred_rows, cfg, q):
    ds = lgb.Dataset(F[train_rows], y[train_rows], free_raw_data=False)
    booster = lgb.train(_params(cfg, q), ds, num_boost_round=cfg["n_estimators"])
    return booster.predict(F[pred_rows])


def pinball(x, v, q):
    d = x - v
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def draw_configs(rng, n=TRIALS):
    return [{"num_leaves": int(rng.choice([4, 8, 16, 32])),
             "learning_rate": float(10 ** rng.uniform(-2, -1)),
             "n_estimators": int(rng.integers(100, 1001)),
             "min_child_samples": int(rng.choice([50, 100, 200, 500])),
             "lambda_l2": float(rng.choice([0.0, 1.0, 10.0]))} for _ in range(n)]


class Problem:
    """Rows s with complete features; target x[s + 1], optionally divided by the EWMA volatility of day s."""

    def __init__(self, x, dates, scaled=False):
        self.x = np.asarray(x, dtype=float)
        F = features(self.x)
        self.scale = F[:, 12] if scaled else np.ones(self.x.size)
        self.F = F
        self.y = np.full(self.x.size, np.nan)
        self.y[:-1] = self.x[1:] / self.scale[:-1]
        self.target_date = pd.DatetimeIndex(dates).append(pd.DatetimeIndex([pd.NaT]))[1:]
        self.valid = ~np.isnan(F).any(axis=1)

    def rows(self, target_before=None, target_from=None):
        ok = self.valid.copy()
        ok[-1] = False
        if target_before is not None:
            ok &= np.asarray(self.target_date < target_before)
        if target_from is not None:
            ok &= np.asarray(self.target_date >= target_from)
        return np.flatnonzero(ok)

    def predict_var(self, train_rows, pred_rows, cfg, q):
        return fit_predict(self.F, self.y, train_rows, pred_rows, cfg, q) * self.scale[pred_rows]


def search(prob, unit_start, rng):
    """Random search (30 configurations) on mean pinball loss at 0.99 over the three 2-year blocks before the unit,
    each fitted on all earlier rows; then the ES-to-VaR ratio per level from the chosen configuration's out-of-fold
    exceedances."""
    start = pd.Timestamp(unit_start)
    edges = [start - pd.DateOffset(years=y) for y in (6, 4, 2, 0)]
    folds = [(prob.rows(target_before=edges[j]), prob.rows(target_before=edges[j + 1], target_from=edges[j]))
             for j in range(3)]
    configs = draw_configs(rng)
    losses = []
    for cfg in configs:
        losses.append(np.mean([pinball(prob.x[va + 1], prob.predict_var(tr, va, cfg, 0.99), 0.99)
                               for tr, va in folds]))
    best = configs[int(np.argmin(losses))]
    ratio, n_exc = {}, {}
    for q in GBM_LEVELS:
        num, cnt = 0.0, 0
        for tr, va in folds:
            v = np.maximum(prob.predict_var(tr, va, best, q), 0.01)
            xv = prob.x[va + 1]
            num += np.sum(xv[xv > v] / v[xv > v])
            cnt += int(np.sum(xv > v))
        ratio[float(q)], n_exc[float(q)] = (num / cnt if cnt else np.nan), cnt
    for q in GBM_LEVELS[::-1]:  # no out-of-fold exceedance at a level: borrow the next lower level's ratio
        if np.isnan(ratio[float(q)]):
            lower = [r for qq, r in ratio.items() if qq < q and not np.isnan(r)]
            ratio[float(q)] = lower[-1]
    return {"config": best, "cv_pinball": float(np.min(losses)), "ratio": ratio, "n_exceed": n_exc}


def forecast_unit(prob, origins, sel):
    """VaR and ES at GBM_LEVELS for test days origins + 1, refitted every 250 test days on all earlier rows."""
    out = np.full((origins.size, GBM_LEVELS.size, 2), np.nan)
    for b in range(0, origins.size, REFIT_EVERY):
        o = origins[b: b + REFIT_EVERY]
        train = prob.rows()
        train = train[train <= o[0] - 1]
        for j, q in enumerate(GBM_LEVELS):
            v = prob.predict_var(train, o, sel["config"], q)
            out[b: b + o.size, j, 0] = v
            out[b: b + o.size, j, 1] = np.maximum(v, 0.01) * sel["ratio"][float(q)]
    return out
