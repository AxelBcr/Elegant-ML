"""GBM, MLP, LogLin and Best-ML (README, Baselines)."""

import time
import warnings

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, ParameterSampler, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import stream
from .exact import r2
from .laws import SEED, subset

GBM_GRID = {"learning_rate": [0.03, 0.1, 0.3], "max_iter": [100, 200, 500, 1000], "max_leaf_nodes": [15, 31, 63],
            "min_samples_leaf": [5, 10, 20], "l2_regularization": [0.0, 0.1, 1.0]}
GBM_DEFAULT = {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31, "min_samples_leaf": 20,
               "l2_regularization": 0.0}
MLP_GRID = {"hidden_layer_sizes": [(64, 64), (128, 128), (64, 64, 64)], "activation": ["relu", "tanh"],
            "solver": ["adam", "lbfgs"], "alpha": [1e-5, 1e-4, 1e-3], "learning_rate_init": [1e-3, 3e-3]}
MLP_DEFAULT = {"hidden_layer_sizes": (64, 64), "activation": "relu", "solver": "adam", "alpha": 1e-4,
               "learning_rate_init": 1e-3}


def configs(arm, e, n):
    """Configuration 1 (scikit-learn's default) and n - 1 sampled with seed 20261216 + e."""
    grid, default = (GBM_GRID, GBM_DEFAULT) if arm == "GBM" else (MLP_GRID, MLP_DEFAULT)
    return [default, *ParameterSampler(grid, n_iter=n - 1, random_state=SEED + e)]


def make(arm, cfg, seed):
    if arm == "GBM":
        return HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **cfg)
    kw = dict(cfg, max_iter=2000, random_state=seed)
    if kw["solver"] == "adam":
        kw.update(early_stopping=True, n_iter_no_change=50)
    else:
        kw.pop("learning_rate_init")
    mlp = make_pipeline(StandardScaler(), MLPRegressor(**kw))
    return TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())


def cv_r2(arm, cfg, X, y, e, seed):
    folds = KFold(3, shuffle=True, random_state=SEED + e)
    return float(np.mean(cross_val_score(make(arm, cfg, seed), X, y, cv=folds, scoring="r2")))


def tune(arm, X, y, e, n):
    """Best configuration by 3-fold CV R2 on seed 0's training rows, and every configuration's score."""
    scores = [(cv_r2(arm, cfg, X, y, e, seed=e), cfg) for cfg in configs(arm, e, n)]
    best = max(range(len(scores)), key=lambda i: scores[i][0])
    return scores[best][1], [s for s, _ in scores]


def clip(r):
    return max(r, -1.0) if np.isfinite(r) else -1.0


def ext_sets(c, widths=(0.25, 1.0)):
    """A10: extrapolation boxes [b, b + w (b - a)] for other widths w, streams 5 and 6, noise-free targets."""
    out = {}
    lo, hi = np.array(c.law.lo), np.array(c.law.hi)
    for k, w in zip((5, 6), widths):
        X = stream(c.e, c.s, k).uniform(hi, hi + w * (hi - lo), size=(10_000, c.law.d))
        out[w] = (X, c.law.f(X))
    return out


def scores(model_predict, c, extra):
    r_ext = r2(c.yext, model_predict(c.Xext))
    out = {"r2_in": r2(c.yte, model_predict(c.Xte)), "r2_ext": r_ext, "clipped": clip(r_ext)}
    for w, (X, y) in extra.items():
        out[f"clipped_w{w}"] = clip(r2(y, model_predict(X)))
    return out


def job(e, gamma, n_gbm=8, n_mlp=6, logspace=False):
    """Tune GBM and MLP on seed 0's rows at one law and noise level, refit both seeds, score every arm.
    logspace=True is A8: the MLP on (ln x, ln|y|) with the sign restored."""
    from threadpoolctl import threadpool_limits

    from .data import cell

    warnings.filterwarnings("ignore")
    rows = []
    with threadpool_limits(1):
        law = subset()[e]
        cells = [cell(law, e, s) for s in (0, 1)]
        t0 = time.perf_counter()
        arms = ["MLP"] if logspace else ["GBM", "MLP"]
        n = {"GBM": n_gbm, "MLP": n_mlp}
        tf = _log_transform(cells[0].y) if logspace else None
        if logspace and tf is None:
            return rows
        y0 = cells[0].y_noisy(gamma)
        tuned = {a: tune(a, *_xy(cells[0].X, y0, tf), e, n[a]) for a in arms}
        tune_s = time.perf_counter() - t0
        for s, c in enumerate(cells):
            y = c.y_noisy(gamma)
            extra = ext_sets(c)
            cv = {}
            for a in arms:
                cfg, sc = tuned[a]
                cv[a] = max(sc) if s == 0 else cv_r2(a, cfg, *_xy(c.X, y, tf), e, seed=e)
                t1 = time.perf_counter()
                m = make(a, cfg, seed=1000 * e + s).fit(*_xy(c.X, y, tf))
                pred = (lambda X, m=m: tf[1](m.predict(np.log(X)))) if logspace else m.predict
                rows.append({"e": e, "gamma": gamma, "seed": s, "arm": a + ("-log" if logspace else ""),
                             "cv_r2": cv[a], "config": repr(cfg), "fit_s": time.perf_counter() - t1,
                             "tune_s": tune_s, **scores(pred, c, extra)})
            if logspace:
                continue
            best = max(arms, key=lambda a: cv[a])
            rows.append({**next(r for r in rows if r["seed"] == s and r["arm"] == best), "arm": "Best-ML",
                         "chosen": best})
            ll = LogLin().fit(c.X, y)
            rows.append({"e": e, "gamma": gamma, "seed": s, "arm": "LogLin", "formula": ll.formula(),
                         "dropped": ll.dropped, **scores(ll.predict, c, extra)})
    return rows


def _log_transform(y):
    """(forward, inverse) for A8's target: ln|y| with the training sign restored; None when y changes sign."""
    sign = 1.0 if np.all(y > 0) else -1.0 if np.all(y < 0) else None
    if sign is None:
        return None
    return (lambda v: np.log(sign * v)), (lambda u: sign * np.exp(u))


def _xy(X, y, tf):
    if tf is None:
        return X, y
    with np.errstate(all="ignore"):
        u = tf[0](y)
    keep = np.isfinite(u)
    return np.log(X[keep]), u[keep]


class LogLin:
    """OLS of ln|y| on (1, ln x) over the rows with the majority sign of y and positive inputs."""

    def fit(self, X, y):
        self.sign = 1.0 if np.sum(y > 0) >= np.sum(y < 0) else -1.0
        keep = (self.sign * y > 0) & np.all(X > 0, axis=1)
        self.dropped = int((~keep).sum())
        A = np.column_stack([np.ones(keep.sum()), np.log(X[keep])])
        self.coef, *_ = np.linalg.lstsq(A, np.log(np.abs(y[keep])), rcond=None)
        return self

    def predict(self, X):
        with np.errstate(all="ignore"):
            return self.sign * np.exp(self.coef[0] + np.log(X) @ self.coef[1:])

    def formula(self):
        terms = "*".join(f"x{j}**({float(b)!r})" for j, b in enumerate(self.coef[1:]))
        return f"{float(self.sign * np.exp(self.coef[0]))!r}*{terms}"
