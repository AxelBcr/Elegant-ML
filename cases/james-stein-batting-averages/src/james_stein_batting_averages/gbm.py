"""The boosted-tree baseline (README > Protocol, step 3): 13 first-half features, squared-error loss on X2, trained on
the validation batters of earlier seasons, tuned by random search scored with leave-one-season-out TSE*."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import metrics
from .transform import arcsine

FEATURES = ("N1", "X1", "R1", "pitcher", "AB4", "AB5", "AB6", "X4", "X5", "X6", "season_mean", "group_mean",
            "X1_minus_group")
PREV = ("prev_AB", "prev_H", "prev_X")
NO_PITCHER = ("pitcher", "group_mean", "X1_minus_group")  # ablation 1: the flag and the two features built from it
NO_ATBATS = ("N1", "AB4", "AB5", "AB6")  # ablation 2: features 1 and 5 to 7


def features(sp, prev: dict | None = None) -> tuple[np.ndarray, tuple]:
    """Feature matrix of the batters of S1, all known on 30 June; `prev` maps id to the previous season's
    (at-bats, hits) for ablation 8."""
    ab, h = sp.months[:, 0, :].astype(float), sp.months[:, 1, :].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        xb = np.where(ab > 0, arcsine(h, np.maximum(ab, 1)), np.nan)
    g = sp.pitcher
    gm = np.where(g, sp.X1[g].mean(), sp.X1[~g].mean())
    cols = [sp.N1, sp.X1, sp.R1, g.astype(float), ab[:, 0], ab[:, 1], ab[:, 2], xb[:, 0], xb[:, 1], xb[:, 2],
            np.full(len(sp), sp.X1.mean()), gm, sp.X1 - gm]
    names = FEATURES
    if prev is not None:
        pa = np.array([prev.get(i, (np.nan, np.nan))[0] for i in sp.id], dtype=float)
        ph = np.array([prev.get(i, (np.nan, np.nan))[1] for i in sp.id], dtype=float)
        with np.errstate(invalid="ignore"):
            px = np.where(pa > 0, arcsine(ph, np.where(pa > 0, pa, 1)), np.nan)
        cols += [pa, ph, px]
        names = FEATURES + PREV
    return np.column_stack(cols), names


def _xy(splits, prevs=None, drop=()):
    F, y = [], []
    for k, sp in enumerate(splits):
        f, names = features(sp, None if prevs is None else prevs[k])
        keep = [i for i, n in enumerate(names) if n not in drop]
        F.append(f[sp.V][:, keep])
        y.append(sp.X2[sp.V])
    return np.vstack(F), np.concatenate(y), keep


def model(params: dict, seed: int):
    return HistGradientBoostingRegressor(loss="squared_error", early_stopping=False, random_state=seed, **params)


def fit_predict(params, train, test, seeds=range(5), prevs=None, test_prev=None, drop=()):
    """Mean prediction over seeds for every batter of the test split, and the per-seed predictions."""
    F, y, keep = _xy(train, prevs, drop)
    ft = features(test, test_prev)[0][:, keep]
    per = np.array([model(params, s).fit(F, y).predict(ft) for s in seeds])
    return per.mean(axis=0), per


def sample_configs(n: int = 40, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append({"learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
                    "max_iter": int(rng.choice([100, 200, 400, 800])),
                    "max_leaf_nodes": int(rng.choice([4, 8, 16, 31])),
                    "min_samples_leaf": int(rng.choice([20, 50, 100, 200])),
                    "l2_regularization": float(np.exp(rng.uniform(np.log(0.001), np.log(10)))),
                    "max_features": float(rng.choice([0.5, 0.8, 1.0]))})
    return out


def loso(params, splits, seed: int = 0, drop=()) -> list[float]:
    """Per-season TSE* when each season is predicted by a model fitted on the others."""
    out = []
    for k, sp in enumerate(splits):
        pred, _ = fit_predict(params, splits[:k] + splits[k + 1:], sp, seeds=(seed,), drop=drop)
        out.append(_tse_star(sp, pred))
    return out


def _tse_star(sp, d):
    return metrics.tse(sp, d, sp.V) / metrics.tse(sp, sp.X1, sp.V)


def ridge_matrix(sp):
    """Ablation 9: the 13 features plus 1/N1 and X1/N1, a missing bin value replaced by the batter's X1."""
    f, _ = features(sp)
    f = np.where(np.isnan(f), sp.X1[:, None], f)
    return np.column_stack([f, 1 / sp.N1, sp.X1 / sp.N1])


def ridge_fit_predict(alpha, train, test):
    F = np.vstack([ridge_matrix(s)[s.V] for s in train])
    y = np.concatenate([s.X2[s.V] for s in train])
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(F, y).predict(ridge_matrix(test))


def conformal_halfwidth(residuals: np.ndarray, level: float) -> float:
    """Split-conformal quantile of absolute residuals: the ceil((n + 1) level)-th smallest."""
    r = np.sort(np.abs(residuals))
    k = int(np.ceil((len(r) + 1) * level))
    return float(r[min(k, len(r)) - 1])
