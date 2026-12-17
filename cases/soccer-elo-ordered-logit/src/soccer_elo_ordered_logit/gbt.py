"""Boosted-tree arms: XGBoost (GBT-all, GBT-pi) and CatBoost (CatBoost-pi), early-stopped on validation RPS."""

import itertools
import os

# spinning OpenMP threads slow XGBoost by up to tenfold on this shared, fully loaded CPU (measured 2026-12-17)
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier

from .rps import rps

SEED = 2017
NTHREAD = int(os.environ.get("SOCCER_THREADS", "8"))
MAX_ROUNDS = 3000
PATIENCE = 100

HUBACEK = dict(max_depth=4, min_child_weight=5, subsample=0.8, colsample_bytree=0.25, learning_rate=0.05,
               reg_lambda=1, pi_rates=(0.06, 0.5), pi_history="3s")
XGB_GRID = dict(max_depth=range(3, 9), min_child_weight=range(3, 9),
                subsample=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                colsample_bytree=[0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
                learning_rate=[0.02, 0.05, 0.1], reg_lambda=[1, 5, 20],
                pi_rates=[(0.035, 0.7), (0.06, 0.5), (0.1, 0.3)], pi_history=["3s", "all"])
CAT_GRID = dict(depth=range(4, 9), learning_rate=[0.03, 0.06, 0.1], l2_leaf_reg=[1, 3, 10],
                pi_rates=[(0.035, 0.7), (0.06, 0.5), (0.1, 0.3)], pi_history=["3s", "all"])


def softmax(f: np.ndarray) -> np.ndarray:
    e = np.exp(f - f.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def configs(kind: str, n: int = 30, seed: int = SEED) -> list[dict]:
    """Configuration 1 is Hubáček's for XGBoost; the rest are distinct random draws from the grid."""
    grid = XGB_GRID if kind == "xgb" else CAT_GRID
    rng = np.random.default_rng(seed)
    out = [dict(HUBACEK)] if kind == "xgb" else []
    if kind == "cat":
        combos = list(itertools.product(*grid.values()))
        for i in rng.choice(len(combos), size=n, replace=False):
            out.append(dict(zip(grid, combos[i])))
        return out
    while len(out) < n:
        c = {k: list(v)[rng.integers(len(v))] for k, v in grid.items()}
        if c not in out:
            out.append(c)
    return out


def rps_grad_hess(f: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and diagonal Hessian of the RPS in the softmax logits; the Hessian is floored at 1e-6 because the
    RPS is non-convex in the logits."""
    p = softmax(f)
    aw, al = (y == 0).astype(float), (y == 2).astype(float)
    v = np.zeros_like(p)
    v[:, 0] = p[:, 0] - aw
    v[:, 2] = p[:, 2] - al
    c = (p * v).sum(axis=1)
    g = p * (v - c[:, None])
    eye = np.eye(3)
    jw = p[:, :1] * (eye[0] - p)
    jl = p[:, 2:] * (eye[2] - p)
    dc = (2 * p[:, :1] - aw[:, None]) * jw + (2 * p[:, 2:] - al[:, None]) * jl
    dv = np.zeros_like(p)
    dv[:, 0] = jw[:, 0]
    dv[:, 2] = jl[:, 2]
    hs = p * (1 - p) * (v - c[:, None]) + p * (dv - dc)
    return g, hs


def _rps_objective(predt, dtrain):
    g, hs = rps_grad_hess(predt.reshape(-1, 3), dtrain.get_label().astype(int))
    return g, np.maximum(hs, 1e-6)


def _metric(raw: bool):
    def f(predt, dmat):
        y = dmat.get_label().astype(int)
        p = predt.reshape(len(y), 3)
        return "rps", float(rps(softmax(p) if raw else p, y).mean())
    return f


def xgb_train(Xtr, ytr, cfg, rounds=None, Xva=None, yva=None, rps_obj=False, nthread=NTHREAD):
    """Early-stopped on validation RPS when Xva is given; returns (booster, rounds, validation RPS or None)."""
    params = dict(num_class=3, tree_method="hist", max_depth=cfg["max_depth"],
                  min_child_weight=cfg["min_child_weight"], subsample=cfg["subsample"],
                  colsample_bytree=cfg["colsample_bytree"], eta=cfg["learning_rate"], reg_lambda=cfg["reg_lambda"],
                  seed=SEED, nthread=nthread, disable_default_eval_metric=1)
    if not rps_obj:
        params["objective"] = "multi:softprob"
    obj = _rps_objective if rps_obj else None
    dtr = xgb.DMatrix(Xtr, label=ytr)
    if Xva is None:
        return xgb.train(params, dtr, num_boost_round=rounds, obj=obj), rounds, None
    dva = xgb.DMatrix(Xva, label=yva)
    bst = xgb.train(params, dtr, num_boost_round=MAX_ROUNDS, evals=[(dva, "val")], obj=obj,
                    custom_metric=_metric(rps_obj), early_stopping_rounds=PATIENCE, verbose_eval=False)
    return bst, bst.best_iteration + 1, float(bst.best_score)


def xgb_predict(bst, X, rps_obj=False) -> np.ndarray:
    p = bst.predict(xgb.DMatrix(X), output_margin=rps_obj).reshape(-1, 3)
    return softmax(p) if rps_obj else p


class CatRPS:
    """Validation RPS for CatBoost's overfitting detector."""

    def is_max_optimal(self):
        return False

    def evaluate(self, approxes, target, weight):
        # plain loops: CatBoost compiles this method with numba when numba is installed
        a0, a1, a2 = approxes[0], approxes[1], approxes[2]
        s = 0.0
        for i in range(len(target)):
            m = max(a0[i], a1[i], a2[i])
            e0, e1, e2 = np.exp(a0[i] - m), np.exp(a1[i] - m), np.exp(a2[i] - m)
            z = e0 + e1 + e2
            aw = 1.0 if target[i] == 0 else 0.0
            al = 1.0 if target[i] == 2 else 0.0
            s += 0.5 * ((e0 / z - aw) ** 2 + (e2 / z - al) ** 2)
        return s, float(len(target))

    def get_final_error(self, error, weight):
        return error / weight


def cat_train(Xtr, ytr, cfg, rounds=None, Xva=None, yva=None, nthread=NTHREAD):
    kw = dict(loss_function="MultiClass", learning_rate=cfg["learning_rate"], depth=cfg["depth"],
              l2_leaf_reg=cfg["l2_leaf_reg"], random_seed=SEED, thread_count=nthread, verbose=False,
              allow_writing_files=False)
    if Xva is None:
        m = CatBoostClassifier(iterations=rounds, **kw)
        m.fit(Xtr, ytr)
        return m, rounds, None
    m = CatBoostClassifier(iterations=MAX_ROUNDS, eval_metric=CatRPS(), od_type="Iter", od_wait=PATIENCE,
                           use_best_model=False, **kw)
    m.fit(Xtr, ytr, eval_set=(Xva, yva))
    best = m.get_best_iteration() + 1
    return m, best, float(rps(m.predict_proba(Xva, ntree_end=best), yva).mean())


def cat_predict(m, X) -> np.ndarray:
    return m.predict_proba(X)


def train(kind, Xtr, ytr, cfg, rounds=None, Xva=None, yva=None, **kw):
    return (xgb_train if kind == "xgb" else cat_train)(Xtr, ytr, cfg, rounds, Xva, yva, **kw)


def predict(kind, model, X, **kw) -> np.ndarray:
    return xgb_predict(model, X, **kw) if kind == "xgb" else cat_predict(model, X)


def fit_predict(kind, cfg, X, y, tr, va, refit, test, **kw) -> tuple[np.ndarray, int, float]:
    """Train on tr, early-stop on va, refit on refit rows with the stopped count, predict test rows."""
    _, rounds, val = train(kind, X[tr], y[tr], cfg, Xva=X[va], yva=y[va], **kw)
    model, _, _ = train(kind, X[refit], y[refit], cfg, rounds=rounds, **kw)
    return predict(kind, model, X[test], **{k: v for k, v in kw.items() if k == "rps_obj"}), rounds, val
