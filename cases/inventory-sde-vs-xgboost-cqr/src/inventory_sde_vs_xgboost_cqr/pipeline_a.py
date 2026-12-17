"""Pipeline A: one global XGBoost quantile model per refit, CQR per horizon and level, rearrangement.

Also the quantile-at-tau* baseline (XGBoost on the (L + 1)-day sum).  XGBoost trains one tree per level and round,
so fits run in parallel processes with one thread each (three times the throughput of one 8-thread fit here).
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import xgboost as xgb
from scipy import stats

from .data import extend_calendar, load
from .env import L
from .features import TYPES, Features
from .quantiles import C1_LEVELS, conformal_offsets, grid_cdf, pinball, rearrange, two_sided_offsets

H = 10
HL = H + L
HORIZONS = np.arange(1, HL + 1)
CAL_DAYS = 60
FOLDS = [(300, 340), (340, 380), (380, 420)]  # validation origins inside the training period
TUNE_STRIDE = 3  # tuning fits use every third origin (consecutive origins share most features)
N_TRIALS = 30
WORKERS = os.cpu_count() or 8

_F: Features | None = None
_SCALE: np.ndarray | None = None


def _init():
    global _F, _SCALE
    s = load()
    _F = Features(s.demand, s.price, extend_calendar(s.dates, HL))
    _SCALE = s.demand[:s.n_train].mean(0)


def _rows(kind, origins, horizons):
    X, tgt, j = _F.design(origins, horizons)
    o = np.repeat(origins, len(_SCALE) * len(horizons))
    if kind == "cum":
        return X, o + L, j, o
    return X, tgt, j, o


def _target(kind, tgt, j, o):
    return _F.cumulative_target(o, j, L + 1) if kind == "cum" else _F.target(tgt, j)


def _train(kind, params, levels, origins, cutoff):
    """Fit on rows whose target (the last day of the sum for 'cum') is before `cutoff`."""
    X, last, j, o = _rows(kind, origins, HORIZONS if kind == "multi" else np.array([1]))
    keep = last < cutoff
    X, last, j, o = X[keep], last[keep], j[keep], o[keep]
    dm = xgb.QuantileDMatrix(X, _target(kind, last, j, o), feature_types=TYPES, enable_categorical=True)
    p = dict(objective="reg:quantileerror", quantile_alpha=np.asarray(levels), tree_method="hist", nthread=1,
             max_cat_to_onehot=1, seed=0, max_depth=int(params["max_depth"]), learning_rate=params["learning_rate"],
             min_child_weight=params["min_child_weight"])
    return xgb.train(p, dm, num_boost_round=int(params["n_estimators"]))


def _predict(kind, bst, origins):
    horizons = HORIZONS if kind == "multi" else np.array([1])
    X, *_ = _rows(kind, origins, horizons)
    pred = bst.predict(xgb.DMatrix(X, feature_types=TYPES, enable_categorical=True))
    return pred.reshape(len(origins), len(_SCALE), len(horizons), -1)


def _cv_job(job):
    kind, params, levels, tau = job["kind"], job["params"], job["levels"], job.get("tau")
    losses = []
    for v0, v1 in FOLDS:
        bst = _train(kind, params, levels, np.arange(1, v0, TUNE_STRIDE), v0)
        origins = np.arange(v0, v1)
        pred = _predict(kind, bst, origins)
        if kind == "multi":
            hz = np.arange(H)
            y = _F.demand[origins[:, None, None] + hz[None, None, :], np.arange(len(_SCALE))[None, :, None]]
            lv = np.searchsorted(levels, C1_LEVELS)
            loss = pinball(pred[:, :, hz][..., lv], y, C1_LEVELS).mean(axis=(0, 2, 3))
        else:
            y = sum(_F.demand[origins + k] for k in range(L + 1))
            loss = pinball(pred[:, :, 0], y, np.array([tau]))[..., 0].mean(0)
        losses.append(np.mean(loss / _SCALE))
    return float(np.mean(losses))


def _fit_job(job):
    bst = _train(job["kind"], job["params"], job["levels"], np.arange(1, job["cutoff"]), job["cutoff"])
    return {name: _predict(job["kind"], bst, o) for name, o in job["predict"].items()}


def random_trials(n=N_TRIALS, seed=0):
    rng = np.random.default_rng(seed)
    return [dict(max_depth=int(rng.integers(2, 9)), learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
                 n_estimators=int(rng.integers(50, 401)),
                 min_child_weight=float(np.exp(rng.uniform(0, np.log(200))))) for _ in range(n)]


def monthly_jobs(kind, params, levels, starts, n_days, cal=True):
    """One fit per month origin T on targets before T - 60 (CQR) or before T (no calibration window); each
    predicts the test origins of its month and, with cal=True, origins T - 72 .. T - 1."""
    ends = list(starts[1:]) + [n_days]
    jobs = []
    for T, E in zip(starts, ends):
        predict = {"test": np.arange(T, E)}
        if cal:
            predict["cal"] = np.arange(T - CAL_DAYS - HL + 1, T)
        jobs.append(dict(kind=kind, params=params, levels=levels, cutoff=T - CAL_DAYS if cal else T, predict=predict))
    return jobs


def pool():
    return ProcessPoolExecutor(WORKERS, initializer=_init)


def calibrate(fits, starts, demand, scale, levels, mode="one_sided", rearr=True):
    """Calibrated test grids (n_test, J, HL, n_levels), and the copula correlation per month (HL, HL).

    mode: 'one_sided' (CQR per level), 'none', 'two_sided' (80 % and 90 % central intervals only)."""
    grids, corrs = [], []
    for fit, T in zip(fits, starts):
        cal_o = np.arange(T - CAL_DAYS - HL + 1, T)
        raw_cal, raw_test = fit["cal"], fit["test"]
        off = np.zeros((HL, len(levels)))
        cal_grid = raw_cal.copy()
        for h in range(HL):
            sel = (cal_o + h >= T - CAL_DAYS) & (cal_o + h <= T - 1)
            q = raw_cal[sel, :, h].reshape(-1, len(levels))
            y = demand[cal_o[sel] + h].reshape(-1)
            sc = np.tile(scale, sel.sum())
            if mode == "one_sided":
                off[h] = conformal_offsets(q, y, sc, levels)
            elif mode == "two_sided":
                for lo_lv, hi_lv, cov in [(0.05, 0.95, 0.9), (0.10, 0.90, 0.8)]:
                    i, k = np.searchsorted(levels, lo_lv), np.searchsorted(levels, hi_lv)
                    w = two_sided_offsets(q[:, i], q[:, k], y, sc, cov)
                    off[h, i], off[h, k] = -w, w
            cal_grid[:, :, h] = raw_cal[:, :, h] + off[h] * scale[None, :, None]
        g = raw_test + off[None, None] * scale[None, :, None, None]
        grids.append(rearrange(g) if rearr else g)
        corrs.append(pit_correlation(rearrange(cal_grid), cal_o, T, demand, levels))
    return np.concatenate(grids), corrs


def pit_correlation(cal_grid, cal_o, T, demand, levels):
    """Correlation across horizons of the normal scores of PIT values, origins whose 13 targets lie in the window."""
    full = (cal_o >= T - CAL_DAYS) & (cal_o + HL - 1 <= T - 1)
    o = cal_o[full]
    J = demand.shape[1]
    z = np.empty((len(o), J, HL))
    for h in range(HL):
        pit = grid_cdf(cal_grid[full, :, h].reshape(-1, len(levels)), levels, demand[o + h].reshape(-1))
        z[:, :, h] = stats.norm.ppf(np.clip(pit, 0.005, 0.995)).reshape(len(o), J)
    R = np.corrcoef(z.reshape(-1, HL).T)
    w, V = np.linalg.eigh(R)
    R = V @ np.diag(np.maximum(w, 1e-6)) @ V.T
    d = np.sqrt(np.diag(R))
    return R / d[:, None] / d[None, :]


def adaptive_grids(fits, starts, demand, scale, levels, gamma=0.005):
    """Adaptive conformal inference (Gibbs and Candes 2021) per level and horizon: the correction is the
    tau_t-quantile of the scaled scores of the last 60 outcomes known at the origin, and tau_t moves by
    gamma (tau - coverage) each day, coverage pooled over SKUs."""
    out = []
    n_lv = len(levels)
    tau_t = np.tile(levels, (HL, 1)).astype(float)
    history = {}  # (h, origin) -> corrected forecasts, to score coverage when the target is known
    for fit, T, E in zip(fits, starts, list(starts[1:]) + [demand.shape[0]]):
        cal_o = np.arange(T - CAL_DAYS - HL + 1, T)
        raw = np.concatenate([fit["cal"], fit["test"]])
        origins = np.concatenate([cal_o, np.arange(T, E)])
        grid = np.empty((E - T, demand.shape[1], HL, n_lv))
        for t in range(T, E):
            for h in range(HL):
                done = history.pop((h, t - h - 1), None)  # target t - 1 is now known
                if done is not None:
                    cov = (demand[t - 1][:, None] <= done).mean(0)
                    tau_t[h] = np.clip(tau_t[h] + gamma * (levels - cov), 0.001, 0.999)
                tg = origins + h
                sel = (tg >= t - CAL_DAYS) & (tg <= t - 1) & (origins < t)
                q = raw[sel, :, h].reshape(-1, n_lv)
                y = demand[tg[sel]].reshape(-1)
                E_sc = np.sort((y[:, None] - q) / np.tile(scale, sel.sum())[:, None], axis=0)
                k = np.clip(np.ceil(tau_t[h] * (len(E_sc) + 1)).astype(int), 1, len(E_sc)) - 1
                off = E_sc[k, np.arange(n_lv)]
                g = raw[origins == t][0, :, h] + off[None] * scale[:, None]
                grid[t - T, :, h] = g
                if t + h < demand.shape[0]:
                    history[(h, t)] = np.sort(g, axis=-1)
        out.append(rearrange(grid))
    return np.concatenate(out)
