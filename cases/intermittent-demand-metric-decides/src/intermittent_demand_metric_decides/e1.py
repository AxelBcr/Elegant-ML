"""E1, the source's single origin (months 1..39 for training, 40..51 forecast), and E1-S, Snyder, Ord and Beaumont's
45/6 split of 1,046 parts."""

import time
import warnings

import numpy as np

from . import local, pooled
from .data import snyder_subset
from .e2 import GRID_C, GRID_TP, GRID_TZ, pool
from .metrics import source_errors

ORIGIN, H = 39, 12
TARGETS = {  # source's value, absolute tolerance (C1 sub-table)
    "PR": {"mean_mase": (0.755, 0.005), "median_mase": (0.375, 0.010), "mean_mae": (0.41, 0.010), "mean_rmse": (0.73, 0.010)},
    "SES": {"mean_mase": (0.897, 0.020), "median_mase": (0.562, 0.030), "mean_mae": (0.55, 0.020), "mean_rmse": (0.78, 0.020)},
    "Theta": {"mean_mase": (0.914, 0.040), "median_mase": (0.482, 0.050), "mean_mae": (0.53, 0.030), "mean_rmse": (0.78, 0.030)},
    "ETS": {"mean_mase": (0.925, 0.020), "median_mase": (0.562, 0.030), "mean_mae": (0.56, 0.020), "mean_rmse": (0.80, 0.020)},
}


def _chunk(args):
    rows, arms, rule = args
    warnings.simplefilter("ignore")
    out = {a: [] for a in arms}
    errs = {a: 0 for a in arms}
    for row in rows:
        res = local.run_series(row, [ORIGIN], H, arms=arms, theta_rule=rule)
        for a in arms:
            out[a].append(res[a][0][0])
            errs[a] += res[a][2]
    return {a: np.array(v) for a, v in out.items()}, errs


def local_forecasts(y, arms, workers, rule="v8.13"):
    chunks = np.array_split(y, 4 * workers)
    with pool(workers) as ex:
        parts = list(ex.map(_chunk, [(c, arms, rule) for c in chunks]))
    fc = {a: np.concatenate([p[0][a] for p in parts]) for a in arms}
    errs = {a: sum(p[1][a] for p in parts) for a in arms}
    return fc, errs


def croston_e1(y, log):
    """Croston, SBA, TSB with constants chosen by one-month MSE at origins 33..38 (targets 34..39)."""
    out, chosen = {}, {}
    for arm in ("Croston", "SBA", "TSB"):
        grid = [(az, ap) for az in GRID_TZ for ap in GRID_TP] if arm == "TSB" else [(a,) for a in GRID_C]
        best = None
        for c in grid:
            fc = local.tsb_path(y, *c) if arm == "TSB" else local.croston_path(y, c[0], sba=arm == "SBA")
            mse = float(((y[:, 33:39] - fc[:, 33:39]) ** 2).mean())
            if best is None or mse < best[0]:
                best = (mse, c, fc)
        out[arm] = np.repeat(best[2][:, ORIGIN:ORIGIN + 1], H, 1)
        chosen[arm] = best[1]
    log(f"E1 Croston family constants (one-month MSE, origins 33..38): {chosen}")
    return out, chosen


def forecasts(y, workers, log=print):
    """Raw (unrounded) 12-month forecasts of every E1 arm from origin 39, with the source's NA rule applied."""
    t0 = time.time()
    fc = {"Zero": np.zeros((y.shape[0], H))}
    X, t, _, _ = pooled.design(y, ORIGIN)
    beta_pr = pooled.fit_ols(X, t)
    fc["PR"] = pooled.forecast_recursive(y, ORIGIN, beta_pr, H)
    beta_q = pooled.fit_quantile(X, t, 0.5)[0]
    fc["PQR-0.5"] = pooled.forecast_recursive(y, ORIGIN, beta_q, H)
    loc, errs = local_forecasts(y, ("SES", "Theta", "ETS", "ADIDA"), workers)
    fc.update(loc)
    m, errs_m = local_forecasts(y, ("Theta",), workers, rule="master")
    fc["Theta (master rule)"] = m["Theta"]
    errs["Theta (master rule)"] = errs_m["Theta"]
    cro, chosen = croston_e1(y, log)
    fc.update(cro)
    fc = {k: np.nan_to_num(v, nan=0.0) for k, v in fc.items()}
    log(f"E1 forecasts: {time.time() - t0:.0f} s; seasonal-naive fallbacks {errs}")
    return fc, {"fallbacks": errs, "croston_constants": chosen, "pr_beta": beta_pr.tolist(),
                "pqr05_beta": beta_q.tolist()}


def score(y, fc, rounding=True, parts=None):
    parts = np.arange(y.shape[0]) if parts is None else parts
    train, test = y[parts, :ORIGIN], y[parts, ORIGIN:ORIGIN + H]
    table = {}
    for arm, f in fc.items():
        f = f[parts]
        r = source_errors(np.round(f) if rounding else f, test, train)
        r["negative_forecasts"] = int((f < 0).sum())
        table[arm] = r
    return table


def c1(table) -> dict:
    cells = []
    for arm, tg in TARGETS.items():
        for k, (v, tol) in tg.items():
            got = table[arm][k]
            cells.append({"arm": arm, "metric": k, "source": v, "tolerance": tol, "reproduced": got,
                          "match": bool(abs(got - v) <= tol + 1e-12)})
    first = {k: min(TARGETS, key=lambda a: table[a][k]) == "PR" for k in ("mean_mase", "mean_mae", "mean_rmse")}
    n_match = sum(c["match"] for c in cells)
    return {"cells": cells, "n_match": n_match, "pr_first": first, "match": n_match >= 13 and all(first.values())}


def e1s(y, complete) -> dict:
    """Zero forecast against the static mean on Snyder, Ord and Beaumont's 1,046 parts, months 46..51."""
    sub = snyder_subset(y, complete)
    ys = y[sub]
    est, hold = ys[:, :45], ys[:, 45:51]
    scale = np.abs(np.diff(est, axis=1)).mean(1)
    mean = est.mean(1)
    out = {"n_parts": int(sub.sum())}
    for name, f in (("zero", np.zeros(len(ys))), ("static_mean", mean)):
        out[f"M_{name}"] = float((np.abs(hold - f[:, None]).mean(1) / scale).mean())
        out[f"M_ltd_{name}"] = float((np.abs(hold.sum(1) - 6 * f) / scale).mean())
    out["R_multistep"] = 100 * (np.log(out["M_static_mean"]) - np.log(out["M_zero"]))
    out["R_ltd"] = 100 * (np.log(out["M_ltd_static_mean"]) - np.log(out["M_ltd_zero"]))
    return out
