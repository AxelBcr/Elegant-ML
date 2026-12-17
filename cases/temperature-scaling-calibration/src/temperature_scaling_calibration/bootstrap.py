"""Fitting every method on one calibration set, scoring it on one test set, and the paired bootstrap replicate."""

from __future__ import annotations

import time

import numpy as np

from .calibrators import BBQ, HB, MS, TS, VS, ConfHB, Iso, Uncal
from .metrics import METRICS, all_metrics, softmax

METHODS = ["Uncal", "TS", "HB", "Iso", "BBQ", "VS", "MS", "MS-ODIR", "conf-HB", "MS-ODIR-zero"]
EXTRAS = ["T", "se_T", "grad_ok", "residual", "vs_w_cv", "ms_nit", "odir_nit", "odir_offdiag"]
LEVEL_90 = (5.0, 95.0)
LEVEL_BASE = (100 * 0.10 / 6, 100 * (1 - 0.10 / 6))


def draw_indices(b: int, d: int, n_cal: int, n_test: int):
    """Replicate b's calibration and test indices for image set d, shared by every network on that set."""
    rng = np.random.default_rng(np.random.SeedSequence([2026, b, d]))
    return rng.integers(0, n_cal, n_cal), rng.integers(0, n_test, n_test)


def interval(values, level=LEVEL_90):
    lo, hi = np.percentile(np.asarray(values), level, axis=0)
    return lo, hi


def fit_all(zc, yc, lam: float, mu: float, odir_start=None):
    """Every method of the main run fitted on (zc, yc); MS-ODIR uses (lam, mu) and an optional warm start."""
    times = {}
    t = time.perf_counter()
    ts = TS().fit(zc, yc)
    times["TS"] = time.perf_counter() - t
    models = {"Uncal": Uncal(), "TS": ts}
    for name, make in [
        ("HB", lambda: HB().fit(zc, yc)),
        ("Iso", lambda: Iso().fit(zc, yc)),
        ("BBQ", lambda: BBQ().fit(zc, yc)),
        ("VS", lambda: VS().fit(zc, yc, beta=ts.beta)),
        ("MS", lambda: MS().fit(zc, yc, beta=ts.beta)),
        ("MS-ODIR", lambda: MS(lam, mu, odir=True).fit(zc, yc, beta=ts.beta, start=odir_start)),
        ("conf-HB", lambda: ConfHB().fit(zc, yc)),
    ]:
        t = time.perf_counter()
        models[name] = make()
        times[name] = time.perf_counter() - t
    models["MS-ODIR-zero"] = models["MS-ODIR"].zero_offdiag()
    return models, times


def score_all(models, zt, yt):
    """(len(METHODS), len(METRICS)) metric matrix, the extras vector and the per-method outputs."""
    base_pred = softmax(zt).argmax(axis=1)
    outs = {m: models[m].predict(zt) for m in METHODS}
    M = np.array([all_metrics(o.q, o.conf, o.pred, yt, base_pred) for o in (outs[m] for m in METHODS)])
    ts, vs, ms, od = models["TS"], models["VS"], models["MS"], models["MS-ODIR"]
    extras = np.array([ts.T, ts.se_T, float(ts.grad_ok), ts.moment_residual(zt, yt),
                       vs.w.std() / vs.w.mean(), ms.nit, od.nit, od.offdiag_norm()])
    return M, extras, outs


def replicate(b: int, name: str, lam: float, mu: float, odir_start):
    """Paired bootstrap replicate b of one network (data read from the cached network table)."""
    from .data import load_networks

    net = load_networks()[name]
    ic, it = draw_indices(b, net.d, len(net.yc), len(net.yt))
    t = time.perf_counter()
    models, _ = fit_all(net.zc[ic], net.yc[ic], lam, mu, odir_start)
    M, extras, _ = score_all(models, net.zt[it], net.yt[it])
    return M, extras, time.perf_counter() - t
