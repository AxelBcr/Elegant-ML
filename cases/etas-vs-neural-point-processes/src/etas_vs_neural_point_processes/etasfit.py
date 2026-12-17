"""ETAS inversion (etas 4.1.0, the source's configuration), the two scorings and the readable quantities.

Scorings of one fit:
- ``source``: parameters as fitted, scored by ``etas.evaluation`` (reference magnitude Mc in the evaluation, while the
  inversion uses Mc - dm/2); used for C1 and A5(a).
- ``judged``: the same model rewritten for the evaluation's reference magnitude Mc (log10 k0 + a dm / (2 ln 10),
  log10 d + gamma dm / (2 ln 10)); used for C3 to C5, C9 and GOAL.
"""

import io
import json
import logging
import time

import numpy as np
import pandas as pd
from etas.evaluation import ETASLikelihoodCalculation
from etas.inversion import (ETASParameterCalculation, branching_ratio, expected_aftershocks, parameter_array2dict,
                            parameter_dict2array, triggering_kernel)

from . import clean

PARAM_NAMES = ["log10_mu", "log10_iota", "log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho"]


def metadata(unit, catalog=None, mc=None, delta_m=clean.DELTA_M, windows=None, theta_0=None, **extra):
    """Inversion metadata from the source's configuration; ``catalog`` is the raw file (etas rounds and filters)."""
    cfg = clean.source_config(unit) if clean.UNITS[unit].source_dir else {}
    u = clean.UNITS[unit]
    w = dict(auxiliary_start=u.auxiliary_start, timewindow_start=u.timewindow_start,
             timewindow_end=u.timewindow_end, testwindow_end=u.testwindow_end)
    w.update(windows or {})
    if catalog is None:
        catalog = clean.load_raw(unit)
    cat = catalog[["index", "time", "latitude", "longitude", "magnitude"]].set_index("index")
    md = dict(catalog=cat, shape_coords=clean.shape_coords(unit), mc=u.mc if mc is None else mc, delta_m=delta_m,
              coppersmith_multiplier=cfg.get("coppersmith_multiplier", 100),
              theta_0=theta_0 or cfg.get("theta_0") or clean.source_config("SanJac_10")["theta_0"],
              name=unit, id="0", **w)
    md.update(extra)
    return md


def invert(md, record=True, quiet=True):
    """Run prepare() and invert(); returns (calc, iterates, seconds). ``iterates`` are the parameter vectors of each
    M step, the values that invert() logs as new parameters."""
    if quiet:
        logging.getLogger("etas").setLevel(logging.WARNING)
    t0 = time.perf_counter()
    calc = ETASParameterCalculation(md)
    calc.prepare()
    iterates = []
    if record:
        orig = calc.optimize_parameters

        def recorded(theta_0, *a, **k):
            th = orig(theta_0, *a, **k)
            iterates.append(np.array(th, dtype=float))
            return th

        calc.optimize_parameters = recorded
    calc.invert()
    return calc, iterates, time.perf_counter() - t0


def theta_dict(calc):
    return {k: (None if v is None else float(v)) for k, v in parameter_array2dict(calc.theta).items()} \
        if not isinstance(calc.theta, dict) else {k: (None if v is None else float(v)) for k, v in calc.theta.items()}


def rewrite_reference(params, a_shift):
    """The same model with its reference magnitude raised by ``a_shift`` (dm/2): k0 and d absorb the shift."""
    p = dict(params)
    p["log10_k0"] = p["log10_k0"] + p["a"] * a_shift / np.log(10)
    p["log10_d"] = p["log10_d"] + p["gamma"] * a_shift / np.log(10)
    return p


def evaluate(unit, params, beta, catalog=None, mc=None, delta_m=clean.DELTA_M, n=1_000_000, seed=0, windows=None,
             also=None):
    """Per-event LL, TLL, SLL of ``params`` on the test window with etas.evaluation, plus the Poisson scores.
    ``also``: further parameter sets with the same time kernel (c, omega, tau), scored with the same integral
    table; their results follow in a list."""
    import types
    md = metadata(unit, catalog=catalog, mc=mc, delta_m=delta_m, windows=windows)
    md.update(final_parameters=params, beta=beta, area=clean.region_area(unit))
    np.random.seed(seed)
    calc = ETASLikelihoodCalculation(md)
    _quiet(calc.prepare, n)
    _quiet(calc.evaluate_baseline_poisson_model)
    results = []
    for p in [params] + list(also or []):
        assert all(p[k] == params[k] for k in ("log10_c", "omega", "log10_tau"))
        calc.k0, calc.d, calc.mu = 10 ** p["log10_k0"], 10 ** p["log10_d"], 10 ** p["log10_mu"]
        calc.a, calc.gamma, calc.rho = p["a"], p["gamma"], p["rho"]
        for name in ("lambd", "lambd_star"):  # evaluate() replaces these methods by their result arrays
            setattr(calc, name, types.MethodType(getattr(ETASLikelihoodCalculation, name), calc))
        scores = _quiet(calc.evaluate)
        idx = calc.indexes_in_test_window
        cat = calc.catalog.iloc[idx]
        per_event = pd.DataFrame({
            "time": cat["time"].to_numpy(), "latitude": cat["latitude"].to_numpy(),
            "longitude": cat["longitude"].to_numpy(), "magnitude": cat["magnitude"].to_numpy(),
            "LL": calc.LL[idx], "TLL": calc.TLL[idx], "SLL": calc.SLL[idx],
            "int_lambd": calc.int_lambd[idx], "lambd": calc.lambd[idx], "lambd_star": calc.lambd_star[idx]})
        results.append((per_event, {"ETAS": {k: float(v) for k, v in scores.items()},
                                    "Poisson": {k: float(v) for k, v in calc.Poisson_scores.items()}}))
    return results[0] if also is None else results


def _quiet(fn, *a):
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def training_loglik(calc, theta):
    """Exact training log-likelihood of ``theta`` as the EM defines it: the log term over the inversion's
    source-target pairs (pair cutoff included) and the integral over R x [timewindow_start, timewindow_end],
    the kernel at the inversion's reference magnitude Mc - dm/2."""
    mref = calc.m_ref - calc.delta_m / 2
    pairs = calc.distances
    g = triggering_kernel([pairs["time_distance"].to_numpy(), pairs["spatial_distance_squared"].to_numpy(),
                           pairs["source_magnitude"].to_numpy(), None], [theta, mref])
    mu = 10 ** theta[0]
    tgt = pairs.index.get_level_values("target_id").to_numpy()
    lam = pd.Series(g).groupby(tgt).sum().reindex(calc.target_events.index, fill_value=0.0).to_numpy() + mu
    src = calc.source_events
    integral = mu * calc.area * calc.timewindow_length + expected_aftershocks(
        [src["source_magnitude"].to_numpy(), src["pos_source_to_start_time_distance"].to_numpy(),
         src["source_to_end_time_distance"].to_numpy()], [theta[2:], mref]).sum()
    return float(np.log(lam).sum() - integral)


def readable(params, beta, area):
    """The readable quantities of the write-up's table."""
    th = parameter_dict2array(params)
    return {
        "background_per_day": float(10 ** params["log10_mu"] * area),
        "p": float(1 + params["omega"]),
        "c_seconds": float(10 ** params["log10_c"] * 86400),
        "tau_days": float(10 ** params["log10_tau"]),
        "alpha": float(params["a"] - params["rho"] * params["gamma"]),
        "gamma": float(params["gamma"]),
        "rho": float(params["rho"]),
        "sqrt_d_m": float(np.sqrt(10 ** params["log10_d"]) * 1000),
        "log10_c": float(params["log10_c"]), "log10_tau": float(params["log10_tau"]),
        "log10_d": float(params["log10_d"]),
        "b": float(beta / np.log(10)),
        "eta": float(branching_ratio(th, beta)),
    }


def save_params(path, params, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"params": params, **(extra or {})}, indent=1, default=float))
