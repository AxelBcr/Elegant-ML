"""C8 (PARAMS) and C10: parametric bootstrap of the ETAS fit and refits over training windows.

Each refit runs in its own process; a refit that runs longer than 20 minutes (simulation time excluded) is stopped
and counted as failed.
"""

import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import clean
from .clean import RESULTS, SCORES, UNITS
from .run import KEY_UNITS, SEED, log, write_json

N_BOOT = 30
REFIT_CAP = 20 * 60
BURN_IN_YEARS = 100
WINDOW_ENDS = {"SanJac_10": ["2012-01-01", "2013-01-01", "2014-01-01", "2015-01-01"],
               "SCEDC_30": ["1997-01-01", "2001-01-01", "2005-01-01", "2009-01-01"]}
TRAINING_ONLY = {"SanJac_10": "2014-01-01", "SCEDC_30": "2005-01-01"}
BOUNDS = {"background_per_day": ("relative", 0.20), "eta": ("width", 0.10), "p": ("width", 0.15),
          "log10_c": ("width", 0.5), "log10_tau": ("width", 0.5), "log10_d": ("width", 0.5),
          "alpha": ("width", 0.3), "gamma": ("width", 0.3), "rho": ("width", 0.3), "b": ("width", 0.06)}
WORK = clean.DATA / "stability"


def _job(kind, unit, k, params, beta, out_path, marker, max_iterations=200, burn_in_years=BURN_IN_YEARS):
    import logging
    logging.getLogger("etas").setLevel(logging.WARNING)
    from shapely.geometry import Polygon
    from etas.simulation import generate_catalog
    from . import etasfit
    try:
        u = UNITS[unit]
        t0 = time.perf_counter()
        cfg_theta0 = clean.source_config(unit)["theta_0"]
        if kind == "boot":
            np.random.seed(SEED + 1000 * KEY_UNITS.index(unit) + k)
            start = pd.Timestamp(u.auxiliary_start) - pd.DateOffset(years=burn_in_years)
            cat = generate_catalog(Polygon(clean.shape_coords(unit)), start, pd.Timestamp(u.testwindow_end),
                                   {**params, "log10_iota": None}, mc=u.mc, beta_main=beta, delta_m=clean.DELTA_M)
            cat = cat[cat["time"] >= pd.Timestamp(u.auxiliary_start)].sort_values("time")
            cat = cat.reset_index(drop=True)
            cat["index"] = np.arange(len(cat))
            sim_s = time.perf_counter() - t0
            Path(marker).write_text(str(time.time()))
            md = etasfit.metadata(unit, catalog=cat, theta_0=cfg_theta0, max_iterations=max_iterations)
        else:
            sim_s = 0.0
            Path(marker).write_text(str(time.time()))
            md = etasfit.metadata(unit, theta_0=cfg_theta0, windows={"timewindow_end": k},
                                  max_iterations=max_iterations)
        calc, _, fit_s = etasfit.invert(md, record=False)
        p = etasfit.theta_dict(calc)
        res = {"kind": kind, "unit": unit, "k": k, "params": p, "beta": float(calc.beta), "iterations": int(calc.i),
               "simulation_seconds": sim_s, "fit_seconds": fit_s, "n_targets": int(len(calc.target_events)),
               "readable": etasfit.readable(p, calc.beta, calc.area)}
        if kind == "window" and k == TRAINING_ONLY[unit]:
            pe, sc = etasfit.evaluate(unit, p, calc.beta, seed=SEED)
            pe.to_csv(SCORES / f"ETAS_source_trainingonly_{unit}.csv", index=False)
            res["test_scores_source_convention"] = sc
        Path(out_path).write_text(json.dumps(res, default=float))
    except Exception:
        Path(out_path).write_text(json.dumps({"kind": kind, "unit": unit, "k": k, "error": traceback.format_exc()}))


def run_jobs(jobs, workers, max_iterations=200, burn_in_years=BURN_IN_YEARS):
    """Run (kind, unit, k, params, beta) jobs, ``workers`` at a time, stopping refits that pass REFIT_CAP."""
    WORK.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    pending = list(jobs)
    running = {}
    results = []
    while pending or running:
        while pending and len(running) < workers:
            kind, unit, k, params, beta = pending.pop(0)
            out = WORK / f"{kind}_{unit}_{k}.json"
            marker = WORK / f"{kind}_{unit}_{k}.started"
            if out.exists():
                results.append(json.loads(out.read_text()))
                continue
            marker.unlink(missing_ok=True)
            p = ctx.Process(target=_job, args=(kind, unit, k, params, beta, str(out), str(marker), max_iterations,
                                               burn_in_years))
            p.start()
            running[p] = (out, marker, kind, unit, k)
        time.sleep(5)
        for p, (out, marker, kind, unit, k) in list(running.items()):
            if not p.is_alive():
                p.join()
                results.append(json.loads(out.read_text()) if out.exists() else
                               {"kind": kind, "unit": unit, "k": k, "error": "no output"})
                del running[p]
            elif marker.exists() and time.time() - float(marker.read_text() or time.time()) > REFIT_CAP:
                p.terminate()
                p.join()
                res = {"kind": kind, "unit": unit, "k": k, "error": "refit over 20 minutes"}
                out.write_text(json.dumps(res))
                results.append(res)
                del running[p]
    return results


def summarise_boot(unit, results, estimate):
    ok = [r for r in results if "error" not in r]
    failed = len(results) - len(ok)
    table = {}
    all_ok = failed <= 3
    for q, (kind, bound) in BOUNDS.items():
        v = np.array([r["readable"][q] for r in ok])
        lo, hi = (float(np.percentile(v, 5)), float(np.percentile(v, 95))) if len(v) else (np.nan, np.nan)
        est = estimate[q]
        if kind == "relative":
            within = lo >= est * (1 - bound) and hi <= est * (1 + bound)
        else:
            within = (hi - lo) <= bound
        table[q] = {"estimate": est, "interval90": [lo, hi], "width": hi - lo, "bound": bound, "kind": kind,
                    "within": bool(within)}
        all_ok &= bool(within)
    raw = {k: [float(np.percentile([r["params"][k] for r in ok], 5)), float(np.percentile([r["params"][k] for r in ok],
                                                                                          95))]
           for k in ("log10_mu", "log10_k0", "a", "log10_c", "omega", "log10_tau", "log10_d", "gamma", "rho")} \
        if ok else {}
    return {"n_refits": len(results), "failed": failed, "bounds": table, "raw_intervals90": raw, "pass": all_ok,
            "refit_seconds_median": float(np.median([r["fit_seconds"] for r in ok])) if ok else None,
            "simulation_seconds_median": float(np.median([r["simulation_seconds"] for r in ok])) if ok else None}


def summarise_windows(unit, results, main):
    ok = sorted([r for r in results if "error" not in r], key=lambda r: r["k"])
    rows = {r["k"]: r["readable"] for r in ok}
    rows[UNITS[unit].timewindow_end] = main["readable"]
    spread = {}
    passed = True
    for q, (kind, bound) in BOUNDS.items():
        v = np.array([r[q] for r in rows.values()])
        if kind == "relative":
            s = float((v.max() - v.min()) / main["readable"][q])
            within = s <= 0.6
        else:
            s = float(v.max() - v.min())
            within = s <= 1.5 * bound
        spread[q] = {"spread": s, "within": bool(within)}
        passed &= bool(within)
    return {"fits": rows, "spread": spread, "pass": passed, "failed": len(results) - len(ok)}


def main(args, metrics):
    t0 = time.perf_counter()
    mains = {u: json.loads((RESULTS / f"etas_{u}.json").read_text()) for u in KEY_UNITS}
    ends = {u: [TRAINING_ONLY[u]] if args.smoke else WINDOW_ENDS[u] for u in KEY_UNITS}
    n_boot = 2 if args.smoke else N_BOOT
    jobs = [("window", u, end, None, None) for u in KEY_UNITS for end in ends[u]]
    jobs += [("boot", u, k, mains[u]["params"], mains[u]["beta"]) for u in KEY_UNITS for k in range(n_boot)]
    log(f"stability: {len(jobs)} refits, {args.workers} at a time")
    results = run_jobs(jobs, args.workers, max_iterations=3 if args.smoke else 200,
                       burn_in_years=2 if args.smoke else BURN_IN_YEARS)
    out = {}
    for u in KEY_UNITS:
        boot = [r for r in results if r["unit"] == u and r["kind"] == "boot"]
        win = [r for r in results if r["unit"] == u and r["kind"] == "window"]
        out[u] = {"bootstrap": summarise_boot(u, boot, mains[u]["readable"]),
                  "windows": summarise_windows(u, win, mains[u])}
        tr = [r for r in win if r.get("k") == TRAINING_ONLY[u] and "test_scores_source_convention" in r]
        if tr:
            s, m = tr[0]["test_scores_source_convention"]["ETAS"], mains[u]["scores"]["source"]["ETAS"]
            out[u]["C10"] = {"training_only": s, "main": m, "d_tll": s["tll"] - m["tll"], "d_sll": s["sll"] - m["sll"],
                             "match": bool(abs(s["tll"] - m["tll"]) <= 0.05 and abs(s["sll"] - m["sll"]) <= 0.05)}
    out["PARAMS_score"] = 2 if (all(out[u]["bootstrap"]["pass"] for u in KEY_UNITS)
                                and out["SanJac_10"]["windows"]["pass"]) else 1
    write_json("stability.json", out)
    metrics["steps"]["stability_seconds"] = time.perf_counter() - t0
