"""Ablations A1 to A9 (one per explanation of why ETAS wins); A3 and A7 come from the method and stability parts.

    uv run python -m etas_vs_neural_point_processes.run --part ablations
"""

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import clean
from .clean import RESULTS, SCORES, UNITS
from .run import KEY_UNITS, SEED, _set_threads, log, published, write_json

ABL = RESULTS / "ablations"
ABL_SCORES = SCORES / "ablations"


def _judged_scores(unit, params, beta, tag, **kw):
    from . import etasfit
    dm = kw.get("delta_m", clean.DELTA_M)
    judged = etasfit.rewrite_reference(params, dm / 2)
    pe, sc = etasfit.evaluate(unit, judged, beta, seed=SEED, **kw)
    ABL_SCORES.mkdir(parents=True, exist_ok=True)
    pe.to_csv(ABL_SCORES / f"{tag}_{unit}.csv", index=False)
    return sc


def fit_task(tag, unit, kw):
    """Refit ETAS with modified settings, then score the judged model; returns parameters and scores."""
    _set_threads(1)
    import logging
    logging.getLogger("etas").setLevel(logging.WARNING)
    from . import etasfit
    t0 = time.perf_counter()
    kw = dict(kw)
    n_table = kw.pop("n_table", 1_000_000)
    catalog = None
    if kw.pop("int_rounding", False):
        catalog = clean.load_raw(unit)
        catalog["magnitude"] = clean.round_int(catalog["magnitude"])
    score = kw.pop("score", True)
    md = etasfit.metadata(unit, catalog=catalog, **kw)
    calc, _, fit_s = etasfit.invert(md, record=False)
    p = etasfit.theta_dict(calc)
    out = {"tag": tag, "unit": unit, "params": p, "beta": float(calc.beta), "fit_seconds": fit_s,
           "readable": etasfit.readable(p, calc.beta, calc.area), "n_targets": int(len(calc.target_events))}
    if score:
        ev_kw = {k: kw[k] for k in ("mc", "delta_m") if k in kw}
        out["scores"] = _judged_scores(unit, p, calc.beta, tag, catalog=catalog, n=n_table, **ev_kw)
    if kw.get("free_background"):
        te = calc.target_events
        te[["time", "latitude", "longitude", "P_background"]].to_csv(ABL_SCORES / f"{tag}_targets_{unit}.csv")
    out["seconds"] = time.perf_counter() - t0
    return out


def a2_history_cuts(unit):
    """A2: the judged ETAS scored with its history cut to the 20 most recent events and to the last 30 days."""
    from . import kernels
    e = json.loads((RESULTS / f"etas_{unit}.json").read_text())
    ev = clean.event_set(unit)
    test = (ev["window"] == "test").to_numpy()
    area = clean.region_area(unit)
    out = {}
    for name, kw in (("full", {}), ("last20", {"hist_n": 20}), ("last30days", {"hist_days": 30.0})):
        sc = kernels.score_etas(ev, test, e["judged_params"], UNITS[unit].mc, area, **kw)
        out[name] = sc
    return out


def a4_score(unit, fit):
    """A4: flETAS scored with its smoothed background: rate sum(P_background) / T, density a Gaussian smoothing
    (variance bw_sq = 1 km²) of the training events weighted by their background probabilities, normalised over R
    on the 0.005° / 0.02° grid."""
    from . import etasfit, kernels
    from .kernels import EARTH_RADIUS
    te = pd.read_csv(ABL_SCORES / f"A4_flETAS_targets_{unit}.csv", parse_dates=["time"])
    u = UNITS[unit]
    T = (pd.Timestamp(u.timewindow_end) - pd.Timestamp(u.timewindow_start)) / pd.Timedelta(days=1)
    rate = te["P_background"].sum() / T
    lat0, lat1, lon0, lon1 = clean.region_bounds(unit)
    step = 0.005 if unit == "SanJac_10" else 0.02
    glat = np.arange(lat0 + step / 2, lat1, step)
    glon = np.arange(lon0 + step / 2, lon1, step)
    GA, GO = np.meshgrid(glat, glon, indexing="ij")
    cell = (math.radians(step) * EARTH_RADIUS) ** 2 * np.cos(np.radians(GA))

    def smooth(lat, lon):
        out = np.zeros(len(lat))
        w = te["P_background"].to_numpy()
        sl, so = np.radians(te["latitude"].to_numpy()), np.radians(te["longitude"].to_numpy())
        for k in range(0, len(lat), 2000):
            la, lo = np.radians(lat[k:k + 2000])[:, None], np.radians(lon[k:k + 2000])[:, None]
            dy = (la - sl) * EARTH_RADIUS
            dx = (lo - so) * EARTH_RADIUS * np.cos(la)
            out[k:k + 2000] = (w * np.exp(-0.5 * (dx * dx + dy * dy))).sum(axis=1) / (2 * math.pi)
        return out

    Z = (smooth(GA.ravel(), GO.ravel()) * cell.ravel()).sum()
    ev = clean.event_set(unit)
    test = (ev["window"] == "test").to_numpy()
    judged = etasfit.rewrite_reference(fit["params"], clean.DELTA_M / 2)
    t = kernels.days(ev["time"])
    lat = np.radians(ev["latitude"].to_numpy(float))
    lon = np.radians(ev["longitude"].to_numpy(float))
    A, d, M = kernels.etas_source_terms(judged, ev["magnitude"].to_numpy(float), u.mc)
    c, p, tau = 10 ** judged["log10_c"], 1 + judged["omega"], 10 ** judged["log10_tau"]
    tab = kernels.TimeTable(c, p, tau)
    targets = np.flatnonzero(test)
    dens = rate * smooth(ev["latitude"].to_numpy()[targets], ev["longitude"].to_numpy()[targets]) / Z
    lam, star, Lam = kernels.score_targets(t, lat, lon, A, M, d, kernels.KIND_POWER, judged["rho"], 0.0,
                                           np.zeros(len(targets)), dens, rate, targets, t[targets - 1], c, p, tau,
                                           *tab.args(), 0, 0.0)
    return kernels.per_event(lam, star, Lam)


def a5b_region_normalised(unit, n_draws=2000):
    """A5(b): the compensator integrates each source's spatial kernel over R (Monte Carlo per source)."""
    from . import kernels
    e = json.loads((RESULTS / f"etas_{unit}.json").read_text())
    pj = e["judged_params"]
    ev = clean.event_set(unit)
    test = (ev["window"] == "test").to_numpy()
    mags = ev["magnitude"].to_numpy(float)
    A, d, M = kernels.etas_source_terms(pj, mags, UNITS[unit].mc)
    lat0, lat1, lon0, lon1 = clean.region_bounds(unit)
    rng = np.random.default_rng(SEED)
    frac = np.empty(len(ev))
    la, lo = ev["latitude"].to_numpy(), ev["longitude"].to_numpy()
    for i in range(len(ev)):
        r = np.sqrt(d[i] * (rng.random(n_draws) ** (-1 / pj["rho"]) - 1))
        th = rng.random(n_draws) * 2 * np.pi
        y = la[i] + np.degrees(r * np.cos(th) / kernels.EARTH_RADIUS)
        x = lo[i] + np.degrees(r * np.sin(th) / (kernels.EARTH_RADIUS * math.cos(math.radians(la[i]))))
        frac[i] = np.mean((y >= lat0) & (y <= lat1) & (x >= lon0) & (x <= lon1))
    t = kernels.days(ev["time"])
    c, p, tau = 10 ** pj["log10_c"], 1 + pj["omega"], 10 ** pj["log10_tau"]
    tab = kernels.TimeTable(c, p, tau)
    targets = np.flatnonzero(test)
    mu = 10 ** pj["log10_mu"]
    area = clean.region_area(unit)
    lam, star, Lam = kernels.score_targets(t, np.radians(la), np.radians(lo), A, M * frac, d, kernels.KIND_POWER,
                                           pj["rho"], 0.0, np.zeros(len(targets)), np.full(len(targets), mu),
                                           mu * area, targets, t[targets - 1], c, p, tau, *tab.args(), 0, 0.0)
    return kernels.per_event(lam, star, Lam), {"mean_fraction_in_R": float(frac.mean()),
                                               "test_mean_fraction_in_R": float(frac[test].mean())}


def a9_integral_table(unit, n, seed):
    _set_threads(1)
    from . import etasfit
    e = json.loads((RESULTS / f"etas_{unit}.json").read_text())
    _, sc = etasfit.evaluate(unit, e["params"], e["beta"], n=n, seed=seed)
    return {"unit": unit, "n": n, "seed": seed, **sc["ETAS"]}


def paired(unit, a, b_name_or_frame, day=None):
    """Delta (a - b) on LL, TLL, SLL with the 30-day block bootstrap; ``a`` and ``b`` per-event dicts or frames in
    the order of the test events."""
    from . import bootstrap as bs
    n_days = clean.test_days(unit)
    idx = bs.resample_index(n_days, 30, seed=SEED)
    if day is None:
        ev = clean.event_set(unit)
        day = ev.loc[ev["window"] == "test", "day"].to_numpy()
    out = {}
    for comp in ("LL", "TLL", "SLL"):
        diff = np.asarray(a[comp]) - np.asarray(b_name_or_frame[comp])
        out[comp] = bs.compare(diff, day, n_days, idx)
    return out


def main(args, metrics):
    t0 = time.perf_counter()
    ABL.mkdir(parents=True, exist_ok=True)
    ABL_SCORES.mkdir(parents=True, exist_ok=True)
    tasks = []
    for u in KEY_UNITS:
        tasks += [("A1_no_magnitude_scaling", u, {"fixed_parameters": {"a": 0.0, "gamma": 0.0}}),
                  ("A4_flETAS", u, {"free_background": True}),
                  ("A5e_integer_rounding", u, {"int_rounding": True})]
    tasks += [("A5c_dm001_mc300", "SCEDC_30", {"delta_m": 0.01, "mc": 3.0}),
              ("A5d_dm001", "SanJac_10", {"delta_m": 0.01}),
              ("A6_mc12", "SanJac_10", {"mc": 1.2, "score": False}),
              ("A6_mc15", "SanJac_10", {"mc": 1.5, "score": False}),
              ("A6_mc33", "SCEDC_30", {"mc": 3.3, "score": False}),
              ("A8_WHITE", "WHITE_06", {})]
    a9_sizes = ((10 ** 5, range(5)), (10 ** 6, range(5)), (10 ** 7, range(1)))
    if args.smoke:
        tasks = [(tag, u, {**kw, "max_iterations": 3, "n_table": 10_000}) for tag, u, kw in tasks
                 if tag.startswith(("A1", "A5d"))]
        a9_sizes = ((10 ** 4, range(2)),)
    log(f"ablations: {len(tasks)} refits, {args.workers} workers")
    fits = {}
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {(tag, u): ex.submit(fit_task, tag, u, kw) for tag, u, kw in tasks}
        a9 = [ex.submit(a9_integral_table, u, n, s) for u in KEY_UNITS for n, seeds in a9_sizes for s in seeds]
        for k, f in futs.items():
            try:
                fits[k] = f.result()
            except Exception as exc:  # one failed ablation must not lose the others
                fits[k] = {"error": repr(exc)}
        a9 = [f.result() for f in a9]
    write_json("ablations/fits.json", {f"{k[0]}|{k[1]}": v for k, v in fits.items()})
    res = {"A9_integral_table": a9}
    main_scores = {u: pd.read_csv(SCORES / f"ETAS_judged_{u}.csv") for u in KEY_UNITS}
    src_scores = {u: pd.read_csv(SCORES / f"ETAS_source_{u}.csv") for u in KEY_UNITS}
    pub = published()[1]
    for u in KEY_UNITS:
        r = {}
        for tag in ("A1_no_magnitude_scaling", "A4_flETAS", "A5e_integer_rounding"):
            f = ABL_SCORES / f"{tag}_{u}.csv"
            if f.exists():
                r[tag] = {"main_minus_ablation": paired(u, main_scores[u], pd.read_csv(f)),
                          "readable": fits[(tag, u)].get("readable")}
        if (ABL_SCORES / f"A4_flETAS_{u}.csv").exists():
            fl = a4_score(u, fits[("A4_flETAS", u)])
            pd.DataFrame(fl).to_csv(ABL_SCORES / f"A4_flETAS_smoothbg_{u}.csv", index=False)
            r["A4_flETAS_smoothed_background"] = {"main_minus_ablation": paired(u, main_scores[u], fl)}
            ev = clean.event_set(u)
            day = ev.loc[ev["window"] == "test", "day"].to_numpy()
            counts = np.bincount(day, minlength=clean.test_days(u))
            quiet = counts[day] <= np.median(counts)
            d = main_scores[u]["LL"].to_numpy() - fl["LL"]
            r["A4_flETAS_smoothed_background"]["quiet_days_mean"] = float(d[quiet].mean())
            r["A4_flETAS_smoothed_background"]["active_days_mean"] = float(d[~quiet].mean())
        a1 = ABL_SCORES / f"A1_no_magnitude_scaling_{u}.csv"
        if a1.exists():
            a1s = pd.read_csv(a1)
            auto = pub[u]["AutoSTPP"]
            r["A1_no_magnitude_scaling"]["mean_LL"] = float(a1s["LL"].mean())
            r["A1_no_magnitude_scaling"]["minus_AutoSTPP_published"] = float(a1s["LL"].mean() - (auto[0] + auto[1]))
            sep = pd.read_csv(SCORES / f"Separable_{u}.csv")
            r["A1_no_magnitude_scaling"]["minus_Separable"] = paired(u, a1s, sep)
        cuts = a2_history_cuts(u)
        r["A2_history"] = {k: paired(u, cuts["full"], v) for k, v in cuts.items() if k != "full"}
        r["A2_history"]["own_scorer_vs_etas_evaluation_max_abs_LL"] = float(
            np.max(np.abs(cuts["full"]["LL"][1:] - main_scores[u]["LL"].to_numpy()[1:])))
        r["A5a_source_convention"] = {"judged_minus_source": paired(u, main_scores[u], src_scores[u])}
        b, info = a5b_region_normalised(u)
        r["A5b_region_normalised"] = {"judged_minus_ablation": paired(u, main_scores[u], b), **info}
        res[u] = r
    c = fits.get(("A5c_dm001_mc300", "SCEDC_30"), {})
    f = ABL_SCORES / "A5c_dm001_mc300_SCEDC_30.csv"
    if f.exists():
        s = pd.read_csv(f)
        res["A5c"] = {"n_test_events": int(len(s)), "mean": {k: float(s[k].mean()) for k in ("LL", "TLL", "SLL")},
                      "published_NPP": {m: {"LL": v[0] + v[1], "TLL": v[0], "SLL": v[1]}
                                        for m, v in pub["SCEDC_30"].items()}, "readable": c.get("readable")}
    f = ABL_SCORES / "A5d_dm001_SanJac_10.csv"
    if f.exists():
        from .run import run_csep
        dfit = fits[("A5d_dm001", "SanJac_10")]
        s = pd.read_csv(f)
        res["A5d"] = {"main_minus_ablation_unpaired_means": {k: float(main_scores["SanJac_10"][k].mean() - s[k].mean())
                                                              for k in ("LL", "TLL", "SLL")},
                      "readable": dfit["readable"],
                      "csep": run_csep("SanJac_10", dfit["params"], dfit["beta"], args.workers, args.n_cat,
                                       args.max_days, opts={"delta_m": 0.01}, tag="_A5d")}
    res["A6_completeness"] = {k[0]: v.get("readable") for k, v in fits.items() if k[0].startswith("A6")}
    w = fits.get(("A8_WHITE", "WHITE_06"), {})
    f = ABL_SCORES / "A8_WHITE_WHITE_06.csv"
    if f.exists():
        s = pd.read_csv(f)
        res["A8_WHITE"] = {"n_test_events": int(len(s)), "mean": {k: float(s[k].mean()) for k in ("LL", "TLL", "SLL")},
                           "published_NPP": {m: {"LL": v[0] + v[1], "TLL": v[0], "SLL": v[1]}
                                             for m, v in pub.get("WHITE_06", {}).items()},
                           "readable": w.get("readable"), "fit_seconds": w.get("fit_seconds")}
    if args.workers and (SCORES / "ETAS_targets_SanJac_10.csv").exists():
        from .run import run_csep
        e = json.loads((RESULTS / "etas_SanJac_10.json").read_text())
        res["csep_source_style_SanJac_10"] = run_csep("SanJac_10", e["params"], e["beta"], args.workers, args.n_cat,
                                                      args.max_days, opts={"source_style": True}, tag="_source_style")
    write_json("ablations/ablations.json", res)
    metrics["steps"]["ablations_seconds"] = time.perf_counter() - t0
