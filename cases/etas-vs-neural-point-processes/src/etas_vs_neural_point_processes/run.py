"""The experiment, in parts.

    uv run python -m etas_vs_neural_point_processes.run --part method      # fits, C1 to C7 (the COST command)
    uv run python -m etas_vs_neural_point_processes.run --part theory      # C9
    uv run python -m etas_vs_neural_point_processes.run --part stability   # C8, C10
    uv run python -m etas_vs_neural_point_processes.run --part ablations   # A1 to A9

``--workers`` sets the number of processes and threads (default 8).
"""

import argparse
import os
import sys


def _set_threads(workers):
    os.environ["LOKY_MAX_CPU_COUNT"] = str(max(1, workers))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"


if __name__ == "__main__":
    _w = 8
    for i, a in enumerate(sys.argv):
        if a == "--workers":
            _w = int(sys.argv[i + 1])
    _set_threads(_w)
    os.environ.setdefault("NUMBA_NUM_THREADS", str(_w))

import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from importlib.metadata import version  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import clean  # noqa: E402
from .clean import RESULTS, SCORES, UNITS  # noqa: E402

KEY_UNITS = ("SanJac_10", "SCEDC_30")
NPP_NAMES = {"autoint": "AutoSTPP", "deep": "DeepSTPP", "neural_stpp": "NSTPP"}
SEED = 20261217


def published():
    """Per-run and mean TLL, SLL of the NPPs in out_metrics.csv (duplicated rows dropped)."""
    df = pd.read_csv(clean.DATA / "out_metrics.csv").drop_duplicates()
    df = df[df["model"].isin(NPP_NAMES)]
    df["model"] = df["model"].map(NPP_NAMES)
    means = {u: {m: (float(g["tll"].mean()), float(g["sll"].mean()), int(len(g)), float(g["tll"].std(ddof=1)),
                     float(g["sll"].std(ddof=1)))
                 for m, g in df[df["dataset"] == u].groupby("model")} for u in df["dataset"].unique()}
    return df, means


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=1, default=_default), encoding="utf-8")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)


def poisson_even_spread(unit, ev):
    """The source's Poisson baseline: rate on [auxiliary start, training end], expected test count spread evenly."""
    u = UNITS[unit]
    area = clean.region_area(unit)
    T = (pd.Timestamp(u.timewindow_end) - pd.Timestamp(u.auxiliary_start)) / pd.Timedelta(days=1)
    n_train = int((ev["time"] < u.timewindow_end).sum())
    mu = n_train / (area * T)
    Ttest = clean.test_days(unit)
    n_test = int((ev["window"] == "test").sum())
    per_event = area * mu * Ttest / n_test
    tll = np.log(mu * area) - per_event
    nll = per_event - np.log(mu)
    return {"mu": mu, "tll": float(tll), "sll": float(-nll - tll), "nll": float(nll)}


def with_days(ev, unit):
    out = ev.copy()
    out["t"] = (out["time"] - pd.Timestamp(UNITS[unit].auxiliary_start)) / pd.Timedelta(days=1)
    return out


def score_frame(ev, targets, sc, model):
    rows = ev.iloc[targets]
    return pd.DataFrame({"time": rows["time"].to_numpy(), "day": rows["day"].to_numpy(), "model": model,
                         "LL": sc["LL"], "TLL": sc["TLL"], "SLL": sc["SLL"], "int_lambd": sc["int_lambd"]})


def etas_task(unit, workers, max_iterations=None, n_table=1_000_000):
    _set_threads(workers)
    from . import etasfit
    t0 = time.perf_counter()
    md = etasfit.metadata(unit, **({"max_iterations": max_iterations} if max_iterations else {}))
    calc, iterates, fit_s = etasfit.invert(md)
    params = etasfit.theta_dict(calc)
    goal = [etasfit.training_loglik(calc, th) for th in iterates]
    t1 = time.perf_counter()
    out = {"unit": unit, "params": params, "beta": float(calc.beta), "n_iterations": int(calc.i),
           "n_target_events": int(len(calc.target_events)), "n_pairs": int(len(calc.distances)),
           "n_hat": float(calc.n_hat), "area": float(calc.area), "goal_loglik": goal, "fit_seconds": fit_s,
           "goal_seconds": time.perf_counter() - t1}
    judged = etasfit.rewrite_reference(params, clean.DELTA_M / 2)
    scores = {}
    t2 = time.perf_counter()
    both = etasfit.evaluate(unit, params, calc.beta, n=n_table, seed=SEED, also=[judged])
    SCORES.mkdir(parents=True, exist_ok=True)
    for name, (pe, sc) in zip(("source", "judged"), both):
        pe.to_csv(SCORES / f"ETAS_{name}_{unit}.csv", index=False)
        scores[name] = sc
    out["eval_seconds"] = time.perf_counter() - t2
    out["scores"] = scores
    out["judged_params"] = judged
    out["readable"] = etasfit.readable(params, calc.beta, calc.area)
    # background probabilities and the p_ij of the 10 largest training sources, for the theory part
    te = calc.target_events
    te[["time", "latitude", "longitude", "magnitude", "P_background"]].to_csv(SCORES / f"ETAS_targets_{unit}.csv")
    src = calc.catalog.loc[calc.catalog["time"] < calc.timewindow_end]
    top = src.sort_values("magnitude", ascending=False).index[:10]
    pij = calc.pij.reset_index()
    pij = pij[pij["source_id"].isin(top)][["source_id", "target_id", "Pij", "spatial_distance_squared",
                                           "time_distance", "source_magnitude"]]
    pij.to_csv(SCORES / f"ETAS_top10_pij_{unit}.csv", index=False)
    out["seconds"] = time.perf_counter() - t0
    return out


def baselines_task(unit, workers, etas_start_params, quick=False):
    _set_threads(1)
    import numba
    numba.set_num_threads(max(1, workers))
    from . import baselines as bl
    from .kernels import per_event
    t0 = time.perf_counter()
    u = UNITS[unit]
    ev = with_days(clean.event_set(unit, "int"), unit)
    area = clean.region_area(unit)
    T = lambda s: (pd.Timestamp(s) - pd.Timestamp(u.auxiliary_start)) / pd.Timedelta(days=1)  # noqa: E731
    Ts, Tv, Te, Tend = T(u.timewindow_start), T(u.validation_start), T(u.timewindow_end), T(u.testwindow_end)
    t = ev["t"].to_numpy()
    mref = u.mc - clean.DELTA_M / 2
    starts = bl.starts(etas_start_params, area, u.mc, mref, seed=SEED)
    if quick:
        starts = starts[:1]
    out = {"unit": unit, "starts": [list(map(float, s)) for s in starts]}
    val_idx = np.flatnonzero((t >= Tv) & (t < Te))
    fit_ev = ev[t < Tv]
    sm_best, sm_grid = bl.tune_smooth(unit, fit_ev, ev.iloc[val_idx])
    out["smooth_grid"] = sm_grid
    out["smooth_choice"] = sm_best

    def models(T_end, smooth):
        loo = smooth.density(ev["latitude"].to_numpy()[t < T_end], ev["longitude"].to_numpy()[t < T_end],
                             leave_one_out=True)
        sep = bl.Separable(unit, ev, Ts, T_end, smooth).fit(starts)
        hg = bl.HawkesGauss(unit, ev, Ts, T_end, None)
        j0 = int(np.searchsorted(t, Ts))
        hg.smooth = smooth
        hg.set_loo_density(loo[j0:])
        hg.fit(starts)
        return sep, hg

    def smooth_scores(smooth, rate, targets):
        s = smooth.density(ev["latitude"].to_numpy()[targets], ev["longitude"].to_numpy()[targets])
        dt = t[targets] - t[targets - 1]
        return per_event(rate * s, np.full(len(targets), rate), rate * dt)

    def poisson_scores(rate, targets):
        dt = t[targets] - t[targets - 1]
        return per_event(np.full(len(targets), rate / area), np.full(len(targets), rate), rate * dt)

    sm_v = bl.Smooth(unit, fit_ev["latitude"], fit_ev["longitude"], sm_best["k"], sm_best["eps"])
    rate_v = (t < Tv).sum() / Tv
    sep_v, hg_v = models(Tv, sm_v)
    val = {"Smooth": smooth_scores(sm_v, rate_v, val_idx), "Separable": sep_v.score(ev, val_idx),
           "HawkesGauss": hg_v.score(ev, val_idx)}
    out["validation_mean_LL"] = {k: float(np.mean(v["LL"])) for k, v in val.items()}
    out["strongest_non_neural"] = max(out["validation_mean_LL"], key=out["validation_mean_LL"].get)
    out["validation_params"] = {"Separable": sep_v.params(), "HawkesGauss": hg_v.params()}

    train = ev[t < Te]
    sm = bl.Smooth(unit, train["latitude"], train["longitude"], sm_best["k"], sm_best["eps"])
    rate = (t < Te).sum() / Te
    sep, hg = models(Te, sm)
    test_idx = np.flatnonzero(ev["window"].to_numpy() == "test")
    tests = {"Poisson": poisson_scores(rate, test_idx), "Smooth": smooth_scores(sm, rate, test_idx),
             "Separable": sep.score(ev, test_idx), "HawkesGauss": hg.score(ev, test_idx)}
    SCORES.mkdir(parents=True, exist_ok=True)
    for k, v in tests.items():
        score_frame(ev, test_idx, v, k).to_csv(SCORES / f"{k}_{unit}.csv", index=False)
    out["params"] = {"Separable": sep.params(), "HawkesGauss": hg.params(), "Smooth": sm_best, "rate_per_day": rate}
    out["fit"] = {"Separable": {"negll": float(sep.result.fun), "nit": int(sep.result.nit)},
                  "HawkesGauss": {"negll": float(hg.result.fun), "nit": int(hg.result.nit), "pairs": hg.n_pairs}}
    out["test_means"] = {k: {m: float(np.mean(v[m])) for m in ("LL", "TLL", "SLL")} for k, v in tests.items()}
    out["seconds"] = time.perf_counter() - t0
    return out


def csep_task(unit, params, beta, days, n_cat, opts=None):
    """CSEP tests of the given test days. ``opts``: delta_m (default 0.1), source_style (background near target
    events weighted by their background probability, events outside R kept as sources, as etas.simulation)."""
    _set_threads(1)
    from . import csep as cs
    from .simulate import DaySimulator
    opts = opts or {}
    dm = opts.get("delta_m", clean.DELTA_M)
    u = UNITS[unit]
    ev = clean.event_set(unit) if dm == clean.DELTA_M else _event_set_dm(unit, dm)
    t = (ev["time"] - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
    t = t.to_numpy()
    bounds = clean.region_bounds(unit)
    grid = cs.Grid(bounds, u.csep_cell, u.mc)
    area = clean.region_area(unit)
    test = ev[ev["window"] == "test"]
    obs = {int(d): (g["latitude"].to_numpy(), g["longitude"].to_numpy(), g["magnitude"].to_numpy())
           for d, g in test.groupby("day")}
    t_test0 = (pd.Timestamp(u.timewindow_end) - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
    bg = None
    if opts.get("source_style"):
        tg = pd.read_csv(SCORES / f"ETAS_targets_{unit}.csv")
        bg = (tg["latitude"].to_numpy(), tg["longitude"].to_numpy(), tg["P_background"].to_numpy())
    factory = lambda: DaySimulator(params, beta, u.mc, bounds, area, delta_m=dm, bg_points=bg)  # noqa: E731
    hist = (t, ev["latitude"].to_numpy(), ev["longitude"].to_numpy(), ev["magnitude"].to_numpy())
    return cs.run_days(factory, grid, hist, obs, [(d, t_test0 + d) for d in days], n_cat, SEED,
                       drop_outside=not opts.get("source_style", False))


def _event_set_dm(unit, dm):
    """Events inside or on R with magnitudes on a ``dm`` grid (raw magnitudes for dm = 0.01), at least Mc."""
    u = UNITS[unit]
    df = clean.load_raw(unit)
    df = df[clean.inside_region(df, unit)].copy()
    df["magnitude"] = np.round(df["magnitude"] / dm) * dm
    df = df[(df["magnitude"] >= u.mc - 1e-9) & (df["time"] >= u.auxiliary_start) & (df["time"] < u.testwindow_end)]
    df = df.sort_values("time").reset_index(drop=True)
    df["window"] = np.where(df["time"] < u.timewindow_start, "auxiliary",
                            np.where(df["time"] < u.timewindow_end, "training", "test"))
    t0 = pd.Timestamp(u.timewindow_end)
    df["day"] = np.where(df["window"] == "test", ((df["time"] - t0) // pd.Timedelta(days=1)).astype(int), -1)
    return df


def run_csep(unit, params, beta, workers, n_cat, max_days=None, opts=None, tag=""):
    from . import csep as cs
    n_days = clean.test_days(unit)
    days = list(range(n_days))[:max_days]
    chunks = [days[i::workers * 4] for i in range(workers * 4)]
    chunks = [c for c in chunks if c]
    res, selfs, secs = [], [], 0.0
    with ProcessPoolExecutor(workers) as ex:
        for r, s, sec in ex.map(csep_task, [unit] * len(chunks), [params] * len(chunks), [beta] * len(chunks), chunks,
                                [n_cat] * len(chunks), [opts] * len(chunks)):
            res += r
            selfs += s
            secs += sec
    order = np.argsort([r["day"] for r in res])
    res = [res[i] for i in order]
    selfs = [selfs[i] for i in order]
    summary = cs.summarise(res, selfs)
    pd.DataFrame([{"day": r["day"], "n_obs": r["n_obs"], "n_mean": r["n_mean"],
                   **{f"{k}_d1": r[k][0] for k in cs.TESTS}, **{f"{k}_d2": r[k][1] for k in cs.TESTS}}
                  for r in res]).to_csv(RESULTS / f"csep_days_{unit}{tag}.csv", index=False)
    summary["n_catalogs"] = n_cat
    summary["cpu_seconds"] = secs
    return summary


def load_scores(unit, model):
    f = SCORES / f"{model}_{unit}.csv"
    return pd.read_csv(f, parse_dates=["time"]) if f.exists() else None


def comparisons(unit, etas_name="judged"):
    from . import bootstrap as bs
    etas = load_scores(unit, f"ETAS_{etas_name}")
    u = UNITS[unit]
    t0 = pd.Timestamp(u.timewindow_end)
    etas["day"] = ((etas["time"] - t0) // pd.Timedelta(days=1)).astype(int)
    n_days = clean.test_days(unit)
    idx = {b: bs.resample_index(n_days, b, seed=SEED) for b in (1, 7, 30, 90)}
    key = etas["time"].astype("int64")
    out = {}
    for model in ("Poisson", "Smooth", "Separable", "HawkesGauss", "AutoSTPP", "DeepSTPP"):
        other = load_scores(unit, model)
        if other is None:
            continue
        m = pd.merge(etas, other, on="time", suffixes=("", "_o"), validate="one_to_one")
        assert len(m) == len(etas), (unit, model, len(m), len(etas))
        out[model] = {}
        for comp in ("LL", "TLL", "SLL"):
            diff = (m[comp] - m[f"{comp}_o"]).to_numpy()
            out[model][comp] = {f"block{b}": bs.compare(diff, m["day"].to_numpy(), n_days, ix) for b, ix in idx.items()}
            out[model][comp]["mean_other"] = float(m[f"{comp}_o"].mean())
    for model, (tll, sll, *_rest) in published()[1][unit].items():
        if model in out:
            continue
        ref = {"LL": tll + sll, "TLL": tll, "SLL": sll}
        out[f"{model}_published"] = {
            comp: {"block30": bs.compare_unpaired(etas[comp].to_numpy(), etas["day"].to_numpy(), n_days, idx[30],
                                                  ref[comp]), "mean_other": ref[comp]} for comp in ref}
    return out, etas


def breakdowns(unit, etas, others):
    """Delta on total LL by quiet and active days and by year, and the cumulative information gain."""
    res = {}
    counts = etas.groupby("day").size()
    med = counts.reindex(range(clean.test_days(unit)), fill_value=0).median()
    for model, sc in others.items():
        m = pd.merge(etas, sc, on="time", suffixes=("", "_o"))
        m["d"] = m["LL"] - m["LL_o"]
        nday = m.groupby("day")["d"].transform("size")
        res[model] = {"quiet_days": float(m.loc[nday <= med, "d"].mean()),
                      "active_days": float(m.loc[nday > med, "d"].mean()),
                      "by_year": {int(y): float(g["d"].mean()) for y, g in m.groupby(m["time"].dt.year)},
                      "cumulative": m["d"].cumsum().iloc[::max(1, len(m) // 200)].round(3).tolist()}
    return res


def method_part(args, metrics):
    from . import fetch
    t_all = time.perf_counter()
    fetch.fetch(verbose=False)
    cleaning = {}
    for unit in KEY_UNITS:
        clean.event_set(unit, "etas", log=cleaning)
        clean.event_set(unit, "int", log=cleaning)
    write_json("cleaning.json", cleaning)
    clean.write_scedc_clean()
    w = args.workers
    log(f"stage A: ETAS fits and baselines, {w} workers")
    tA = time.perf_counter()
    start_params = {u: clean.source_parameters(u)["final_parameters"] for u in KEY_UNITS}
    with ProcessPoolExecutor(4) as ex:
        fe = {u: ex.submit(etas_task, u, max(1, w // 4), *((3, 10_000) if args.smoke else ())) for u in KEY_UNITS}
        fb = {u: ex.submit(baselines_task, u, max(1, (w - 2) // 2), start_params[u], args.quick) for u in KEY_UNITS}
        etas = {u: f.result() for u, f in fe.items()}
        base = {u: f.result() for u, f in fb.items()}
    metrics["steps"]["method_stageA_fits_seconds"] = time.perf_counter() - tA
    log("stage A done")
    for u in KEY_UNITS:
        write_json(f"etas_{u}.json", etas[u])
        write_json(f"baselines_{u}.json", base[u])
    tB = time.perf_counter()
    csep_res = {}
    for u in KEY_UNITS:
        log(f"CSEP {u}")
        csep_res[u] = run_csep(u, etas[u]["params"], etas[u]["beta"], w, args.n_cat, args.max_days)
    write_json("csep.json", csep_res)
    metrics["steps"]["method_csep_seconds"] = time.perf_counter() - tB
    stats_part(args, metrics)
    metrics["steps"]["method_total_seconds"] = time.perf_counter() - t_all
    log(f"method part done in {metrics['steps']['method_total_seconds'] / 60:.1f} min")


def stats_part(args, metrics):
    tC = time.perf_counter()
    stats = {}
    for u in KEY_UNITS:
        comp, e = comparisons(u)
        others = {m: load_scores(u, m) for m in ("Smooth", "Separable", "HawkesGauss", "AutoSTPP", "DeepSTPP")}
        others = {k: v for k, v in others.items() if v is not None}
        base = json.loads((RESULTS / f"baselines_{u}.json").read_text())
        stats[u] = {"comparisons": comp, "breakdowns": breakdowns(u, e, others),
                    "strongest_non_neural": base["strongest_non_neural"]}
    stats["decisions"] = decisions(stats)
    write_json("comparisons.json", stats)
    metrics["steps"]["method_statistics_seconds"] = time.perf_counter() - tC


def decisions(stats):
    from . import bootstrap as bs
    out = {}
    for u in KEY_UNITS:
        comp = stats[u]["comparisons"]
        nn = stats[u]["strongest_non_neural"]
        auto = comp.get("AutoSTPP") or comp.get("AutoSTPP_published")
        fam = [auto["LL"]["block30"], comp[nn]["LL"]["block30"]]
        out[u] = {"C3_family": {"AutoSTPP": fam[0], nn: fam[1]}, "decision": bs.holm(fam),
                  "autostpp_paired": "AutoSTPP" in comp}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["method", "stats", "theory", "stability", "ablations", "all"], default="method",
                    help="stats: C3 to C5 again from the stored scores, after import_npp")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-cat", type=int, default=10_000)
    ap.add_argument("--max-days", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="one start per baseline fit")
    ap.add_argument("--smoke", action="store_true",
                    help="pipeline check: 3 EM iterations, one start, 200 catalogs, 10 days; results are not valid")
    args = ap.parse_args(argv)
    if args.smoke:
        args.quick, args.n_cat, args.max_days = True, 200, 10
    _set_threads(args.workers)
    metrics_file = RESULTS / f"metrics_{args.part}_w{args.workers}{'_smoke' if args.smoke else ''}.json"
    metrics = {"part": args.part, "workers": args.workers, "n_catalogs": args.n_cat, "max_days": args.max_days,
               "quick": args.quick, "cpu": platform.processor(), "cores": os.cpu_count(),
               "python": platform.python_version(), "seed": SEED, "steps": {},
               "versions": {p: version(p) for p in ("etas", "numpy", "pandas", "scipy", "numba")}}
    t0 = time.perf_counter()
    parts = ["method", "theory", "stability", "ablations"] if args.part == "all" else [args.part]
    for part in parts:
        if part == "method":
            method_part(args, metrics)
        elif part == "stats":
            stats_part(args, metrics)
        elif part == "theory":
            from . import theory
            theory.main(args, metrics)
        elif part == "stability":
            from . import stability
            stability.main(args, metrics)
        elif part == "ablations":
            from . import ablate
            ablate.main(args, metrics)
    metrics["wall_seconds"] = time.perf_counter() - t0
    write_json(metrics_file.name, metrics)


if __name__ == "__main__":
    main()
