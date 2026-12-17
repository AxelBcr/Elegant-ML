"""Slow checks: ETAS recovery on a simulated catalog, and the case's simulator against etas.simulation.

    uv run pytest -m slow
"""

import json
import os
import time

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency, ks_2samp
from shapely.geometry import Polygon

from etas_vs_neural_point_processes import clean, csep, simulate
from etas_vs_neural_point_processes.fetch import DATA

from test_estimators import HAVE_DATA, U1_BETA, U1_PARAMS

pytestmark = pytest.mark.slow
N_PKG = int(os.environ.get("N_PKG", 2000))  # package catalogs per day; a smaller N_PKG gives a quick local check
N_60 = int(os.environ.get("N_60", 1000))
DAYS_60 = [6 + 12 * k for k in range(60)]
EPOCH = pd.Timestamp("1970-01-01")

# The source's pair cutoff (100 rupture lengths) with the kernel normalised over the whole plane biases the fit on
# catalogs simulated from known parameters (a +0.24, rho +0.18 over seeds 11 to 13); with every pair kept the shift
# in a drops to +0.07. The parametric bootstrap (C8) shows the same shift at full scale.
CUTOFF_BIAS = pytest.mark.xfail(strict=True, reason="pair cutoff bias of the etas estimator, recorded under Limits")


@pytest.mark.parametrize("multiplier", [pytest.param(100, marks=CUTOFF_BIAS), 100_000])
def test_etas_recovery_on_simulated_catalog(multiplier):
    import logging
    from etas.inversion import ETASParameterCalculation
    from etas.simulation import generate_catalog
    logging.getLogger("etas").setLevel(logging.WARNING)
    np.random.seed(11)
    coords = np.array([[33.25, -116.75], [33.25, -116.25], [33.75, -116.25], [33.75, -116.75]])
    params = {**U1_PARAMS, "log10_iota": None}
    cat = generate_catalog(Polygon(coords), pd.Timestamp("2010-01-01"), pd.Timestamp("2016-01-01"), params, mc=1.0,
                           beta_main=U1_BETA, delta_m=0.1)
    cat = cat.sort_values("time").reset_index(drop=True)
    cat.index.name = "id"
    md = dict(catalog=cat[["time", "latitude", "longitude", "magnitude"]], shape_coords=coords, mc=1.0, delta_m=0.1,
              coppersmith_multiplier=multiplier, auxiliary_start="2010-01-01", timewindow_start="2011-01-01",
              timewindow_end="2016-01-01", theta_0=clean.source_config("SanJac_10")["theta_0"] if HAVE_DATA else None)
    calc = ETASParameterCalculation(md)
    calc.prepare()
    fit = calc.invert()
    fit = fit if isinstance(fit, dict) else dict(zip(["log10_mu", "log10_iota", "log10_k0", "a", "log10_c", "omega",
                                                      "log10_tau", "log10_d", "gamma", "rho"], fit))
    report = {k: (fit[k], params[k]) for k in ("a", "omega", "gamma", "log10_c", "log10_mu", "log10_k0", "log10_tau",
                                               "log10_d", "rho")}
    (DATA / "tmp").mkdir(exist_ok=True)
    (DATA / "tmp" / f"recovery_{multiplier}.json").write_text(json.dumps({"n_events": len(cat),
                                                                          "fit_vs_truth": report}, indent=1))
    for k in ("a", "omega", "gamma"):
        assert abs(fit[k] - params[k]) < 0.15, (k, fit[k], params[k])
    assert abs(fit["log10_c"] - params["log10_c"]) < 0.3


DAYS = ["2010-07-08", "2010-07-09", "2016-02-15", "2016-06-11", "2016-06-12"]


def catalog_permutation_p(days, n_cells, n_perm=1000, seed=0):
    """Chi-square of the pooled cell counts of two simulators, calibrated by permuting whole catalogs between them
    within each day. ``days`` holds (cells, catalog id, n catalogs) for each simulator and day. Events of one catalog
    cluster in space, so a contingency test on pooled events rejects two samples of the same simulator (p 1e-11 for
    the case's simulator against itself); catalogs are the exchangeable units."""
    rng = np.random.default_rng(seed)
    pooled = [(np.concatenate([ca, cb]), np.concatenate([ia, ib + na]), na, nb) for ca, ia, na, cb, ib, nb in days]

    def stat(labels):
        a, b = np.zeros(n_cells), np.zeros(n_cells)
        for (cells, cat, _, _), lab in zip(pooled, labels):
            in_b = lab[cat]
            a += np.bincount(cells[~in_b], minlength=n_cells)
            b += np.bincount(cells[in_b], minlength=n_cells)
        keep = (a + b) >= 10
        return chi2_contingency(np.vstack([a[keep], b[keep]]))[0]

    split = [np.r_[np.zeros(na, bool), np.ones(nb, bool)] for _, _, na, nb in pooled]
    obs = stat(split)
    null = np.array([stat([rng.permutation(s) for s in split]) for _ in range(n_perm)])
    return float((1 + (null >= obs).sum()) / (n_perm + 1))


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/")
def test_simulator_agrees_with_etas_simulation():
    from etas.simulation import simulate_catalog_continuation
    ev = clean.event_set("SanJac_10")
    bounds = clean.region_bounds("SanJac_10")
    area = clean.region_area("SanJac_10")
    poly = Polygon(clean.shape_coords("SanJac_10"))
    sim = simulate.DaySimulator(U1_PARAMS, U1_BETA, 1.0, bounds, area)
    t_all = (ev["time"] - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
    report = {}
    mine_m, pkg_m, cell_days = [], [], []
    grid = csep.Grid(bounds, 0.05, 1.0)
    t0 = time.perf_counter()
    for k, day in enumerate(DAYS):
        start = pd.Timestamp(day)
        hist = ev[ev["time"] < start]
        rng = np.random.default_rng(k)
        tt = t_all.to_numpy()[: len(hist)]
        cid, _, la, lo, m = sim.simulate(rng, 2000, tt, hist["latitude"].to_numpy(), hist["longitude"].to_numpy(),
                                         hist["magnitude"].to_numpy(), (start - pd.Timestamp("1970-01-01")).days,
                                         drop_outside=False)
        n_mine = np.bincount(cid, minlength=2000)
        aux = hist[["time", "latitude", "longitude", "magnitude"]].copy()
        aux["xi_plus_1"] = 1.0
        n_pkg, pkg_cells, pkg_ids = [], [], []
        np.random.seed(100 + k)
        for j in range(N_PKG):
            c = simulate_catalog_continuation(aux, pd.Timestamp("2008-01-01"), start, poly,
                                              start + pd.Timedelta(days=1), {**U1_PARAMS}, mc=0.95, beta_main=U1_BETA,
                                              filter_polygon=True)
            c = c[(c["time"] >= start) & (c["time"] < start + pd.Timedelta(days=1))]
            mm = np.floor(c["magnitude"].to_numpy() / 0.1 + 0.5) * 0.1
            keep = mm >= 1.0 - 1e-9
            n_pkg.append(int(keep.sum()))
            pkg_m += list(mm[keep])
            pkg_cells.append(grid.cells(c["latitude"].to_numpy()[keep], c["longitude"].to_numpy()[keep]))
            pkg_ids.append(np.full(int(keep.sum()), j))
        mine_m += list(m)
        cell_days.append((grid.cells(la, lo), cid, 2000, np.concatenate(pkg_cells), np.concatenate(pkg_ids), N_PKG))
        p = ks_2samp(n_mine, n_pkg).pvalue
        report[day] = {"mean_mine": float(n_mine.mean()), "mean_package": float(np.mean(n_pkg)), "ks_p": float(p)}
        assert p > 0.01, (day, report[day])
    b = lambda mm: float(np.log10(np.e) / (np.mean(mm) - 0.95))  # noqa: E731
    report["b"] = {"mine": b(np.array(mine_m)), "package": b(np.array(pkg_m))}
    report["cells_permutation_p"] = catalog_permutation_p(cell_days, grid.n)
    report["n_package_catalogs_per_day"] = N_PKG
    report["seconds"] = time.perf_counter() - t0
    (DATA / "tmp").mkdir(exist_ok=True)
    (DATA / "tmp" / "simulator_vs_package.json").write_text(json.dumps(report, indent=1))
    assert abs(report["b"]["mine"] - report["b"]["package"]) < 0.05
    assert report["cells_permutation_p"] > 0.01


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/")
def test_csep_pass_rates_agree_with_etas_simulation_over_60_days():
    from etas.simulation import simulate_catalog_continuation
    u = clean.UNITS["SanJac_10"]
    ev = clean.event_set("SanJac_10")
    bounds = clean.region_bounds("SanJac_10")
    grid = csep.Grid(bounds, u.csep_cell, u.mc)
    poly = Polygon(clean.shape_coords("SanJac_10"))
    mref = u.mc - clean.DELTA_M / 2
    sim = simulate.DaySimulator(U1_PARAMS, U1_BETA, u.mc, bounds, clean.region_area("SanJac_10"))
    t = ((ev["time"] - EPOCH) / pd.Timedelta(days=1)).to_numpy()
    lat, lon, mag = (ev[c].to_numpy() for c in ("latitude", "longitude", "magnitude"))
    test = ev[ev["window"] == "test"]
    flags = {"mine": [], "package": []}
    t0 = time.perf_counter()
    for d in DAYS_60:
        start = pd.Timestamp(u.timewindow_end) + pd.Timedelta(days=d)
        end = start + pd.Timedelta(days=1)
        k = int(np.searchsorted(t, (start - EPOCH) / pd.Timedelta(days=1), side="left"))
        g = test[test["day"] == d]
        obs = (g["latitude"].to_numpy(), g["longitude"].to_numpy(), g["magnitude"].to_numpy())
        mine = sim.simulate(np.random.default_rng(d), N_60, t[:k], lat[:k], lon[:k], mag[:k],
                            (start - EPOCH) / pd.Timedelta(days=1), drop_outside=False)
        aux = ev.iloc[:k][["time", "latitude", "longitude", "magnitude"]].copy()
        aux["xi_plus_1"] = 1.0
        np.random.seed(d)
        parts = []
        for j in range(N_60):
            c = simulate_catalog_continuation(aux, pd.Timestamp(u.auxiliary_start), start, poly, end, {**U1_PARAMS},
                                              mc=mref, beta_main=U1_BETA, filter_polygon=True)
            c = c[(c["time"] >= start) & (c["time"] < end)]
            mm = np.floor(c["magnitude"].to_numpy() / clean.DELTA_M + 0.5) * clean.DELTA_M
            keep = mm >= u.mc - 1e-9
            parts.append((np.full(int(keep.sum()), j), c["latitude"].to_numpy()[keep],
                          c["longitude"].to_numpy()[keep], mm[keep]))
        cid, la, lo, mm = (np.concatenate([p[i] for p in parts]) for i in range(4))
        for name, s in (("mine", mine), ("package", (cid, None, la, lo, mm))):
            res, _ = csep.day_tests(grid, N_60, s, *obs, np.random.default_rng(d), n_self=1)
            flags[name].append(csep.passes(res))
    rates = {name: {k: float(np.mean([f[k] for f in fl if f[k] is not None])) for k in csep.TESTS}
             for name, fl in flags.items()}
    report = {"days": DAYS_60, "n_catalogs": N_60, "pass_rates": rates, "seconds": time.perf_counter() - t0}
    (DATA / "tmp").mkdir(exist_ok=True)
    (DATA / "tmp" / "csep_60_days.json").write_text(json.dumps(report, indent=1))
    for k in csep.TESTS:
        assert abs(rates["mine"][k] - rates["package"][k]) <= 0.05 + 1e-12, (k, rates)
