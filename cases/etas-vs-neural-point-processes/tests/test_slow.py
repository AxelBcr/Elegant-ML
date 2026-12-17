"""Slow checks: ETAS recovery on a simulated catalog, and the case's simulator against etas.simulation.

    uv run pytest -m slow
"""

import json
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
N_PKG = 300  # package catalogs per day: one simulate_catalog_continuation call each, about 1 s on this machine


def test_etas_recovery_on_simulated_catalog():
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
              coppersmith_multiplier=100, auxiliary_start="2010-01-01", timewindow_start="2011-01-01",
              timewindow_end="2016-01-01", theta_0=clean.source_config("SanJac_10")["theta_0"] if HAVE_DATA else None)
    calc = ETASParameterCalculation(md)
    calc.prepare()
    fit = calc.invert()
    fit = fit if isinstance(fit, dict) else dict(zip(["log10_mu", "log10_iota", "log10_k0", "a", "log10_c", "omega",
                                                      "log10_tau", "log10_d", "gamma", "rho"], fit))
    report = {k: (fit[k], params[k]) for k in ("a", "omega", "gamma", "log10_c", "log10_mu", "log10_k0", "log10_tau",
                                               "log10_d", "rho")}
    (DATA / "tmp").mkdir(exist_ok=True)
    (DATA / "tmp" / "recovery.json").write_text(json.dumps({"n_events": len(cat), "fit_vs_truth": report}, indent=1))
    for k in ("a", "omega", "gamma"):
        assert abs(fit[k] - params[k]) < 0.15, (k, fit[k], params[k])
    assert abs(fit["log10_c"] - params["log10_c"]) < 0.3


DAYS = ["2010-07-08", "2010-07-09", "2016-02-15", "2016-06-11", "2016-06-12"]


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
    mine_m, pkg_m, mine_cells, pkg_cells = [], [], [], []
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
        n_pkg = []
        np.random.seed(100 + k)
        for _ in range(N_PKG):
            c = simulate_catalog_continuation(aux, pd.Timestamp("2008-01-01"), start, poly,
                                              start + pd.Timedelta(days=1), {**U1_PARAMS}, mc=0.95, beta_main=U1_BETA,
                                              filter_polygon=True)
            c = c[(c["time"] >= start) & (c["time"] < start + pd.Timedelta(days=1))]
            mm = np.floor(c["magnitude"].to_numpy() / 0.1 + 0.5) * 0.1
            keep = mm >= 1.0 - 1e-9
            n_pkg.append(int(keep.sum()))
            pkg_m += list(mm[keep])
            pkg_cells += list(grid.cells(c["latitude"].to_numpy()[keep], c["longitude"].to_numpy()[keep]))
        mine_m += list(m)
        mine_cells += list(grid.cells(la, lo))
        p = ks_2samp(n_mine, n_pkg).pvalue
        report[day] = {"mean_mine": float(n_mine.mean()), "mean_package": float(np.mean(n_pkg)), "ks_p": float(p)}
        assert p > 0.01, (day, report[day])
    b = lambda mm: float(np.log10(np.e) / (np.mean(mm) - 0.95))  # noqa: E731
    report["b"] = {"mine": b(np.array(mine_m)), "package": b(np.array(pkg_m))}
    a = np.bincount(mine_cells, minlength=grid.n)
    c = np.bincount(pkg_cells, minlength=grid.n)
    keep = (a + c) >= 10
    report["cells_chi2_p"] = float(chi2_contingency(np.vstack([a[keep], c[keep]]))[1])
    report["seconds"] = time.perf_counter() - t0
    (DATA / "tmp").mkdir(exist_ok=True)
    (DATA / "tmp" / "simulator_vs_package.json").write_text(json.dumps(report, indent=1))
    assert abs(report["b"]["mine"] - report["b"]["package"]) < 0.05
    assert report["cells_chi2_p"] > 0.01
