import numpy as np
import pandas as pd
import pytest

from soccer_elo_ordered_logit import bootstrap, data, features, filters, gbt, ordlogit, sim
from soccer_elo_ordered_logit.fetch import DATA
from soccer_elo_ordered_logit.rps import accuracy, rps, rps_definition

ELO_STARTS = [(10, 0.5), (10, 1.5), (20, 0), (20, 1), (40, 0.5), (40, 1.5)]


def test_rps_examples_and_closed_form():
    win = np.array([0, 0, 0])
    p = np.array([[0, 1, 0], [0.75, 0.20, 0.05], [0.10, 0.80, 0.10]])
    np.testing.assert_allclose(rps(p, win), [0.5, 0.0325, 0.41])
    rng = np.random.default_rng(1)
    q = rng.dirichlet([1, 1, 1], 1000)
    y = rng.integers(0, 3, 1000)
    np.testing.assert_allclose(rps(q, y), rps_definition(q, y))


def test_ordered_logit_recovery_rps_and_ml():
    rng = np.random.default_rng(2017)
    beta, th1, th2 = 0.5, -1.0, 0.25
    x = rng.normal(0, 1.5, 50_000)
    p = ordlogit.probs(x, beta, th1, th2)
    y = (rng.random(len(x))[:, None] > p.cumsum(axis=1)).sum(axis=1)
    np.testing.assert_allclose(np.bincount(y) / len(y), [0.445, 0.265, 0.291], atol=0.01)
    for loss in ("rps", "ml"):
        est = ordlogit.fit(lambda f: x, y, np.ones(len(y)), loss=loss)
        boot = []
        for b in range(30):
            w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
            r = ordlogit.fit(lambda f: x, y, w, loss=loss)
            boot.append([r["beta"], r["th1"], r["th2"]])
        se = np.std(boot, axis=0, ddof=1)
        got = np.array([est["beta"], est["th1"], est["th2"]])
        assert np.all(np.abs(got - [beta, th1, th2]) < 3 * se), (loss, got, se)


def test_elo_update_and_conservation():
    block = np.array([0, 1])
    h, a = np.array([0, 0]), np.array([1, 1])
    x, R = filters.elo_pass(block, h, a, np.array([1, 0]), np.array([0, 0]), 2, 20.0, 1.0)
    assert x[0] == 0.0
    assert x[1] == pytest.approx(0.4)
    _, R = filters.elo_pass(block[:1], h[:1], a[:1], np.array([1]), np.array([0]), 2, 20.0, 1.0)
    np.testing.assert_allclose(R, [1520.0, 1480.0])
    rng = np.random.default_rng(3)
    n = 2000
    b = np.sort(rng.integers(0, 300, n))
    hh = rng.integers(0, 30, n)
    aa = (hh + rng.integers(1, 30, n)) % 30
    _, R = filters.elo_pass(b, hh, aa, rng.poisson(1.5, n), rng.poisson(1.1, n), 30, 25.0, 0.8)
    assert R.sum() == pytest.approx(30 * 1500.0)


def test_pi_rating_update_and_conservation():
    out, _, _ = filters.pi_pass(np.array([0, 1]), np.array([0, 0]), np.array([1, 1]), np.array([1, 0]),
                                np.array([0, 0]), 2, 0.06, 0.5, np.ones(2, np.bool_))
    psi = 3 * np.log10(2)
    assert psi == pytest.approx(0.9031, abs=1e-4)
    np.testing.assert_allclose(out[1, :4], [0.06 * psi, 0.03 * psi, -0.03 * psi, -0.06 * psi])
    assert out[1, 0] == pytest.approx(0.0542, abs=1e-4) and out[1, 1] == pytest.approx(0.0271, abs=1e-4)
    assert filters.pi_expected(psi) == pytest.approx(1.0, abs=1e-4)
    rng = np.random.default_rng(4)
    n = 2000
    b = np.sort(rng.integers(0, 300, n))
    hh = rng.integers(0, 30, n)
    aa = (hh + rng.integers(1, 30, n)) % 30
    _, rh, ra = filters.pi_pass(b, hh, aa, rng.poisson(1.5, n), rng.poisson(1.1, n), 30, 0.06, 0.5,
                                np.ones(n, np.bool_))
    assert np.abs(rh).sum() > 0
    assert rh.sum() + ra.sum() == pytest.approx(0.0, abs=1e-9)


def _encoded(d):
    arr, _ = data.encode(d)
    return arr


def _elo_ol(arr, w, starts=ELO_STARTS[3:4]):
    args = (arr["block"], arr["h"], arr["a"], arr["gh"], arr["ga"], arr["n_teams"])
    run = lambda f: filters.elo_pass(*args, f[0], f[1])[0]
    return ordlogit.fit(run, arr["y"], w, f_starts=starts, f_bounds=[(1, 200), (0, 3)], f_scale=[10, 1])


def test_simulated_league_learning_curve_and_k0():
    d = sim.simulate(n_leagues=4, tau=0.0, season_shock=0.0, seed=11)
    arr = _encoded(d)
    r = _elo_ol(arr, np.ones(len(d)))
    p = ordlogit.probs(r["x"], r["beta"], r["th1"], r["th2"])
    gap = rps(p, arr["y"]) - rps(d[["pW", "pD", "pL"]].to_numpy(), arr["y"])
    early, late = gap[d["s"] < 5].mean(), gap[d["s"] >= 5].mean()
    assert late < early
    k0 = []
    for tau in (0.0, 0.01, 0.03):
        dt = sim.simulate(n_leagues=4, tau=tau, season_shock=0.0, seed=12)
        k0.append(_elo_ol(_encoded(dt), np.ones(len(dt)))["f"][0])
    assert k0[0] < k0[1] < k0[2], k0


def test_no_arm_beats_the_oracle():
    d = sim.simulate(n_leagues=4, tau=0.01, season_shock=0.1, seed=13)
    arr = _encoded(d)
    tune = (d["s"] < 6).to_numpy().astype(float)
    test = (d["s"] >= 6).to_numpy()
    y = arr["y"]
    oracle = rps(d[["pW", "pD", "pL"]].to_numpy(), y)
    preds = {}
    r = _elo_ol(arr, tune)
    preds["elo"] = ordlogit.probs(r["x"], r["beta"], r["th1"], r["th2"])
    args = (arr["block"], arr["h"], arr["a"], arr["gh"], arr["ga"], arr["n_teams"])
    run = lambda f: filters.pi_pass(*args, f[0], f[1], np.ones(len(y), np.bool_))[0][:, 4]
    r = ordlogit.fit(run, y, tune, f_starts=[(0.06, 0.5)], f_bounds=[(0.001, 0.5), (0, 1)], f_scale=[0.01, 1],
                     ol_start=(1.0, -1.0, 0.25))
    preds["pi"] = ordlogit.probs(r["x"], r["beta"], r["th1"], r["th2"])
    X = features.pi_features(arr, 0.06, 0.5, "all")
    tr, va = (d["s"] >= 1) & (d["s"] < 5), d["s"] == 5
    preds["gbt_pi"] = np.zeros((len(y), 3))
    preds["gbt_pi"][test], _, _ = gbt.fit_predict("xgb", gbt.HUBACEK, X, y, tr.to_numpy(), va.to_numpy(),
                                                  (tr | va).to_numpy(), test, nthread=2)
    for name, p in preds.items():
        diff = rps(p[test], y[test]) - oracle[test]
        assert diff.mean() > -3 * diff.std(ddof=1) / np.sqrt(test.sum()), name


def test_no_look_ahead():
    d = sim.simulate(n_leagues=2, n_seasons=4, tau=0.01, seed=14)
    arr = _encoded(d)
    t = int(np.unique(arr["block"])[60])
    m = int(np.flatnonzero(arr["block"] == t)[0])
    d2 = d.copy()
    d2.loc[m, "hs"] += 3
    d2["y"] = np.select([d2["hs"] > d2["as_"], d2["hs"] == d2["as_"]], [0, 1], 2)
    arr2 = _encoded(d2)
    upto = arr["block"] <= t
    after = arr["block"] > t
    args = lambda A: (A["block"], A["h"], A["a"], A["gh"], A["ga"], A["n_teams"])
    x1, x2 = filters.elo_pass(*args(arr), 20.0, 1.0)[0], filters.elo_pass(*args(arr2), 20.0, 1.0)[0]
    np.testing.assert_array_equal(x1[upto], x2[upto])
    assert not np.array_equal(x1[after], x2[after])
    for hist in ("all", "3s"):
        p1, p2 = features.pi_features(arr, 0.06, 0.5, hist), features.pi_features(arr2, 0.06, 0.5, hist)
        np.testing.assert_array_equal(p1[upto], p2[upto])
    f1, f2 = features.build_base(d, arr), features.build_base(d2, arr2)
    np.testing.assert_array_equal(f1[upto], f2[upto])
    assert not np.array_equal(f1[after], f2[after], equal_nan=True)


def test_cluster_bootstrap_coverage():
    rng = np.random.default_rng(2017)
    sizes = rng.integers(56, 553, 150)
    cl = np.repeat(np.arange(150), sizes)
    cover = 0
    for _ in range(500):
        d = np.repeat(rng.normal(0, np.sqrt(0.05), 150), sizes) + rng.normal(0, np.sqrt(0.95), len(cl))
        ci = bootstrap.cluster_bootstrap(d, cl, seed=int(rng.integers(1 << 31)))
        cover += ci["lo"] <= 0 <= ci["hi"]
    assert 0.92 <= cover / 500 <= 0.98, cover


def test_rps_objective_gradient_and_hessian():
    rng = np.random.default_rng(5)
    f = rng.normal(0, 1, (200, 3))
    y = rng.integers(0, 3, 200)
    loss = lambda z: rps(gbt.softmax(z), y)
    g, hs = gbt.rps_grad_hess(f, y)
    eps = 1e-5
    for j in range(3):
        e = np.zeros(3)
        e[j] = eps
        np.testing.assert_allclose(g[:, j], (loss(f + e) - loss(f - e)) / (2 * eps), atol=1e-6)
        np.testing.assert_allclose(hs[:, j], (gbt.rps_grad_hess(f + e, y)[0][:, j]
                                              - gbt.rps_grad_hess(f - e, y)[0][:, j]) / (2 * eps), atol=1e-6)


@pytest.mark.skipif(not (DATA / "Prediction_set_real_outcomes.xlsx").exists(), reason="data/ is absent")
def test_rescored_submissions_match_table_8():
    ch = data.load_challenge()
    y = ch["y"].to_numpy()
    assert len(ch) == 206 and np.bincount(y).tolist() == [93, 54, 59]
    for name, (r, acc) in {"hubacek": (0.2063, 0.5243), "constantinou": (0.2083, 0.5146)}.items():
        p = data.load_submission(name, ch)
        assert round(float(rps(p, y).mean()), 4) == r
        assert round(accuracy(p, y), 4) == acc
