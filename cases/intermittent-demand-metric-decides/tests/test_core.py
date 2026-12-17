import numpy as np
import pytest
from scipy import stats

from intermittent_demand_metric_decides import local, pooled, wrappers
from intermittent_demand_metric_decides.inventory import cost, simulate
from intermittent_demand_metric_decides.metrics import pinball, source_mase


def test_functionals_on_zero_inflated_poisson():
    rng = np.random.default_rng(0)
    y = np.where(rng.random(100_000) < 0.7, 0, rng.poisson(2.0, 100_000))
    mae0, mae_mean = np.abs(y).mean(), np.abs(y - 0.6).mean()
    mse0, mse_mean = (y ** 2).mean(), ((y - 0.6) ** 2).mean()
    assert mae0 < mae_mean and abs(mae0 - 0.60) < 0.01 and abs(mae_mean - 0.89) < 0.02
    assert mse0 > mse_mean and abs(mse0 - 1.80) < 0.03 and abs(mse_mean - 1.44) < 0.03
    grid = np.linspace(0, 6, 601)
    for tau in (0.5, 0.8, 0.9, 0.95):
        loss = [pinball(y - g, tau).mean() for g in grid]
        best = grid[int(np.argmin(loss))]
        assert best == pytest.approx(wrappers.empirical_quantile(y.astype(float), tau), abs=1e-9)


def test_decision_identity_and_unit_conservation():
    rng = np.random.default_rng(1)
    y = rng.poisson(1.5, (50, 20)).astype(float)
    S = np.repeat(rng.integers(0, 6, 50)[:, None].astype(float), 20, 1)
    I, over, Q = simulate(S, y, start=1)
    b = 9.0
    C = cost(I, b)
    D = y[:, 1:] + y[:, :-1]  # months m-1 and m, m = 2..20
    rho = (b + 1) * pinball(D - S[:, :19], b / (b + 1))
    np.testing.assert_allclose(C[:, 2:], rho[:, 1:], atol=1e-9)  # months 3..20
    assert not over.any()
    # net inventory + on order = start level + cumulative orders - cumulative demand
    np.testing.assert_allclose(I + Q, S[:, :1] + np.cumsum(Q, 1) - np.cumsum(y, 1), atol=1e-9)


def test_quantile_regression_recovers_conditional_quantile():
    rng = np.random.default_rng(2)
    n = 20_000
    X = np.c_[np.ones(n), rng.uniform(0, 2, n), rng.uniform(0, 2, n)]
    beta, gamma = np.array([1.0, 2.0, -1.0]), np.array([0.5, 0.3, 0.2])
    y = X @ beta + (X @ gamma) * rng.normal(size=n)
    for tau in (0.5, 0.9):
        b, _ = pooled.fit_quantile(X, y, tau)
        boots = []
        for k in range(30):
            idx = rng.integers(0, n, n)
            boots.append(pooled.fit_quantile(X[idx], y[idx], tau)[0])
        se = np.std(boots, axis=0)
        assert np.all(np.abs(b - (beta + gamma * stats.norm.ppf(tau))) < 3 * se)
    b1, _ = pooled.fit_quantile(X, y, 0.9)
    bc, _ = pooled.fit_quantile(3 * X, 3 * y, 0.9)
    np.testing.assert_allclose(bc, b1, atol=1e-6)  # forecasts from 3x scale by 3
    by, _ = pooled.fit_quantile(X, 3 * y, 0.9)
    np.testing.assert_allclose(by, 3 * b1, atol=1e-6)


def test_dual_lp_matches_primal_solvers():
    rng = np.random.default_rng(3)
    X = rng.poisson(0.7, (3000, 5)).astype(float)
    y = rng.poisson(0.3 + X @ [0.3, 0.2, 0.1, 0.05, 0.05]).astype(float)
    for tau in (0.5, 0.9):
        _, f = pooled.fit_quantile(X, y, tau)
        _, fs = pooled.fit_quantile_sklearn(X, y, tau)
        _, fq = pooled.fit_quantile_statsmodels(X, y, tau)
        assert abs(fs - f) / f < 1e-6
        assert (fq - f) / f < 1e-4


def embed_r(series, lag):
    """R's embed(x, lag + 1): row k holds x[k+lag], x[k+lag-1], ..., x[k]."""
    return np.array([series[k:k + lag + 1][::-1] for k in range(len(series) - lag)])


def test_pr_equals_least_squares_on_embedded_matrix():
    rng = np.random.default_rng(4)
    y = rng.poisson(1.0, (30, 39)).astype(float)
    y[0] = 0
    rows = []
    for s in y:
        mean = s.mean() or 1.0
        rows.append(embed_r(s / mean, 15))
    E = np.vstack(rows)
    ref = np.linalg.lstsq(E[:, 1:], E[:, 0], rcond=None)[0]
    X, t, _, _ = pooled.design(y, 39)
    np.testing.assert_allclose(pooled.fit_ols(X, t), ref, atol=1e-12)


def test_recursion_and_rounding():
    y = np.array([[0.0, 4.0, 2.0]])
    f = pooled.forecast_recursive(y, 3, np.array([0.5, 0.25]), 2)
    np.testing.assert_allclose(f, [[2.0, 1.5]])  # 0.5*2 + 0.25*4, then 0.5*2 + 0.25*2
    np.testing.assert_array_equal(np.round([0.5, 1.5, 2.5, -0.5]), [0, 2, 2, -0])


def test_source_mase_rule():
    train = np.zeros((3, 39))
    train[:, ::12] = 1.0  # period 12: lag-12 scale 0, lag-1 scale positive
    test = np.zeros((3, 12))
    fc = np.zeros((3, 12))
    test[1, 0] = 1.0  # positive error with zero seasonal scale: infinite, dropped
    train[2] = 0.0  # all zero and no error: 0/0 twice, dropped
    vals, keep = source_mase(fc, test, train)
    assert keep.tolist() == [True, False, False]
    assert vals.tolist() == [0.0]


def test_intermittent_recursions():
    rng = np.random.default_rng(5)
    y = rng.poisson(0.5, (20, 40)).astype(float)
    tsb = local.tsb_path(y, 1.0, 1.0)
    np.testing.assert_allclose(tsb[:, 13:], y[:, 12:])
    z = np.zeros((1, 300))
    z[0, 2::3] = 6.0
    assert local.croston_path(z, 0.2)[0, -1] == pytest.approx(2.0, abs=1e-6)
    for a in (0.1, 0.3):
        np.testing.assert_allclose(local.croston_path(y, a, sba=True), (1 - a / 2) * local.croston_path(y, a))


def test_nb_wrapper():
    mu, v = np.array([1.5, 2.0, 0.0, 3.0]), np.array([4.0, 1.0, 1.0, 9.0])
    S = wrappers.nb_level(mu, v, 0.9)
    n, p = mu[0] ** 2 / (v[0] - mu[0]), mu[0] / v[0]
    d = stats.nbinom(n, p)
    assert d.mean() == pytest.approx(1.5) and d.var() == pytest.approx(4.0)
    assert S[0] == d.ppf(0.9)
    assert S[1] == stats.poisson.ppf(0.9, 2.0)  # v <= mu: Poisson
    assert S[2] == 0
    assert S[3] == stats.nbinom.ppf(0.9, 9 / 6, 3 / 9)


def test_theta_port_pieces():
    """R's acf definition and decompose's normalised, repeating seasonal figure on a smooth seasonal series."""
    t = np.arange(48)
    x = 100 + t + 20 * np.sin(2 * np.pi * t / 12)
    r = local.acf(x, 12)
    d = x - x.mean()
    assert r[0] == pytest.approx((d[:-1] @ d[1:]) / (d @ d))
    s = local.decompose_multiplicative(x)
    assert s[:12].mean() == pytest.approx(1.0)
    np.testing.assert_allclose(s[12:24], s[:12])
    f, _ = local.theta(x, 3)
    assert np.all(np.isfinite(f))
