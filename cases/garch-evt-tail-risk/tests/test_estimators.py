"""Estimators and test statistics against known truth (simulated data); none of this enters the comparison."""

import numpy as np
import pytest
from arch.univariate import ARX, GARCH, Normal, SkewStudent
from scipy import special, stats

from garch_evt_tail_risk import backtest, evaluate, filters, gbm, run, tails


def band99(p, n):
    h = 2.576 * np.sqrt(p * (1 - p) / n)
    return p - h, p + h


def simulate_ar_garch(n, phi, omega, alpha, beta, nu, rng):
    z = rng.standard_t(nu, size=n + 500) * np.sqrt((nu - 2) / nu)
    x = np.zeros(n + 500)
    s2 = omega / (1 - alpha - beta)
    sig = np.zeros(n + 500)
    eps_prev = 0.0
    for t in range(1, n + 500):
        s2 = omega + alpha * eps_prev**2 + beta * s2
        sig[t] = np.sqrt(s2)
        eps_prev = sig[t] * z[t]
        x[t] = phi * x[t - 1] + eps_prev
    return x[500:], sig[500:], z[500:]


def test_gpd_recovers_parameters():
    rng = np.random.default_rng(1)
    y = stats.genpareto.rvs(0.25, scale=0.6, size=20000, random_state=rng)
    xi, beta, se_xi, _ = tails.gpd_fit(y, se=True)
    se_beta = 0.6 * np.sqrt(2 * (1 + 0.25) / 20000)  # Smith (1987) asymptotics
    assert abs(xi - 0.25) < 3 * se_xi
    assert abs(beta - 0.6) < 3 * se_beta


def test_gpd_beats_empirical_quantile_on_t4():
    """McNeil and Frey, Fig. 5: with k = 100 the GPD estimate of the 0.99 quantile of t(4) beats z_(11) in MSE."""
    rng = np.random.default_rng(2)
    truth = stats.t.ppf(0.99, 4)
    gpd, emp = [], []
    for _ in range(1000):
        z = rng.standard_t(4, size=1000)
        gpd.append(tails.evt_tail(z, np.array([0.99]))[0][0])
        emp.append(np.sort(z)[::-1][10])
    assert np.mean((np.array(gpd) - truth) ** 2) < np.mean((np.array(emp) - truth) ** 2)


def test_table3_ratios():
    u, xi, beta, k, n = 1.215, 0.224, 0.568, 100, 1000
    q = np.array([0.95, 0.99, 0.995, 1 - 1e-15])
    zq, es = tails.gpd_var_es(u, xi, beta, k, n, q)
    assert np.allclose(np.round(es / zq, 2), [1.52, 1.42, 1.39, 1.29])
    zn, esn = tails.normal_tail(q[:3])
    assert np.allclose(np.round(esn / zn, 2), [1.25, 1.15, 1.12])
    z_far = 40.0  # the normal ratio tends to 1: phi(z) / (z (1 - Phi(z)))
    assert round(float(np.exp(stats.norm.logpdf(z_far) - stats.norm.logsf(z_far)) / z_far), 2) == 1.00


def test_garch_pml_recovers_parameters_and_forecast():
    rng = np.random.default_rng(3)
    truth = np.array([0.05, 0.02, 0.08, 0.90])
    x, _, _ = simulate_ar_garch(20001, *truth, nu=5, rng=rng)
    m = ARX(x, lags=1, constant=False)
    m.volatility = GARCH(1, 0, 1)
    m.distribution = Normal()
    res = m.fit(disp="off")
    se = np.asarray(res.std_err)  # robust (sandwich) standard errors
    p, z, sig_next, mu_next, ok = filters.fit(x)
    assert ok
    assert np.all(np.abs(p - truth) < 3 * se)
    by_hand = np.sqrt(p[1] + p[2] * np.asarray(res.resid)[-1] ** 2 + p[3] * np.asarray(res.conditional_volatility)[-1] ** 2)
    assert sig_next == pytest.approx(by_hand, rel=1e-10)
    assert sig_next == pytest.approx(np.sqrt(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]), rel=1e-8)
    assert mu_next == pytest.approx(p[0] * x[-1])
    z2, s2, m2 = filters.filter_fixed(x, p)
    assert s2 == pytest.approx(sig_next, rel=1e-8)  # the backcast washes out over 20,000 days
    assert np.allclose(z2[-1000:], z[-1000:], rtol=1e-8)


def test_parametric_tails_match_monte_carlo():
    rng = np.random.default_rng(4)
    q = np.array([0.99, 0.995])
    nu = 5.0
    zt = rng.standard_t(nu, size=10**7) * np.sqrt((nu - 2) / nu)
    vq, es = tails.std_t_tail(q, nu)
    for j in range(2):
        assert np.mean(zt[zt > vq[j]]) == pytest.approx(es[j], rel=0.005)
    eta, lam = 6.0, 0.2
    zs = tails.skt_rvs(rng, 10**7, eta, lam)
    assert np.mean(zs) == pytest.approx(0.0, abs=2e-3) and np.var(zs) == pytest.approx(1.0, rel=5e-3)
    vq, es = tails.skt_tail(q, eta, lam)
    assert np.allclose(vq, SkewStudent().ppf(q, np.array([eta, lam])), rtol=1e-8)
    for j in range(2):
        assert np.mean(zs[zs > vq[j]]) == pytest.approx(es[j], rel=0.005)


TABLE2 = {  # McNeil and Frey Table 2: test length, then (count, printed p) per method and level
    "S&P": (7414, {0.95: [(366, .81), (384, .49), (404, .08), (402, .10)], 0.99: [(73, .91), (104, 0), (78, .68), (86, .18)],
                   0.995: [(43, .36), (63, 0), (45, .22), (50, .04)]}),
    "DAX": (5146, {0.95: [(258, .97), (238, .22), (253, .80), (266, .59)], 0.99: [(55, .62), (74, 0), (61, .18), (59, .29)],
                   0.995: [(24, .77), (44, 0), (32, .23), (36, .05)]}),
    "BMW": (5146, {0.95: [(261, .82), (210, 0), (245, .44), (251, .70)], 0.99: [(48, .67), (86, 0), (52, .94), (55, .62)],
                   0.995: [(29, .55), (57, 0), (18, .14), (31, .32)]}),
    "GBP": (3274, {0.95: [(151, .32), (169, .69), (186, .08), (156, .55)], 0.99: [(35, .72), (56, 0), (40, .22), (35, .72)],
                   0.995: [(21, .26), (41, 0), (21, .26), (21, .26)]}),
    "Gold": (3413, {0.95: [(155, .22), (122, 0), (168, .84), (131, 0)], 0.99: [(25, .12), (43, .14), (29, .39), (25, .12)],
                    0.995: [(18, .90), (33, 0), (20, .54), (11, .15)]}),
}


def test_binomial_test_reproduces_table2_verdicts():
    agree, mismatches = 0, []
    for series, (n, cells) in TABLE2.items():
        for q, rows in cells.items():
            for method, (v, printed) in enumerate(rows):
                if (evaluate.binom_p(v, n, 1 - q) <= 0.05) == (printed <= 0.05):
                    agree += 1
                else:
                    mismatches.append((series, q, method))
    assert agree == 59 and mismatches == [("DAX", 0.995, 3)]


def test_christoffersen_hand_values_and_size():
    hits = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0], dtype=bool)
    lr_uc, lr_ind, lr_cc = evaluate.christoffersen(hits, 0.1)
    ln = np.log
    assert lr_uc == pytest.approx(-2 * (7 * ln(0.9) + 3 * ln(0.1) - 7 * ln(0.7) - 3 * ln(0.3)))
    assert lr_ind == pytest.approx(-2 * (6 * ln(0.7) + 3 * ln(0.3) - 4 * ln(2 / 3) - 2 * ln(1 / 3) - 2 * ln(2 / 3)
                                         - 1 * ln(1 / 3)))
    assert lr_cc == pytest.approx(lr_uc + lr_ind)
    rng = np.random.default_rng(5)
    T, a = 5000, 0.01
    null_ind, null_cc = evaluate.christoffersen_null(T, a, rng)
    rej = [evaluate.mc_p(evaluate.christoffersen(rng.random(T) < a, a)[2], null_cc) <= 0.05 for _ in range(1000)]
    lo, hi = band99(0.05, 1000)
    assert lo <= np.mean(rej) <= hi


def test_christoffersen_null_matches_direct_simulation():
    rng = np.random.default_rng(6)
    T, a = 300, 0.05
    _, null_cc = evaluate.christoffersen_null(T, a, rng, reps=20000)
    direct = np.array([evaluate.christoffersen(rng.random(T) < a, a)[2] for _ in range(20000)])
    assert stats.ks_2samp(null_cc, direct).pvalue > 0.001


def test_fz0_minimised_at_truth():
    rng = np.random.default_rng(7)
    x = rng.standard_normal(10**6)
    grid_v = np.arange(1.60, 1.70, 0.005)
    grid_e = np.arange(2.00, 2.12, 0.005)
    s = np.array([[np.mean(filters.fz0(x, v, e, 0.05)) for e in grid_e] for v in grid_v])
    i, j = np.unravel_index(np.argmin(s), s.shape)
    assert abs(grid_v[i] - 1.645) <= 0.01 and abs(grid_e[j] - 2.063) <= 0.01
    xt = rng.standard_t(4, size=10**6)
    v, e = stats.t.ppf(0.99, 4), tails.std_t_tail(np.array([0.99]), 4.0)[1][0] / np.sqrt(0.5)
    base = np.mean(filters.fz0(xt, v, e, 0.01))
    for dv, de in [(1.05, 1), (0.95, 1), (1, 1.05), (1, 0.95), (1.05, 1.05), (0.95, 0.95)]:
        assert base < np.mean(filters.fz0(xt, v * dv, e * de, 0.01))


def test_es_bootstrap_size():
    rng = np.random.default_rng(8)
    xi, beta = 0.2, 0.6
    rej = []
    for _ in range(500):
        y = stats.genpareto.rvs(xi, scale=beta, size=74, random_state=rng)
        rej.append(evaluate.es_boot_p(y - beta / (1 - xi), rng) <= 0.05)
    lo, hi = band99(0.05, 500)
    assert lo <= np.mean(rej) <= hi


def test_holm_and_block_bootstrap():
    adj = evaluate.holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])
    rng = np.random.default_rng(9)
    d = rng.standard_normal((2, 3000))
    d[1, ::3] = np.nan
    starts, lens = evaluate.block_starts(3000, 60, 2000, rng)
    stat, draws = evaluate.block_boot(d, starts, lens)
    assert stat == pytest.approx(np.mean([np.nanmean(d[0]), np.nanmean(d[1])]))
    assert np.std(draws) == pytest.approx(np.sqrt((1 / 3000 + 1 / 2000) / 4), rel=0.15)


def test_no_look_ahead():
    rng = np.random.default_rng(10)
    x, _, _ = simulate_ar_garch(1600, 0.05, 0.02, 0.08, 0.9, nu=5, rng=rng)
    t = 1300
    y = x.copy()
    y[t + 1:] = rng.standard_normal(y.size - t - 1) * 10
    a = backtest.rolling_chunk(x, np.array([t]))["fc"]
    b = backtest.rolling_chunk(y, np.array([t]))["fc"]
    assert np.array_equal(a, b, equal_nan=True)
    dates = np.datetime64("1990-01-01") + np.arange(x.size).astype("timedelta64[D]")
    cfg = {"num_leaves": 4, "learning_rate": 0.1, "n_estimators": 50, "min_child_samples": 50, "lambda_l2": 0.0}
    preds = []
    for series in (x, y):
        prob = gbm.Problem(series, dates)
        train = prob.rows()
        train = train[train <= t - 1]
        preds.append(prob.predict_var(train, np.array([t]), cfg, 0.99))
    assert np.array_equal(gbm.features(x)[: t + 1], gbm.features(y)[: t + 1], equal_nan=True)
    assert preds[0] == pytest.approx(preds[1])


def test_forecast_cache_round_trip(tmp_path):
    """Engine output nests dicts two levels deep ({series: {"params": {dist: array}}}); a reload must give it back."""
    out = {"mkt": {"fc": np.arange(6.0).reshape(3, 2), "params": {"N": np.ones((3, 4)), "skt": np.zeros((3, 6))}}}
    run.save_npz(tmp_path / "c.npz", out)
    back = run.load_npz(tmp_path / "c.npz")
    assert back.keys() == out.keys() and back["mkt"]["params"].keys() == out["mkt"]["params"].keys()
    assert np.array_equal(back["mkt"]["fc"], out["mkt"]["fc"])
    assert np.array_equal(back["mkt"]["params"]["skt"], out["mkt"]["params"]["skt"])


def test_backtest_end_to_end():
    rng = np.random.default_rng(11)
    truth = (0.05, 0.02, 0.08, 0.90)
    x, sig, _ = simulate_ar_garch(8000, *truth, nu=4, rng=rng)
    origins = np.arange(1000, x.size - 1)
    zq = tails.std_t_tail(np.array([0.99]), 4.0)[0][0]
    oracle = truth[0] * x[origins] + sig[origins + 1] * zq
    hits = x[origins + 1] > oracle
    assert evaluate.binom_p(hits.sum(), hits.size, 0.01) > 0.05
    out = backtest.rolling_chunk(x, origins, dists=("N",), refit_every=50, extra=False)
    var = out["fc"][:, backtest.ARMS.index("EVT"), 2, 0]
    hits = x[origins + 1] > var
    assert evaluate.binom_p(hits.sum(), hits.size, 0.01) > 0.05
