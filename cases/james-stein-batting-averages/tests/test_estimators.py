import numpy as np
import pytest
from scipy import integrate, stats

from james_stein_batting_averages import arms, estimators as est, metrics
from james_stein_batting_averages.efron_morris import TABLE1, f

from .conftest import simulate


def _within(draws, truth, k=3.0):
    draws = np.asarray(draws)
    se = draws.std(ddof=1) / np.sqrt(len(draws))
    return abs(draws.mean() - truth) <= k * se, draws.mean(), se


@pytest.fixture(scope="module")
def tse_gaps(sp2005):
    rng = np.random.default_rng(1)
    gaps = {"naive": [], "mean": [], "js": []}
    for _ in range(2000):
        s, theta = simulate(sp2005, rng)
        pr, _, _ = arms.predict(s, tuple(gaps))
        for n, d in pr.items():
            gaps[n].append(metrics.tse(s, d, s.V) - np.sum((d[s.V] - theta[s.V]) ** 2))
    return gaps


_BIAS = ("measured: Var(X2) exceeds 1/(4 N2) at low p and small N, so TSE-hat sits about 0.02 to 0.03 above the "
         "squared estimation error (4 to 5 Monte Carlo SE); README > Limits")


@pytest.mark.parametrize("rule", ["naive", pytest.param("mean", marks=pytest.mark.xfail(strict=True, reason=_BIAS)),
                                  pytest.param("js", marks=pytest.mark.xfail(strict=True, reason=_BIAS))])
def test_tse_hat_is_unbiased_for_the_estimation_error(tse_gaps, rule):
    ok, m, se = _within(tse_gaps[rule], 0.0)
    assert ok, f"{rule}: mean gap {m:.4f}, Monte Carlo SE {se:.4f}"


def test_tse_hat_bias_is_small_against_the_errors_it_measures(tse_gaps):
    assert all(abs(np.mean(g)) < 0.05 for g in tse_gaps.values())  # sanity bound, set after the measured gaps


def test_james_stein_risk_with_equal_variances():
    rng = np.random.default_rng(2)
    k, s2 = 18, np.ones(18)
    loss_nt, loss_pp = [], []
    for _ in range(20_000):
        x = 3.0 + rng.standard_normal(k)
        d, mu, B = est.js(x, s2)
        loss_nt.append(np.sum((mu + (1 - B) * (x - mu) - 3.0) ** 2))
        loss_pp.append(np.sum((d - 3.0) ** 2))
    assert abs(np.mean(loss_nt) - 3.0) <= 0.05 * 3.0
    assert np.mean(loss_pp) <= np.mean(loss_nt)
    theta = f([r[2] for r in TABLE1])
    loss = [np.sum((est.js(theta + rng.standard_normal(k), s2)[0] - theta) ** 2) for _ in range(20_000)]
    assert np.mean(loss) < 18 - 3 * np.std(loss, ddof=1) / np.sqrt(len(loss))


_TAU = ("measured: the moment estimate of tau^2 averages 0.001146 against 0.0011 (3.6 Monte Carlo SE), since "
        "Var(X1) exceeds 1/(4 N1) by a few percent; README > Limits")


@pytest.fixture(scope="module")
def eb_fits(sp2005):
    sp = sp2005.take(np.nonzero(~sp2005.pitcher)[0])
    rng = np.random.default_rng(3)
    mm, ml = [], []
    for _ in range(1000):
        s, _ = simulate(sp, rng)
        X, s2, P = s.X1, s.s2, len(s)
        _, mu, t2 = est.eb_mm(X, s2)
        w = 1 / (t2 + s2)
        assert abs(mu - w @ X / w.sum()) < 1e-10
        assert abs(t2 - max(0.0, (np.sum((X - mu) ** 2) - (P - 1) / P * s2.sum()) / (P - 1))) < 1e-10
        mm.append((mu, t2))
        _, mu, t2 = est.eb_ml(X, s2)
        w = 1 / (t2 + s2)
        assert abs(mu - w @ X / w.sum()) < 1e-10
        if t2 > 0:
            assert abs(est.ml_score(X, s2, t2)) < 1e-10 * w.sum()
        ml.append((mu, t2))
    return {"ebmm": np.array(mm), "ebml": np.array(ml)}


@pytest.mark.parametrize("rule,j", [("ebmm", 0), ("ebml", 0),
                                    pytest.param("ebmm", 1, marks=pytest.mark.xfail(strict=True, reason=_TAU)),
                                    ("ebml", 1)])
def test_parametric_eb_recovers_the_prior(eb_fits, rule, j):
    """The equations are checked to 1e-10 inside the fixture; here the mean estimate over 1,000 draws."""
    truth = (0.53, 0.0011)[j]
    ok, m, se = _within(eb_fits[rule][:, j], truth)
    assert ok, f"{rule} parameter {j}: mean {m:.6f}, truth {truth}, Monte Carlo SE {se:.2e}"


def _bayes_risk_two_point(a, b):
    def post_sq_err(x):
        la, lb = stats.norm.pdf(x - a), stats.norm.pdf(x - b)
        m = (a * la + b * lb) / (la + lb)
        return 0.5 * la * (a - m) ** 2 + 0.5 * lb * (b - m) ** 2

    return integrate.quad(post_sq_err, a - 10, b + 10, limit=200)[0]


def test_npeb_approaches_the_oracle_bayes_risk():
    rng = np.random.default_rng(4)
    a, b = 0.0, 3.0
    r = _bayes_risk_two_point(a, b)
    ratio = {}
    for P, draws in ((500, 200), (5000, 20)):
        losses = []
        for _ in range(draws):
            theta = np.where(rng.random(P) < 0.5, a, b)
            x = theta + rng.standard_normal(P)
            losses.append(np.mean((est.npeb(x, np.ones(P), h=1 / np.log(P)) - theta) ** 2))
        ratio[P] = np.mean(losses) / r
    assert ratio[5000] <= 1.10
    assert ratio[5000] < ratio[500]


def test_harmonic_bayes_matches_direct_quadrature():
    rng = np.random.default_rng(5)
    n = rng.integers(11, 300, 25)
    X = rng.normal(0.52, 0.06, 25)
    s2 = 1 / (4 * n)
    d, M = est.hb(X, s2)

    def post(g):  # flat priors on mu and gamma, mu integrated out
        w = 1 / (g + s2)
        mu = w @ X / w.sum()
        return np.exp(0.5 * np.log(w).sum() - 0.5 * np.log(w.sum()) - 0.5 * w @ (X - mu) ** 2), w, mu

    scale = post(0.003)[0]
    z = integrate.quad(lambda g: post(g)[0] / scale, 0, np.inf, limit=500, epsabs=0, epsrel=1e-12)[0]
    ref = np.array([integrate.quad(lambda g: post(g)[0] / scale * (post(g)[2] + g * post(g)[1][i] * (X[i] - post(g)[2])),
                                   0, np.inf, limit=500, epsabs=0, epsrel=1e-12)[0] / z for i in range(25)])
    assert np.max(np.abs(d - ref)) < 1e-6
    d2, _ = est.hb(X, s2, M=4 * M)
    assert np.max(np.abs(d - d2)) < 1e-6


@pytest.mark.parametrize("grouped", [False, True])
def test_sure_is_unbiased_for_the_unweighted_risk(sp2005, grouped):
    rng = np.random.default_rng(6)
    sp = sp2005
    gaps = []
    for _ in range(2000):
        _, theta = simulate(sp, rng)
        x = theta + rng.standard_normal(len(sp)) * np.sqrt(sp.s2)
        if grouped:
            loss = sure = 0.0
            for k in (False, True):
                m = sp.pitcher == k
                loss += np.sum((est.js(x[m], sp.s2[m])[0] - theta[m]) ** 2)
                sure += est.sure_js(x[m], sp.s2[m])
        else:
            loss = np.sum((est.js(x, sp.s2)[0] - theta) ** 2)
            sure = est.sure_js(x, sp.s2)
        gaps.append(sure - loss)
    ok, m, se = _within(gaps, 0.0)
    assert ok, f"mean SURE minus loss {m:.4f}, Monte Carlo SE {se:.4f}"
