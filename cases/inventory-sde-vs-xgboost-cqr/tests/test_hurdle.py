import numpy as np
import pandas as pd
from scipy import special, stats

from inventory_sde_vs_xgboost_cqr.hurdle import HurdleModel, bvn_cdf, filter_step, fit_hurdle
from inventory_sde_vs_xgboost_cqr.sde import seasonal_design

N_DAYS = 440
G_OCC = np.array([0.3, 0.4, -0.2, 0.2, 0.1, 0.0, -0.1, -0.3])  # P(sale) about 0.6, as in the selected SKUs
G_SIZE = np.array([2.5, 0.3, 0.2, 0.1, -0.1, 0.2, 0.0, -0.2])
PHI_OCC, PHI_SIZE, V_SIZE = 0.6, 0.7, 0.5


def calendar(n):
    days = pd.date_range("2009-12-01", periods=2 * n)
    return days[days.day_of_week != 5][:n]


def simulate(design, rng, g1=G_OCC, phi1=PHI_OCC, g2=G_SIZE, phi2=PHI_SIZE, v2=V_SIZE):
    n = len(design)
    e = rng.standard_normal((n, 2))
    y1, y2 = np.empty(n), np.empty(n)
    y1[0], y2[0] = e[0, 0], np.sqrt(v2) * e[0, 1]
    for t in range(1, n):
        y1[t] = phi1 * y1[t - 1] + np.sqrt(1 - phi1 ** 2) * e[t, 0]
        y2[t] = phi2 * y2[t - 1] + np.sqrt(v2 * (1 - phi2 ** 2)) * e[t, 1]
    return np.where(design @ g1 + y1 > 0, np.exp(design @ g2 + y2), 0.0)


def test_bivariate_normal_cdf_matches_scipy():
    for h, k, r in [(0.0, 0.0, 0.5), (0.3, -1.2, 0.8), (-2.0, 1.5, 0.2), (1.0, 1.0, 0.95), (0.5, 0.2, 0.001)]:
        ref = stats.multivariate_normal(cov=[[1, r], [r, 1]]).cdf([h, k])
        assert abs(bvn_cdf(h, k, r) - ref) < 2e-6, (h, k, r)


def test_hurdle_estimator_recovers_parameters():
    """Over 40 simulated histories of 440 trading days, every estimate's mean lies within 3 Monte Carlo standard
    errors (plus 0.02 of small-sample bias) of the truth."""
    design = seasonal_design(calendar(N_DAYS), 1, True)
    est = []
    for r in range(40):
        f = fit_hurdle(simulate(design, np.random.default_rng(200 + r)), design)
        est.append(np.r_[f.phi_occ, f.phi_size, f.v_size, f.occ, f.size])
    est = np.array(est)
    truth = np.r_[PHI_OCC, PHI_SIZE, V_SIZE, G_OCC, G_SIZE]
    se = est.std(0) / np.sqrt(len(est))
    assert np.all(np.abs(est.mean(0) - truth) <= 3 * se + 0.02), np.c_[truth, est.mean(0), se]
    assert est[:, 0].std() < 0.1 and est[:, 1].std() < 0.1  # informative on 440 days


def test_filter_gives_calibrated_sale_probabilities():
    """One-step predictive P(sale) from the particle filter is calibrated and beats the seasonal probability when
    the latent propensity is persistent."""
    design = seasonal_design(calendar(N_DAYS), 1, True)
    J, phi = 20, 0.8
    d = np.column_stack([simulate(design, np.random.default_rng(300 + j), phi1=phi) for j in range(J)])
    m = np.repeat((design @ G_OCC)[:, None], J, 1)
    sale = d > 0
    rng = np.random.default_rng(0)
    y = rng.standard_normal((J, 500))
    phis = np.full(J, phi)
    p = np.empty((N_DAYS, J))
    for t in range(N_DAYS):
        p[t] = special.ndtr((m[t][:, None] + phi * y) / np.sqrt(1 - phi ** 2)).mean(1)
        y = filter_step(y, d[t], m[t], phis, rng)
    resid = sale - p
    assert abs(resid.mean()) < 3 * np.sqrt((p * (1 - p)).mean() / p.size)
    log_filter = np.where(sale, np.log(p), np.log(1 - p)).mean()
    p0 = special.ndtr(m)
    log_seasonal = np.where(sale, np.log(p0), np.log(1 - p0)).mean()
    assert log_filter > log_seasonal + 0.05


def test_quantiles_match_the_paths():
    """The analytic daily quantiles (point mass at 0, log-normal size) equal the quantiles of the simulated paths."""
    n, J, S, t = 300, 3, 20000, 262
    design = seasonal_design(calendar(n + 20), 1, True)
    d = np.column_stack([simulate(design[:n], np.random.default_rng(400 + j)) for j in range(J)])
    hm = HurdleModel(d, None, design, [250], S, 7)
    hm.update(t)
    k = 5
    D, R = hm.paths(t, np.random.default_rng(1).standard_normal((J, S, k, 3)), k)
    assert R is None
    levels = np.array([0.3, 0.5, 0.7, 0.9, 0.95])
    q = hm.demand_quantiles(t, levels, k)
    emp = np.quantile(D, levels, axis=1).transpose(1, 2, 0)
    np.testing.assert_allclose(emp, q, rtol=0.06, atol=1e-6)
