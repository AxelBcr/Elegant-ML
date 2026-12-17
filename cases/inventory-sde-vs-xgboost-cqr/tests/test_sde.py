import numpy as np
import pandas as pd
from scipy import linalg

from inventory_sde_vs_xgboost_cqr.sde import (euler_maruyama, fit_ou, fit_var1, ou_to_var, parametric_bootstrap,
                                              seasonal_design, sorted_eigs, var_to_ou)

THETA = np.array([[1.2, 0.3], [-0.2, 0.4]])
SIGMA = np.array([[0.5, 0.0], [0.1, 0.3]])
N_DAYS = 440


def calendar(n):
    days = pd.date_range("2009-12-01", periods=2 * n)
    return days[days.day_of_week != 5][:n]


def simulate_ou(theta, P, coef, design, rng):
    A, Q = ou_to_var(theta, P)
    V = linalg.solve_discrete_lyapunov(A, Q)
    chol = np.linalg.cholesky(Q)
    Y = np.empty((len(design), len(theta)))
    Y[0] = np.linalg.cholesky(V) @ rng.standard_normal(len(theta))
    for t in range(1, len(design)):
        Y[t] = A @ Y[t - 1] + chol @ rng.standard_normal(len(theta))
    return design @ coef + Y


def test_lyapunov_step_returns_the_diffusion():
    P = SIGMA @ SIGMA.T
    theta, P_hat = var_to_ou(*ou_to_var(THETA, P))
    np.testing.assert_allclose(theta, THETA, atol=1e-10)
    np.testing.assert_allclose(P_hat, P, atol=1e-10)


def test_estimator_recovers_parameters_within_bootstrap_intervals():
    """Over 30 simulated histories, the bias-corrected 90 % intervals of Theta, the Fourier and the weekday
    coefficients hold the truth about 90 % of the time (one history alone has correlated misses)."""
    design = seasonal_design(calendar(N_DAYS), 2, True)
    inside = []
    for r in range(30):
        rng = np.random.default_rng(100 + r)
        coef = rng.normal(0, 0.4, (design.shape[1], 2))
        fit = fit_ou(simulate_ou(THETA, SIGMA @ SIGMA.T, coef, design, rng), design, 2, True)
        boot = parametric_bootstrap(fit, design, 150, np.random.default_rng(r))
        est = np.r_[fit.theta.ravel(), fit.coef.ravel()]
        draws = np.column_stack([boot["theta"].reshape(150, -1), boot["coef"].reshape(150, -1)])
        lo, hi = np.nanpercentile(draws, [5, 95], axis=0) - 2 * (np.nanmean(draws, 0) - est)
        truth = np.r_[THETA.ravel(), coef.ravel()]
        inside.append((truth >= lo) & (truth <= hi))
    inside = np.array(inside)
    assert 0.85 <= inside.mean() <= 0.95, inside.mean()
    assert inside[:, :4].mean() >= 0.85, inside[:, :4].mean(0)


def test_mean_reversion_is_biased_fast_in_small_samples():
    rng = np.random.default_rng(5)
    theta = np.array([[0.1, 0.0], [0.0, 1.0]])  # one persistent component (eigenvalue of A 0.905)
    A_true, Q = ou_to_var(theta, np.eye(2))
    chol = np.linalg.cholesky(Q)
    top = []
    for _ in range(400):
        Y = np.zeros((N_DAYS, 2))
        Z = rng.standard_normal((N_DAYS, 2)) @ chol.T
        for t in range(1, N_DAYS):
            Y[t] = A_true @ Y[t - 1] + Z[t]
        top.append(sorted_eigs(fit_var1(Y - Y.mean(0))[0])[0])
    top = np.array(top)
    lam = np.exp(-0.1)
    assert top.mean() < lam - 3 * top.std() / np.sqrt(len(top))  # A biased towards 0, so Theta biased up


def test_euler_maruyama_and_exact_stationary_variance():
    theta, sigma2, h = 0.8, 1.0, 0.5
    A, Q = euler_maruyama(np.array([[theta]]), np.array([[sigma2]]), h)
    assert np.isclose(Q[0, 0] / (1 - A[0, 0] ** 2), sigma2 / (theta * (2 - theta * h)))
    rng = np.random.default_rng(6)
    y, n = np.zeros(20000), 400  # 20000 paths, 400 sub-steps of 0.5 day
    for _ in range(n):
        y = (1 - theta * h) * y + np.sqrt(h * sigma2) * rng.standard_normal(len(y))
    assert abs(y.var() / (sigma2 / (theta * (2 - theta * h))) - 1) < 0.04
    A_ex, Q_ex = ou_to_var(np.array([[theta]]), np.array([[sigma2]]))
    assert np.isclose(Q_ex[0, 0] / (1 - A_ex[0, 0] ** 2), sigma2 / (2 * theta))
