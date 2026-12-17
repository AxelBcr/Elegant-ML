import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import kstest, ncf

from naive_diversification.strategies import log_incomplete_beta, psi2_adjusted
from naive_diversification.theory import STATEMENTS, critical_window, expected_utility_mv

SIGMA5 = 0.05**2 * (0.6 * np.eye(5) + 0.4)  # monthly covariance, correlation 0.4


def mean_vector(sigma: np.ndarray, s_star: float, s_ew: float) -> np.ndarray:
    """mu = a sigma 1 + c sigma d with 1' sigma d = 0, so mu' sigma^-1 mu = s_star^2 and 1/N's Sharpe is s_ew."""
    n = len(sigma)
    one = np.ones(n)
    d = np.eye(n)[0] - np.eye(n)[1]
    d = d - (one @ sigma @ d) / (one @ sigma @ one) * one
    a = s_ew / np.sqrt(one @ sigma @ one)
    c = np.sqrt(s_star**2 - s_ew**2) / np.sqrt(d @ sigma @ d)
    return a * sigma @ one + c * sigma @ d


def windows(mu, sigma, m, reps, rng):
    X = rng.standard_normal((reps, m, len(mu))) @ np.linalg.cholesky(sigma).T + mu
    mh = X.mean(1)
    D = X - mh[:, None, :]
    return mh, np.einsum("rti,rtj->rij", D, D) / m


def utilities(mu, sigma, m, reps, rng, sigma_known=False):
    mh, Sh = windows(mu, sigma, m, reps, rng)
    x = np.linalg.solve(np.broadcast_to(sigma, Sh.shape) if sigma_known else Sh, mh[..., None])[..., 0]
    return x @ mu - 0.5 * np.einsum("ri,ij,rj->r", x, sigma, x)


@pytest.mark.parametrize("m", [60, 120])
def test_kan_zhou_expected_utility(m):
    rng = np.random.default_rng(1)
    mu = mean_vector(SIGMA5, 0.2, 0.1)
    assert np.isclose(mu @ np.linalg.solve(SIGMA5, mu), 0.04)
    u = utilities(mu, SIGMA5, m, 20_000, rng)
    assert abs(u.mean() - expected_utility_mv(0.2, 5, m)) < 3 * u.std(ddof=1) / np.sqrt(len(u))
    u = utilities(mu, SIGMA5, m, 20_000, rng, sigma_known=True)
    assert abs(u.mean() - (0.2**2 / 2 - 5 / (2 * m))) < 3 * u.std(ddof=1) / np.sqrt(len(u))


def test_critical_window_simulated_crossing():
    m_star = critical_window(0.4, 0.2, 5)
    rng = np.random.default_rng(2)
    mu = mean_vector(SIGMA5, 0.4, 0.2)
    u_ew = 0.2**2 / 2  # 1/N at its best scale bears no estimation error
    assert utilities(mu, SIGMA5, m_star - 10, 20_000, rng).mean() < u_ew
    assert utilities(mu, SIGMA5, m_star + 10, 20_000, rng).mean() > u_ew


def test_critical_windows_of_c5():
    got = [critical_window(s, e, n) for _, s, e, n, _, _ in STATEMENTS]
    assert got == [320, 633, 1260, 270, 534, 1061, 947, 1888, 1540, 3239, 6470, 1669, 3331]


def test_kan_zhou_psi2_distribution():
    rng = np.random.default_rng(3)
    n, m = 5, 120
    mu = mean_vector(SIGMA5, 0.2, 0.1)
    one = np.ones(n)
    si1 = np.linalg.solve(SIGMA5, one)
    dev = mu - mu @ si1 / si1.sum()
    psi2 = dev @ np.linalg.solve(SIGMA5, dev)
    mh, Sh = windows(mu, SIGMA5, m, 5000, rng)
    Si1 = np.linalg.solve(Sh, np.broadcast_to(one, mh.shape)[..., None])[..., 0]
    dh = mh - ((mh * Si1).sum(1) / Si1.sum(1))[:, None]
    psi2_hat = (dh * np.linalg.solve(Sh, dh[..., None])[..., 0]).sum(1)
    stat = (m - n + 1) * psi2_hat / (n - 1)
    assert kstest(stat, ncf(n - 1, m - n + 1, m * psi2).cdf).pvalue > 0.01


@pytest.mark.parametrize("x,a,b", [(0.05, 2.0, 58.0), (0.3, 12.0, 54.5), (0.01, 4.5, 3000.0)])
def test_incomplete_beta_matches_quadrature(x, a, b):
    ref = quad(lambda y: y ** (a - 1) * (1 - y) ** (b - 1), 0, x, epsabs=0, epsrel=1e-13, limit=200)[0]
    assert np.isclose(np.exp(log_incomplete_beta(x, a, b)), ref, rtol=1e-10, atol=0)


def test_log_space_term_finite_at_6000():
    # x^a underflows double precision here; the leading term of the series gives the log directly
    x, a, b = 1e-15, 24.5, 2975.5
    lead = a * np.log(x) + b * np.log1p(-x) - np.log(a)
    assert np.isclose(log_incomplete_beta(x, a, b), lead, rtol=1e-9)
    for psi2 in [1e-6, 1e-3, 0.02, 0.5]:
        assert np.isfinite(psi2_adjusted(psi2, 50, 6000))
