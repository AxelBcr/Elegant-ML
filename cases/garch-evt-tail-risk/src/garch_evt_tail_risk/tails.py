"""Tail estimators for the upper (loss) tail: GPD by maximum likelihood, empirical, normal, Student t, Hansen skewed t.

Every function returns the q-quantile and the expected shortfall E[Z | Z > z_q] for an array of levels q.
"""

import numpy as np
from scipy import optimize, special, stats

XI_LO, XI_HI = -0.5, 0.95
_S_GRID = np.linspace(-10.0, 10.0, 81) + 1e-7  # theta*y_max = exp(s) - 1; offset keeps theta away from 0


def _profile(theta, y):
    """GPD log-likelihood profiled over xi for each theta = xi/beta (Grimshaw 1993), xi clipped to its bounds."""
    k = y.size
    theta = np.atleast_1d(theta)
    xi_hat = np.log1p(np.outer(theta, y)).mean(axis=1)  # unconstrained MLE of xi given theta
    xi = np.clip(xi_hat, XI_LO, XI_HI)  # same sign as theta, and the profile is unimodal in xi
    ll = -k * np.log(xi / theta) - (1.0 + 1.0 / xi) * k * xi_hat
    return ll, xi, xi / theta


def gpd_loglik(xi, beta, y):
    if beta <= 0:
        return -np.inf
    w = 1.0 + xi * y / beta
    if np.any(w <= 0):
        return -np.inf
    if abs(xi) < 1e-12:
        return -y.size * np.log(beta) - y.sum() / beta
    return -y.size * np.log(beta) - (1.0 + 1.0 / xi) * np.log(w).sum()


def gpd_fit(y, se=False):
    """ML fit of the GPD to excesses y >= 0 with xi in [-0.5, 0.95] and beta > 0.

    A grid over the profile likelihood plus the probability-weighted-moment point (Hosking and Wallis 1987), then
    Brent refinement around the best candidate, so a local maximum cannot trap the fit. Returns
    (xi, beta, se_xi, on_bound).
    """
    y = np.asarray(y, dtype=float)
    ymax = y.max()
    grid = _S_GRID
    xi0, beta0 = gpd_pwm(y)
    if beta0 > 0 and xi0 / beta0 * ymax > -1 and abs(xi0) > 1e-6:
        grid = np.sort(np.append(grid, np.log1p(xi0 / beta0 * ymax)))
    ll, xi, beta = _profile((np.exp(grid) - 1.0) / ymax, y)
    i = int(np.nanargmax(ll))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
    res = optimize.minimize_scalar(
        lambda s: -_profile((np.exp(s) - 1.0) / ymax, y)[0][0], bounds=(lo, hi), method="bounded",
        options={"xatol": 1e-7},
    )
    s_best = res.x if -res.fun >= ll[i] else grid[i]
    _, xi_b, beta_b = _profile((np.exp(s_best) - 1.0) / ymax, y)
    xi_b, beta_b = float(xi_b[0]), float(beta_b[0])
    on_bound = xi_b <= XI_LO + 1e-9 or xi_b >= XI_HI - 1e-9
    se_xi = gpd_se_xi(xi_b, beta_b, y) if se else np.nan
    return xi_b, beta_b, se_xi, on_bound


def gpd_se_xi(xi, beta, y):
    """Standard error of xi from the observed information (central-difference Hessian of the log-likelihood)."""
    p = np.array([xi, beta])
    h = np.array([1e-4, 1e-4 * beta])
    f = lambda v: gpd_loglik(v[0], v[1], y)
    hess = np.empty((2, 2))
    for a in range(2):
        for b in range(2):
            ea, eb = np.eye(2)[a] * h[a], np.eye(2)[b] * h[b]
            hess[a, b] = (f(p + ea + eb) - f(p + ea - eb) - f(p - ea + eb) + f(p - ea - eb)) / (4 * h[a] * h[b])
    if not np.all(np.isfinite(hess)):
        return np.nan
    cov = np.linalg.inv(-hess)
    return float(np.sqrt(cov[0, 0])) if cov[0, 0] > 0 else np.nan


def gpd_pwm(y):
    """Probability-weighted-moment estimates (Hosking and Wallis 1987), a candidate start of the ML fit."""
    y = np.sort(np.asarray(y, dtype=float))
    n = y.size
    a0 = y.mean()
    a1 = np.sum((n - np.arange(1, n + 1)) / (n - 1) * y) / n
    xi = 2.0 - a0 / (a0 - 2 * a1)  # Hosking and Wallis write k = -xi
    beta = 2 * a0 * a1 / (a0 - 2 * a1)
    return xi, beta


def gpd_var_es(u, xi, beta, k, n, q):
    """Eqs. 10 and 16 of McNeil and Frey (2000): tail quantile and expected shortfall above threshold u."""
    q = np.asarray(q, dtype=float)
    a = (1.0 - q) / (k / n)
    z = u - beta * np.log(a) if abs(xi) < 1e-9 else u + beta / xi * (a ** (-xi) - 1.0)
    es = z / (1.0 - xi) + (beta - xi * u) / (1.0 - xi)
    return z, es


def evt_tail(z, q, k=100):
    """GPD on the k largest of the sample z; returns (VaR_q, ES_q, xi, beta, u, se_xi, on_bound)."""
    s = np.sort(z)[::-1]
    u = s[k]
    xi, beta, se, bound = gpd_fit(s[:k] - u, se=True)
    var, es = gpd_var_es(u, xi, beta, k, z.size, q)
    return var, es, xi, beta, u, se, bound


def empirical_tail(z, q):
    """Historical-simulation tail: VaR = z_(m+1), ES = mean of z_(1..m), m = floor(n(1-q))."""
    s = np.sort(z)[::-1]
    var, es = [], []
    for qq in np.atleast_1d(q):
        m = int(np.floor(z.size * (1.0 - qq) + 1e-9))
        var.append(s[m])
        es.append(s[:m].mean() if m > 0 else s[0])
    return np.array(var), np.array(es)


def normal_tail(q):
    zq = stats.norm.ppf(q)
    return zq, stats.norm.pdf(zq) / (1.0 - np.asarray(q))


def std_t_tail(q, nu):
    """Student t scaled to unit variance."""
    c = np.sqrt((nu - 2.0) / nu)
    tq = stats.t.ppf(q, nu)
    es = c * (nu + tq**2) / (nu - 1.0) * stats.t.pdf(tq, nu) / (1.0 - np.asarray(q))
    return c * tq, es


def _skt_consts(eta, lam):
    c = np.exp(special.gammaln((eta + 1) / 2) - special.gammaln(eta / 2)) / np.sqrt(np.pi * (eta - 2))
    a = 4 * lam * c * (eta - 2) / (eta - 1)
    b = np.sqrt(1 + 3 * lam**2 - a**2)
    return c, a, b


def skt_tail(q, eta, lam):
    """Hansen (1994) skewed t, upper tail in closed form (valid for q >= (1 - lam)/2, always true here).

    Above -a/b the density is (1 + lam) times a rescaled Student t, so P(Z > z) = (1 + lam) S_eta(u) with
    u = (b z + a) / (1 + lam) * sqrt(eta / (eta - 2)).
    """
    q = np.asarray(q, dtype=float)
    _, a, b = _skt_consts(eta, lam)
    r = np.sqrt((eta - 2.0) / eta)
    uq = stats.t.isf((1.0 - q) / (1.0 + lam), eta)
    zq = ((1.0 + lam) * r * uq - a) / b
    tail_mean_u = stats.t.pdf(uq, eta) * (eta + uq**2) / (eta - 1.0)  # int_{uq}^inf u f(u) du
    es = ((1.0 + lam) ** 2 * r * tail_mean_u / (1.0 - q) - a) / b
    return zq, es


def skt_rvs(rng, size, eta, lam):
    """Draws from Hansen's skewed t by inversion of its two branches."""
    _, a, b = _skt_consts(eta, lam)
    r = np.sqrt((eta - 2.0) / eta)
    p = rng.random(size)
    low = p < (1 - lam) / 2
    u = np.where(low, stats.t.ppf(p / (1 - lam), eta), stats.t.isf((1 - p) / (1 + lam), eta))
    scale = np.where(low, 1 - lam, 1 + lam)
    return (scale * r * u - a) / b
