"""AR(1)-GARCH(1,1) filters (arch), a fixed-parameter filter, and the GARCH-FZ model of Patton, Ziegel and Chen."""

import numpy as np
from arch.univariate import ARX, GARCH, Normal, SkewStudent, StudentsT
from scipy import optimize, special
from scipy.signal import lfilter

DISTS = {"N": Normal, "t": StudentsT, "skt": SkewStudent}
BOUND = 0.999  # persistence at or above this counts as "on the bound" (arch constrains it to <= 1)


def persistence(params, o=0):
    """alpha1 + beta (+ gamma/2 for GJR) from (phi, omega, alpha, [gamma], beta, ...)."""
    return params[2] + (0.5 * params[3] if o else 0.0) + params[3 + o]


def fit(x, dist="N", start=None, o=0):
    """Fit AR(1) without intercept + GARCH(1, o, 1) on the n + 1 losses x (x[0] is only the first AR lag).

    Gaussian likelihood (dist="N") is the pseudo-maximum-likelihood fit of McNeil and Frey. Returns
    (params, z, sigma_next, mu_next, converged) with z the n standardised residuals.
    """
    m = ARX(x, lags=1, constant=False)
    m.volatility = GARCH(1, o, 1)
    m.distribution = DISTS[dist]()
    res = m.fit(disp="off", show_warning=False, starting_values=start)
    p = np.asarray(res.params)
    eps = np.asarray(res.resid)[1:]
    sig = np.asarray(res.conditional_volatility)[1:]
    return p, eps / sig, _sigma_next(p, eps[-1], sig[-1], o), p[0] * x[-1], res.convergence_flag == 0


def _sigma_next(p, eps_last, sig_last, o):
    gamma = p[3] * (eps_last < 0) if o else 0.0
    return float(np.sqrt(p[1] + (p[2] + gamma) * eps_last**2 + p[3 + o] * sig_last**2))


def filter_fixed(x, p, o=0):
    """Residuals and one-step forecasts for fixed parameters, with arch's backcast (exponentially weighted mean of the
    first 75 squared residuals) as the initial variance. Returns (z, sigma_next, mu_next)."""
    phi, omega, alpha = p[0], p[1], p[2]
    gamma, beta = (p[3], p[4]) if o else (0.0, p[3])
    eps = x[1:] - phi * x[:-1]
    w = 0.94 ** np.arange(min(75, eps.size))
    bc = float(np.sum(eps[: w.size] ** 2 * w) / w.sum())
    e2 = eps**2
    drive = np.empty_like(eps)
    drive[0] = omega + (alpha + 0.5 * gamma) * bc
    drive[1:] = omega + alpha * e2[:-1] + gamma * e2[:-1] * (eps[:-1] < 0)
    sig2 = lfilter([1.0], [1.0, -beta], drive, zi=[beta * bc])[0]
    sig = np.sqrt(sig2)
    return eps / sig, _sigma_next(p, eps[-1], sig[-1], o), phi * x[-1]


def fz0(x, v, e, alpha):
    """FZ0 loss of Patton, Ziegel and Chen (eq. 6) written for losses: v = VaR > 0, e = ES >= v."""
    return (x > v) * (x - v) / (alpha * e) + v / e + np.log(e) - 1.0


def _fz_unpack(p):
    b = special.expit(p[0])
    g = np.exp(p[1])
    cv = np.exp(p[2])
    return b, g, cv, cv * (1.0 + np.exp(p[3]))


def fz_kappa(x, b, g):
    """kappa_t^2 = 1 + b kappa_{t-1}^2 + g x_{t-1}^2 for t = 0..len(x) (the last entry forecasts the next day).

    kappa_0^2 is the stationary level implied by the first 250 losses, so no later loss enters any forecast."""
    k0 = (1.0 + g * np.mean(x[:250] ** 2)) / (1.0 - b)
    drive = np.empty(x.size + 1)
    drive[0] = k0
    drive[1:] = 1.0 + g * x**2
    return np.sqrt(lfilter([1.0], [1.0, -b], drive))


def _fz_obj(p, x, alpha):
    b, g, cv, ce = _fz_unpack(p)
    k = fz_kappa(x, b, g)[:-1]
    val = np.mean(fz0(x, cv * k, ce * k, alpha))
    return val if np.isfinite(val) else 1e10


def garch_fz_fit(x, alpha, rng, starts=20):
    """Minimise mean FZ0 over (b, g, cv, ce) with ce > cv > 0 from `starts` random Nelder-Mead starts.

    Starts draw a GARCH-like persistence and ARCH share, then set cv and ce to the empirical quantile and tail mean
    of x / kappa, so every start is a filtered-historical-simulation fit of the same scale.
    """
    var = np.var(x)
    best = None
    for _ in range(starts):
        a1, pers = rng.uniform(0.03, 0.15), rng.uniform(0.90, 0.995)
        b, g = pers - a1, a1 / (var * (1.0 - pers))
        r = x / fz_kappa(x, b, g)[:-1]
        cv = np.quantile(r, 1.0 - alpha)
        ce = max(r[r > cv].mean(), cv * 1.001)
        p0 = np.array([special.logit(b), np.log(g), np.log(cv), np.log(ce / cv - 1.0)])
        res = optimize.minimize(_fz_obj, p0, args=(x, alpha), method="Nelder-Mead",
                                options={"maxiter": 1000, "xatol": 1e-5, "fatol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, best.fun


def garch_fz_forecast(p, x):
    """VaR and ES for the day after the last loss in x (x is all history up to the origin)."""
    b, g, cv, ce = _fz_unpack(p)
    k = fz_kappa(x, b, g)[-1]
    return cv * k, ce * k
