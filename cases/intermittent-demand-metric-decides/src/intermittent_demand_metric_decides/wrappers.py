"""From a point forecast to an order-up-to level: the tau-quantile of two-month demand under an assumed distribution."""

import numpy as np
from scipy import stats


def nb_level(mu: np.ndarray, v: np.ndarray, tau: float) -> np.ndarray:
    """W-NB: negative binomial with mean mu and variance v when v > mu, else Poisson(mu); 0 when mu = 0."""
    mu = np.maximum(np.asarray(mu, float), 0.0)
    v = np.asarray(v, float)
    out = np.zeros_like(mu)
    nb = (mu > 0) & (v > mu)
    po = (mu > 0) & ~nb
    if nb.any():
        n = mu[nb] ** 2 / (v[nb] - mu[nb])
        out[nb] = stats.nbinom.ppf(tau, n, mu[nb] / v[nb])
    if po.any():
        out[po] = stats.poisson.ppf(tau, mu[po])
    return out


def poisson_level(mu: np.ndarray, tau: float) -> np.ndarray:
    mu = np.maximum(np.asarray(mu, float), 0.0)
    out = np.zeros_like(mu)
    pos = mu > 0
    out[pos] = stats.poisson.ppf(tau, mu[pos])
    return out


def normal_level(mu: np.ndarray, v: np.ndarray, tau: float) -> np.ndarray:
    """Teunter and Duncan: normal lead-time demand, quantile rounded up, at least 0."""
    return np.maximum(np.ceil(np.maximum(mu, 0) + stats.norm.ppf(tau) * np.sqrt(np.maximum(v, 0))), 0.0)


def empirical_quantile(values: np.ndarray, tau: float, axis: int = -1) -> np.ndarray:
    """Smallest observed value whose empirical CDF is at least tau (NaN entries ignored)."""
    v = np.sort(values, axis=axis)
    k = np.sum(~np.isnan(values), axis=axis)
    idx = np.ceil(tau * k).astype(int) - 1
    idx = np.clip(idx, 0, None)
    return np.take_along_axis(v, np.expand_dims(idx, axis), axis=axis).squeeze(axis)
