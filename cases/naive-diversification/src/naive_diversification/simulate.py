"""Simulated market model of RFS section 5.1 (Table 6) and its rolling evaluation."""

import numpy as np

from .strategies import weights

T_SIM = 24_000
SEEDS = list(range(20261216, 20261221))
TABLE6_ARMS = ["1/N", "mv", "bs", "min", "mv-c", "bs-c", "min-c", "g-min-c", "mv-min", "ew-min"]


def factor_path(seed: int, T: int = T_SIM) -> np.ndarray:
    """Factor excess return, i.i.d. N(0.08/12, 0.16^2/12); one path per seed, shared by every N."""
    return np.random.default_rng([seed, 0]).normal(0.08 / 12, 0.16 / np.sqrt(12), T)


def market_model(f: np.ndarray, n: int, seed: int, idio: tuple[float, float] | float = (0.10, 0.30)):
    """The factor plus n-1 assets R = beta f + e; beta evenly spaced 0.5..1.5; annual idiosyncratic volatility drawn
    once from U[0.10, 0.30] (or fixed). Returns R (T x n), true mu, true Sigma, betas, monthly idiosyncratic sd."""
    rng = np.random.default_rng([seed, n, int(np.isscalar(idio))])  # fixed volatilities share their shocks
    beta = np.linspace(0.5, 1.5, n - 1)
    if np.isscalar(idio):
        sd = np.full(n - 1, idio / np.sqrt(12))
    else:
        sd = rng.uniform(idio[0], idio[1], n - 1) / np.sqrt(12)
    e = rng.normal(0.0, 1.0, (len(f), n - 1)) * sd
    R = np.column_stack([f, f[:, None] * beta + e])
    b = np.concatenate([[1.0], beta])
    mu = b * 0.08 / 12
    Sigma = 0.16**2 / 12 * np.outer(b, b) + np.diag(np.concatenate([[0.0], sd**2]))
    return R, mu, Sigma, beta, sd


def rolling_returns(R: np.ndarray, m: int, arms: list[str], refresh: int = 1000,
                    convention: str = "A") -> dict[str, np.ndarray]:
    """Out-of-sample returns of each arm for months m..T-1, estimated on the previous m months.

    Running sums give mu and the maximum-likelihood covariance; they are recomputed from scratch every `refresh`
    months so rounding errors cannot accumulate over 24,000 updates.
    """
    T, n = R.shape
    out = {a: np.empty(T - m) for a in arms}
    for s in range(m, T):
        if (s - m) % refresh == 0:
            X = R[s - m: s]
            s1, s2 = X.sum(0), X.T @ X
        else:
            new, old = R[s - 1], R[s - 1 - m]
            s1 += new - old
            s2 += np.outer(new, new) - np.outer(old, old)
        mu = s1 / m
        S = s2 / m - np.outer(mu, mu)
        w = weights(mu, S, m, arms, convention=convention)
        for a in arms:
            out[a][s - m] = w[a] @ R[s]
    return out
