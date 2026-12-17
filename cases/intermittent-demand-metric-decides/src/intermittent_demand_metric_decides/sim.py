"""Poisson log-normal parts with known conditional distributions (a family different from every arm)."""

import numpy as np

PHI, SD = 0.6, 0.5
VAR = SD ** 2 / (1 - PHI ** 2)
C = VAR / 2  # 0.25 / (2 (1 - 0.36)): makes the mean rate lambda


def simulate(n=2000, T=51, seed=0):
    """Returns y (n, T), latent eta (n, T), base rates lam (n,)."""
    rng = np.random.default_rng(seed)
    lam = rng.gamma(0.5, 1.0, n)
    eta = np.empty((n, T))
    e = rng.normal(0, np.sqrt(VAR), n)
    for t in range(T):
        e = PHI * e + SD * rng.normal(size=n)
        eta[:, t] = e
    y = rng.poisson(lam[:, None] * np.exp(eta - C)).astype(float)
    return y, eta, lam


def oracle(eta_o, lam, steps=2, draws=10_000, seed=1):
    """Monte Carlo continuations of months o+1..o+steps given eta_o: draws (parts, draws, steps) of demand."""
    rng = np.random.default_rng(seed)
    e = np.repeat(eta_o[:, None], draws, 1)
    out = np.empty((eta_o.size, draws, steps))
    for s in range(steps):
        e = PHI * e + SD * rng.normal(size=e.shape)
        out[..., s] = rng.poisson(lam[:, None] * np.exp(e - C))
    return out
