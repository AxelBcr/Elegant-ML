"""Brown's variance-stabilising transformation (eqs. 2.2 and 2.3) and its exact binomial moments."""

import numpy as np
from scipy import stats


def arcsine(h, n, c: float = 0.25):
    """X = arcsin sqrt((H + c) / (N + 2c)), in radians; Var(X) is close to 1 / (4N)."""
    return np.arcsin(np.sqrt((np.asarray(h) + c) / (np.asarray(n) + 2 * c)))


def moments(n: int, p: float, c: float = 0.25) -> tuple[float, float]:
    """Exact sin^2 E[X] - p and 4N Var(X) for H ~ Bin(N, p)."""
    h = np.arange(n + 1)
    w = stats.binom.pmf(h, n, p)
    x = arcsine(h, n, c)
    m = w @ x
    return float(np.sin(m) ** 2 - p), float(4 * n * (w @ (x - m) ** 2))
