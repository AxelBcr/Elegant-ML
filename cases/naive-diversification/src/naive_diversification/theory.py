"""Proposition 1 of RFS section 4 (Kan and Zhou 2007 eqs. 13-20): expected loss of sample mean-variance and the
critical window M* beyond which it beats 1/N held at its best scale."""

import numpy as np


def k_h(n: int, m: int) -> tuple[float, float]:
    k = m / (m - n - 2) * (2 - m * (m - 2) / ((m - n - 1) * (m - n - 4)))
    h = n * m * (m - 2) / ((m - n - 1) * (m - n - 2) * (m - n - 4))
    return k, h


def expected_utility_mv(s_star: float, n: int, m: int, gamma: float = 1.0) -> float:
    """E[U] of x = S^{-1} mu / gamma with sample mean and maximum-likelihood covariance from m months."""
    k, h = k_h(n, m)
    return (k * s_star**2 - h) / (2 * gamma)


def critical_window(s_star: float, s_ew: float, n: int, m_max: int = 100_000) -> int:
    """Smallest m >= n+5 with k S*^2 - S_ew^2 - h > 0 (RFS eqs. 22, 26)."""
    m = np.arange(n + 5, m_max)
    k, h = k_h(n, m)
    ok = np.nonzero(k * s_star**2 - s_ew**2 - h > 0)[0]
    return int(m[ok[0]]) if len(ok) else -1


def critical_window_mean_only(s_star: float, s_ew: float, n: int) -> float:
    return n / (s_star**2 - s_ew**2)


def critical_window_cov_only(s_star: float, s_ew: float, n: int, m_max: int = 100_000) -> int:
    """Covariance unknown, mean known: smallest m with k S*^2 > S_ew^2."""
    m = np.arange(n + 5, m_max)
    k, _ = k_h(n, m)
    ok = np.nonzero(k * s_star**2 > s_ew**2)[0]
    return int(m[ok[0]]) if len(ok) else -1


# RFS section 4, text on Figure 1: (panel, S*, S_ew, N, statement kind, value)
STATEMENTS = [
    ("A", 0.40, 0.20, 25, "more", 200), ("A", 0.40, 0.20, 50, "about", 600), ("A", 0.40, 0.20, 100, "more", 1200),
    ("B", 0.40, 0.10, 25, "exact", 270), ("B", 0.40, 0.10, 50, "exact", 530), ("B", 0.40, 0.10, 100, "exact", 1060),
    ("C", 0.20, 0.10, 25, "about", 1000), ("C", 0.20, 0.10, 50, "about", 2000),
    ("D", 0.20, 0.05, 50, "more", 1500),
    ("E", 0.15, 0.12, 25, "more", 3000), ("E", 0.15, 0.12, 50, "more", 6000),
    ("F", 0.15, 0.08, 25, "more", 1600), ("F", 0.15, 0.08, 50, "more", 3200),
]


def statement_holds(kind: str, value: float, m_star: int) -> bool:
    if kind == "exact":
        return abs(m_star - value) <= 0.02 * value
    if kind == "about":
        return abs(m_star - value) <= 0.20 * value
    return value <= m_star < 2 * value
