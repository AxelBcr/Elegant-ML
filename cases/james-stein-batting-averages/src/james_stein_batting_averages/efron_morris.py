"""Efron and Morris (1975), Table 1 (p. 313): 18 batters of 1970 after 45 at-bats (claim C5).

Columns transcribed from the paper: hits in the first 45 at-bats (column 1 times 45), batting average for the
remainder of the season (column 2), at-bats for the remainder (column 3) and the printed X_i (column 4).
"""

import numpy as np

N = 45
TABLE1 = [  # name, hits in 45 at-bats, remainder average, remainder at-bats, printed X (column 4)
    ("Clemente", 18, 0.346, 367, -1.35),
    ("F. Robinson", 17, 0.298, 426, -1.66),
    ("F. Howard", 16, 0.276, 521, -1.97),
    ("Johnstone", 15, 0.222, 275, -2.28),
    ("Berry", 14, 0.273, 418, -2.60),
    ("Spencer", 14, 0.270, 466, -2.60),
    ("Kessinger", 13, 0.263, 586, -2.92),
    ("L. Alvarado", 12, 0.210, 138, -3.26),
    ("Santo", 11, 0.269, 510, -3.60),
    ("Swoboda", 11, 0.230, 200, -3.60),
    ("Unser", 10, 0.264, 277, -3.95),
    ("Williams", 10, 0.256, 270, -3.95),
    ("Scott", 10, 0.303, 435, -3.95),
    ("Petrocelli", 10, 0.264, 538, -3.95),
    ("E. Rodriguez", 10, 0.226, 186, -3.95),
    ("Campaneris", 9, 0.285, 558, -4.32),
    ("Munson", 8, 0.316, 408, -4.70),
    ("Alvis", 7, 0.200, 70, -5.10),
]


def f(y, n=N):
    """Their transformation (eq. 2.1): sqrt(n) arcsin(2y - 1)."""
    return np.sqrt(n) * np.arcsin(2 * np.asarray(y) - 1)


def analyse() -> dict:
    names = [r[0] for r in TABLE1]
    X = f(np.array([r[1] for r in TABLE1]) / N)
    theta = f(np.array([r[2] for r in TABLE1]))
    k = len(X)
    xbar = X.mean()
    shrink = (k - 3) / np.sum((X - xbar) ** 2)
    z = xbar + (1 - shrink) * (X - xbar)  # eq. 2.3
    e_mle, e_js = float(np.sum((X - theta) ** 2)), float(np.sum((z - theta) ** 2))
    worse = [n for n, x, zz, t in zip(names, X, z, theta) if abs(zz - t) > abs(x - t)]
    return {"xbar": float(xbar), "shrinkage_factor": float(shrink), "tse_mle": e_mle, "tse_js": e_js,
            "efficiency": e_mle / e_js, "closer_under_js": k - len(worse), "worse_under_js": worse,
            "x_max_abs_error_vs_column4": float(np.max(np.abs(X - np.array([r[4] for r in TABLE1]))))}
