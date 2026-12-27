"""The solution, then its rivals. Doubt is 1 minus the highest probability; a person costs 1, a wrong label costs c."""

import numpy as np
from sklearn.isotonic import IsotonicRegression


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def doubt(z, T=1.0):
    p = softmax(z / T)
    p[np.arange(len(p)), p.argmax(1)] = 0
    return p.sum(1)  # the sum of the others keeps the digits that 1 - 0.99999999999999999 loses


def fit_temperature(z, y):
    """The most likely T, and its standard error.

    At the best T, the logit of the true class equals, on average, the logit the network expects.
    """
    truth = z[np.arange(len(z)), y]
    low, high = 0.01, 100.0
    for _ in range(60):
        T = np.sqrt(low * high)
        p = softmax(z / T)
        expected = (p * z).sum(1)
        low, high = (T, high) if expected.mean() > truth.mean() else (low, T)
    spread = (p * z**2).sum(1) - expected**2
    # Sandwich formula, exact for large samples even when no T makes the network perfectly calibrated.
    return T, T**2 * np.sqrt(((expected - truth) ** 2).sum()) / spread.sum()


def ask_person(doubt, c):
    """Chow's rule: trusting costs c * doubt on average, a person costs 1."""
    return doubt > 1 / c


def tuned_threshold(doubt, wrong, c):
    """The cheapest threshold on the calibration images: trust the k least doubtful, for the best k."""
    order = np.argsort(doubt)
    d = np.concatenate([[0], doubt[order], [1]])
    trusted = np.arange(len(doubt) + 1)
    k = np.argmin(c * np.concatenate([[0], np.cumsum(wrong[order])]) + len(doubt) - trusted)
    return (d[k] + d[k + 1]) / 2 if k else -1


def staircase(doubt, wrong):
    return IsotonicRegression(out_of_bounds="clip").fit(doubt, wrong).predict
