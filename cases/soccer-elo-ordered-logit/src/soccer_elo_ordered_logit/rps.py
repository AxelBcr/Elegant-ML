"""The ranked probability score and the proxy metrics; probabilities are (W, D, L) columns, outcomes 0, 1, 2."""

import numpy as np


def rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-match RPS, closed form for three ordered outcomes (mean of two cumulative Brier scores)."""
    return 0.5 * ((p[:, 0] - (y == 0)) ** 2 + (p[:, 2] - (y == 2)) ** 2)


def rps_definition(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-match RPS from Epstein's definition, for the tests."""
    a = np.eye(p.shape[1])[y]
    c = np.cumsum(p - a, axis=1)[:, :-1]
    return (c ** 2).sum(axis=1) / (p.shape[1] - 1)


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    return float((p.argmax(axis=1) == y).mean())


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p - np.eye(3)[y]) ** 2).sum(axis=1).mean())


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    return dict(n=int(len(y)), rps=float(rps(p, y).mean()), accuracy=accuracy(p, y), logloss=logloss(p, y),
                brier=brier(p, y))
