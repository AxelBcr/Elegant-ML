"""Calibration metrics on a test set: ECE-15 (Guo Eq. 3), NLL, error, Brier, MCE, classwise-ECE, equal-mass ECE,
ECE-sweep (Roelofs et al. 2022), debiased l2 error (Kumar et al. 2019) and Kull's arithmetic for C1."""

from __future__ import annotations

import numpy as np

CLIP = 1e-15
METRICS = ["ece", "nll", "err", "brier", "mce", "cw_ece", "ece_em15", "ece_em30", "ece_em100", "ece_sweep", "dl2",
           "gap", "changed"]


def softmax(a: np.ndarray) -> np.ndarray:
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax(a: np.ndarray) -> np.ndarray:
    a = a - a.max(axis=1, keepdims=True)
    return a - np.log(np.exp(a).sum(axis=1, keepdims=True))


def width_bins(x: np.ndarray, n_bins: int = 15) -> np.ndarray:
    """Index of the equal-width bin ((m-1)/n_bins, m/n_bins], the first closed at 0."""
    return np.searchsorted(np.arange(1, n_bins) / n_bins, x, side="left")


def ece(conf, correct, n_bins: int = 15) -> float:
    idx = width_bins(conf, n_bins)
    sc = np.bincount(idx, weights=conf, minlength=n_bins)
    sa = np.bincount(idx, weights=correct, minlength=n_bins)
    return float(np.abs(sa - sc).sum() / len(conf))


def mce(conf, correct, n_bins: int = 15) -> float:
    idx = width_bins(conf, n_bins)
    cnt = np.bincount(idx, minlength=n_bins)
    sc = np.bincount(idx, weights=conf, minlength=n_bins)
    sa = np.bincount(idx, weights=correct, minlength=n_bins)
    nz = cnt > 0
    return float((np.abs(sa[nz] - sc[nz]) / cnt[nz]).max())


def _mass_sums(c_sorted, a_sorted, cs_c, cs_a, b):
    n = len(c_sorted)
    e = (np.arange(b + 1) * n) // b
    return e[1:] - e[:-1], cs_c[e[1:]] - cs_c[e[:-1]], cs_a[e[1:]] - cs_a[e[:-1]]


def _sorted_cums(conf, correct):
    o = np.argsort(conf, kind="stable")
    c, a = conf[o], np.asarray(correct, dtype=np.float64)[o]
    return c, a, np.concatenate([[0.0], np.cumsum(c)]), np.concatenate([[0.0], np.cumsum(a)])


def ece_mass(conf, correct, n_bins: int = 15) -> float:
    """ECE on equal-mass bins (sorted confidences split into n_bins groups of equal count)."""
    c, a, cs_c, cs_a = _sorted_cums(conf, correct)
    _, sc, sa = _mass_sums(c, a, cs_c, cs_a, n_bins)
    return float(np.abs(sa - sc).sum() / len(c))


def ece_sweep(conf, correct) -> float:
    """Equal-mass ECE with the largest bin count whose bin accuracies are non-decreasing (swept upward from 1)."""
    c, a, cs_c, cs_a = _sorted_cums(conf, correct)
    n, best = len(c), None
    for b in range(1, n + 1):
        cnt, sc, sa = _mass_sums(c, a, cs_c, cs_a, b)
        if b > 1 and np.any(np.diff(sa / cnt) < 0):
            break
        best = np.abs(sa - sc).sum() / n
    return float(best)


def debiased_l2_sq(conf, correct, n_bins: int = 15) -> float:
    """Kumar et al. (2019) debiased estimate of the squared l2 calibration error on equal-mass bins (unclipped)."""
    c, a, cs_c, cs_a = _sorted_cums(conf, correct)
    cnt, sc, sa = _mass_sums(c, a, cs_c, cs_a, n_bins)
    cb, yb = sc / cnt, sa / cnt
    return float(np.sum(cnt / len(c) * ((cb - yb) ** 2 - yb * (1 - yb) / (cnt - 1))))


def plugin_l2_sq(conf, correct, n_bins: int = 15) -> float:
    c, a, cs_c, cs_a = _sorted_cums(conf, correct)
    cnt, sc, sa = _mass_sums(c, a, cs_c, cs_a, n_bins)
    return float(np.sum(cnt / len(c) * (sc / cnt - sa / cnt) ** 2))


def debiased_l2(conf, correct, n_bins: int = 15) -> float:
    return float(np.sqrt(max(debiased_l2_sq(conf, correct, n_bins), 0.0)))


def classwise_ece(q, y, n_bins: int = 15) -> float:
    """Kull et al. (2019) Eq. 4: mean over classes of the 15-bin ECE of q_k against 1{y = k}."""
    n, K = q.shape
    idx = (width_bins(q, n_bins) + n_bins * np.arange(K)).ravel()
    sc = np.bincount(idx, weights=q.ravel(), minlength=K * n_bins)
    sa = np.bincount(idx, weights=(y[:, None] == np.arange(K)).ravel().astype(np.float64), minlength=K * n_bins)
    return float(np.abs(sa - sc).sum() / (n * K))


def clip_renorm(q):
    q = np.maximum(q, CLIP)
    return q / q.sum(axis=1, keepdims=True)


def nll(q, y) -> float:
    """Mean negative log-likelihood in nats; probabilities clipped below at 1e-15 and renormalised."""
    qc = clip_renorm(q)
    return float(-np.log(qc[np.arange(len(y)), y]).mean())


def brier(q, y) -> float:
    return float(((q ** 2).sum(axis=1) - 2 * q[np.arange(len(y)), y] + 1).mean())


def all_metrics(q, conf, pred, y, base_pred) -> np.ndarray:
    """The METRICS vector for one method on one test set; ECE-type metrics use (conf, pred)."""
    correct = (pred == y).astype(np.float64)
    return np.array([
        ece(conf, correct), nll(q, y), 1.0 - correct.mean(), brier(q, y), mce(conf, correct),
        classwise_ece(q, y), ece_mass(conf, correct, 15), ece_mass(conf, correct, 30), ece_mass(conf, correct, 100),
        ece_sweep(conf, correct), debiased_l2(conf, correct), conf.mean() - correct.mean(),
        float((pred != base_pred).sum()),
    ])


def kull_uncal(z32: np.ndarray, y: np.ndarray) -> dict:
    """C1 in Kull's arithmetic: float32 logits, softmax after the matrix-wide maximum, row normalisation,
    clipping at 1e-15 (and 1 - 1e-15, as sklearn's log_loss) and renormalisation."""
    z32 = np.asarray(z32, dtype=np.float32)
    e = np.exp(z32 - z32.max())
    p = e / e.sum(axis=1, keepdims=True)
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    pc = np.clip(p, np.float32(CLIP), np.float32(1 - CLIP))
    pc = pc / pc.sum(axis=1, keepdims=True)
    return {
        "ece": ece(conf.astype(np.float64), (pred == y).astype(np.float64)),
        "nll": float(-np.log(pc[np.arange(len(y)), y].astype(np.float64)).mean()),
        "err": float((pred != y).mean()),
    }
