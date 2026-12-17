"""Paired and cluster bootstrap intervals and a cluster-robust Diebold-Mariano statistic for mean differences."""

import numpy as np
from scipy.stats import norm

SEED = 2017


def paired_bootstrap(d: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), n=int(len(d)))


def cluster_sums(d: np.ndarray, cluster: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, inv = np.unique(cluster, return_inverse=True)
    return np.bincount(inv, weights=d), np.bincount(inv).astype(float)


def cluster_bootstrap(d: np.ndarray, cluster: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> dict:
    """Percentile interval of the match-weighted mean, resampling whole clusters (Davison and Hinkley, 3.8)."""
    s, n = cluster_sums(d, cluster)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    means = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    mean = float(d.mean())
    se = float(np.sqrt(((s - n * mean) ** 2).sum()) / n.sum())
    z = mean / se if se > 0 else 0.0
    return dict(mean=mean, lo=float(lo), hi=float(hi), n=int(len(d)), clusters=int(len(s)),
                dm_z=float(z), dm_p=float(2 * norm.sf(abs(z))))


def read_c3(ci: dict, m: float = 0.0010) -> str:
    """The plan's labels: superior, tie, inconclusive, contradicted."""
    if ci["lo"] > 0:
        return "contradicted"
    if ci["hi"] < 0:
        return "superior"
    return "tie" if ci["hi"] < m else "inconclusive"
