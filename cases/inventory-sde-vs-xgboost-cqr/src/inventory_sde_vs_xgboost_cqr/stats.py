"""Paired moving-block bootstrap over SKUs and blocks of trading days, supply seeds pooled."""

import warnings

import numpy as np

BLOCK = 20
N_BOOT = 2000
LEVEL = 0.90


def resample_indices(n_sku: int, n_days: int, n_boot: int = N_BOOT, block: int = BLOCK, seed: int = 0):
    """SKU indices (n_boot, n_sku) with replacement, and day indices (n_boot, n_days) from moving blocks.

    The same draw applies to every supply seed: seeds share the real demand, which is the sampled unit."""
    rng = np.random.default_rng(seed)
    skus = rng.integers(0, n_sku, (n_boot, n_sku))
    n_blocks = -(-n_days // block)
    starts = rng.integers(0, n_days - block + 1, (n_boot, n_blocks))
    days = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n_days]
    return skus, days


def _seed_mean(x):
    """(seeds, T, J) -> (J, T): seeds pooled; days without a value (the last days of PIT) stay NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=0).T


def interval(draws: np.ndarray, level: float = LEVEL) -> list[float]:
    a = (1 - level) / 2
    return [float(np.nanquantile(draws, a)), float(np.nanquantile(draws, 1 - a))]


def cost_difference(cost_x: np.ndarray, cost_y: np.ndarray, idx) -> dict:
    """sum over SKUs of J(x) - J(y), seed-mean, and the geometric-mean ratio J(y) / J(x) over SKUs.
    cost_*: (seeds, T, J) daily costs on the scored days."""
    skus, days = idx
    jx, jy = _seed_mean(cost_x), _seed_mean(cost_y)  # (J, T)
    point = float((jx - jy).sum())
    diff = (jx - jy)[skus[:, :, None], days[:, None, :]].sum(axis=(1, 2))
    tx = jx[skus[:, :, None], days[:, None, :]].sum(2)
    ty = jy[skus[:, :, None], days[:, None, :]].sum(2)
    gm = np.exp(np.log(ty / tx).mean(1))
    return {"diff": point, "diff_ci": interval(diff), "gm_ratio": float(np.exp(np.log(jy.sum(1) / jx.sum(1)).mean())),
            "gm_ratio_ci": interval(gm)}


def mean_difference(x: np.ndarray, y: np.ndarray, idx) -> dict:
    """Mean of y - x over SKUs and days (NaN days skipped), seeds pooled; x, y: (seeds, T, J)."""
    skus, days = idx
    d = _seed_mean(y - x)
    point = float(np.nanmean(d))
    draws = np.nanmean(d[skus[:, :, None], days[:, None, :]], axis=(1, 2))
    return {"diff": point, "diff_ci": interval(draws)}


def total_cost(cost: np.ndarray) -> float:
    """sum over SKUs of J, seed-mean."""
    return float(cost.sum(axis=(1, 2)).mean())


def gm_ratio(cost: np.ndarray, ref: np.ndarray) -> float:
    return float(np.exp(np.log(cost.sum(1).mean(0) / ref.sum(1).mean(0)).mean()))
