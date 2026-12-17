"""Catalog-based CSEP tests (number, spatial, pseudo-likelihood, magnitude) of daily ETAS forecasts.

Statistics and quantiles follow pycsep 0.8.2 (``csep.core.catalog_evaluations``, checked in the tests); the rejection
regions are the write-up's: number test passes when delta1 >= 0.025 and delta2 >= 0.025, spatial and
pseudo-likelihood when gamma >= 0.05, magnitude when gamma_m <= 0.95 (gamma = delta2, the share of simulated
statistics at or below the observed one). KS distances use delta2, as pycsep's calibration test.
"""

import math
import time

import numpy as np
from csep.core.regions import magnitude_bins
from scipy.stats import kstest

TESTS = ("number", "spatial", "pseudolikelihood", "magnitude")
N_SELF = 200  # replicates of the self-consistency distribution
N_SELF_M = 1000  # catalogs per day in the self-consistency magnitude test


class Grid:
    def __init__(self, bounds, cell, mc):
        self.lat_min, self.lat_max, self.lon_min, self.lon_max = bounds
        self.cell = cell
        self.nx = int(round((self.lon_max - self.lon_min) / cell))
        self.ny = int(round((self.lat_max - self.lat_min) / cell))
        self.n = self.nx * self.ny
        self.mag_edges = magnitude_bins(mc, 7.65, 0.1)
        self.mc = mc

    def cells(self, lat, lon):
        ix = np.floor((lon - self.lon_min) / self.cell + 1e-9).astype(np.int64)
        iy = np.floor((lat - self.lat_min) / self.cell + 1e-9).astype(np.int64)
        ix = np.clip(ix, 0, self.nx - 1)
        iy = np.clip(iy, 0, self.ny - 1)
        return ix * self.ny + iy

    def mag_bins(self, m):
        k = np.floor((m - self.mag_edges[0]) / 0.1 + 1e-6).astype(np.int64)
        return np.clip(k, 0, len(self.mag_edges) - 1)


def _quantiles(dist, obs):
    dist = dist[np.isfinite(dist)]
    if dist.size == 0 or not np.isfinite(obs):
        return np.nan, np.nan
    return float(np.mean(dist >= obs)), float(np.mean(dist <= obs))


def _mag_D(hist, n, union, n_obs, n_union):
    scaled_union = np.log10(union * (n_obs / n_union) + 1)
    return ((np.log10(hist * (n_obs / n)[:, None] + 1) - scaled_union) ** 2).sum(axis=1)


def day_tests(grid, n_cat, sim, obs_lat, obs_lon, obs_m, rng, n_self=N_SELF):
    """Quantiles of the four tests for one day, and self-consistency quantiles (one simulated catalog in place of
    the observation, ``n_self`` times)."""
    cid, _, lat, lon, m = sim
    n_sim = np.bincount(cid, minlength=n_cat).astype(float)
    n_obs = len(obs_lat)
    res = {"n_obs": n_obs, "n_mean": float(n_sim.mean())}
    res["number"] = _quantiles(n_sim, n_obs)
    pick = rng.integers(0, n_cat, n_self)
    self_q = {"number": np.mean(n_sim[None, :] <= n_sim[pick][:, None], axis=1)}
    total = n_sim.sum()
    if total == 0:
        for k in TESTS[1:]:
            res[k] = (np.nan, np.nan)
            self_q[k] = np.full(n_self, np.nan)
        return res, self_q
    cell = grid.cells(lat, lon)
    rates = np.bincount(cell, minlength=grid.n) / n_cat
    expected = total / n_cat
    log_rate = np.full(grid.n, -np.inf)
    pos = rates > 0
    log_rate[pos] = np.log(rates[pos])
    log_norm = log_rate - math.log(rates.sum())
    pl_sim = np.bincount(cid, weights=log_rate[cell], minlength=n_cat) - expected
    with np.errstate(invalid="ignore", divide="ignore"):
        s_sim = np.bincount(cid, weights=log_norm[cell], minlength=n_cat) / n_sim
    s_sim[n_sim == 0] = np.nan
    mb = grid.mag_bins(m)
    nb = len(grid.mag_edges)
    hist = np.zeros((n_cat, nb))
    np.add.at(hist, (cid, mb), 1.0)
    union = hist.sum(axis=0) / n_cat
    n_union = union.sum()
    has = n_sim > 0
    self_q["spatial"] = np.where(n_sim[pick] > 0, np.mean(s_sim[has][None, :] <= s_sim[pick][:, None], axis=1), np.nan)
    self_q["pseudolikelihood"] = np.where(n_sim[pick] > 0, np.mean(pl_sim[None, :] <= pl_sim[pick][:, None], axis=1),
                                          np.nan)
    qm = np.full(n_self, np.nan)
    sub = rng.choice(np.flatnonzero(has), size=min(N_SELF_M, int(has.sum())), replace=False)
    for r, j in enumerate(pick):
        if n_sim[j] == 0:
            continue
        d_sub = _mag_D(hist[sub], n_sim[sub], union, n_sim[j], n_union)
        d_j = _mag_D(hist[j:j + 1], n_sim[j:j + 1], union, n_sim[j], n_union)[0]
        qm[r] = np.mean(d_sub <= d_j)
    self_q["magnitude"] = qm
    if n_obs == 0:
        for k in TESTS[1:]:
            res[k] = (np.nan, np.nan)
        return res, self_q
    oc = grid.cells(np.asarray(obs_lat), np.asarray(obs_lon))
    good = pos[oc]
    status = "normal" if good.all() else "undersampled"
    if good.any():
        obs_pl = log_rate[oc[good]].sum() - expected
        obs_s = log_norm[oc[good]].sum() / good.sum()
        res["pseudolikelihood"] = _quantiles(pl_sim, obs_pl)
        res["spatial"] = _quantiles(s_sim, obs_s)
    else:
        res["pseudolikelihood"] = res["spatial"] = (np.nan, np.nan)
    res["status"] = status
    oh = np.bincount(grid.mag_bins(np.asarray(obs_m)), minlength=nb).astype(float)
    d_sim = _mag_D(hist[has], n_sim[has], union, n_obs, n_union)
    d_obs = float(((np.log10(oh + 1) - np.log10(union * (n_obs / n_union) + 1)) ** 2).sum())
    res["magnitude"] = _quantiles(d_sim, d_obs)
    return res, self_q


def passes(res):
    """Pass flags of one day (None where the test is undefined)."""
    out = {}
    d1, d2 = res["number"]
    out["number"] = bool(d1 >= 0.025 and d2 >= 0.025)
    for k in ("spatial", "pseudolikelihood"):
        g = res[k][1]
        out[k] = None if not np.isfinite(g) else bool(g >= 0.05)
    g = res["magnitude"][1]
    out["magnitude"] = None if not np.isfinite(g) else bool(g <= 0.95)
    return out


def summarise(days, self_qs):
    """Pass rates, KS distances (delta2 against uniform) and the self-consistency 95th percentile per test."""
    summary = {}
    for k in TESTS:
        flags = [passes(r)[k] for r in days]
        flags = [f for f in flags if f is not None]
        q = np.array([r[k][1] for r in days], float)
        q = q[np.isfinite(q)]
        self_ks = []
        sq = np.array([s[k] for s in self_qs], float)  # days x replicates
        for r in range(sq.shape[1]):
            v = sq[:, r]
            v = v[np.isfinite(v)]
            if v.size:
                self_ks.append(kstest(v, "uniform").statistic)
        p95 = float(np.percentile(self_ks, 95)) if self_ks else np.nan
        ks = float(kstest(q, "uniform").statistic) if q.size else np.nan
        summary[k] = {"days": len(flags), "pass_rate": float(np.mean(flags)) if flags else np.nan, "ks": ks,
                      "ks_self_p95": p95, "ks_below_self_p95": bool(ks < p95) if np.isfinite(ks) else None}
    summary["number_one_sided_0.05"] = float(np.mean([r["number"][0] >= 0.05 and r["number"][1] >= 0.05
                                                      for r in days]))
    return summary


def run_days(sim_factory, grid, events_hist, obs_by_day, day_starts, n_cat, seed, drop_outside=True):
    """Simulate and test the given days. ``events_hist`` = (t, lat, lon, m) of all observed events, time-sorted."""
    sim = sim_factory()
    t, lat, lon, m = events_hist
    days, selfs = [], []
    t_start = time.perf_counter()
    for d, t0 in day_starts:
        rng = np.random.default_rng([seed, d])
        k = np.searchsorted(t, t0, side="left")
        out = sim.simulate(rng, n_cat, t[:k], lat[:k], lon[:k], m[:k], t0, drop_outside=drop_outside)
        ob = obs_by_day.get(d, (np.empty(0), np.empty(0), np.empty(0)))
        res, sq = day_tests(grid, n_cat, out, *ob, rng)
        res["day"] = int(d)
        days.append(res)
        selfs.append(sq)
    return days, selfs, time.perf_counter() - t_start
