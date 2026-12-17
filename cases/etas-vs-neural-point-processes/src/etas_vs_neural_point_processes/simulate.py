"""Vectorised one-day ETAS simulator for the CSEP tests: many catalogs at once, generation by generation.

The model is the fitted ETAS at the inversion's reference magnitude mref = Mc - dm/2: sources are the observed events
inside R before the day start, background events are uniform on R (per unit area), magnitudes are drawn from the
fitted beta above mref and rounded half up to 0.1, and the spatial kernel is the power law over the plane. Events
that fall outside R are dropped at once (``drop_outside``), so they neither count nor trigger, as in the fitted
intensity, whose sources are the events inside R; ``drop_outside=False`` keeps them as sources and drops them at the
end, as ``etas.simulation`` does.
"""

import math

import numpy as np

from .kernels import EARTH_RADIUS, TimeTable


class DaySimulator:
    def __init__(self, params, beta, mc, bounds, area, delta_m=0.1, table=None, bg_points=None, bg_scale_deg=0.1):
        """``bg_points`` = (lat, lon, weight) places background events near those points with a Gaussian of
        ``bg_scale_deg`` degrees, as ``etas.simulation.ETASSimulation`` does (used for a sensitivity run)."""
        self.bg_points = bg_points
        self.bg_scale = bg_scale_deg
        self.p = params
        self.beta = beta
        self.mref = mc - delta_m / 2
        self.delta_m = delta_m
        self.lat_min, self.lat_max, self.lon_min, self.lon_max = bounds
        self.k0 = 10 ** params["log10_k0"]
        self.a = params["a"]
        self.d = 10 ** params["log10_d"]
        self.gamma = params["gamma"]
        self.rho = params["rho"]
        self.mu = 10 ** params["log10_mu"]
        c, p, tau = 10 ** params["log10_c"], 1 + params["omega"], 10 ** params["log10_tau"]
        self.table = table or TimeTable(c, p, tau)
        self.area = area

    def _near_points(self, rng, n):
        blat, blon, w = self.bg_points
        cum = np.cumsum(w)
        lat = np.empty(n)
        lon = np.empty(n)
        todo = np.arange(n)
        while todo.size:
            k = np.searchsorted(cum, rng.random(todo.size) * cum[-1], side="right")
            la = blat[k] + rng.normal(0, self.bg_scale, todo.size)
            lo = blon[k] + rng.normal(0, self.bg_scale, todo.size)
            ok = self._inside(la, lo)
            lat[todo[ok]], lon[todo[ok]] = la[ok], lo[ok]
            todo = todo[~ok]
        return lat, lon

    def mass(self, m):
        """Expected number of direct aftershocks over all time and the plane of sources with magnitude m."""
        dm = self.d * np.exp(self.gamma * (m - self.mref))
        return self.k0 * np.exp(self.a * (m - self.mref)) * np.pi / (self.rho * dm ** self.rho)

    def _magnitudes(self, rng, n):
        m = self.mref + rng.exponential(1.0 / self.beta, n)
        return np.floor(m / self.delta_m + 0.5) * self.delta_m

    def _inside(self, lat, lon):
        return (lat >= self.lat_min) & (lat <= self.lat_max) & (lon >= self.lon_min) & (lon <= self.lon_max)

    def _offsets(self, rng, lat, lon, m):
        dm = self.d * np.exp(self.gamma * (m - self.mref))
        u = rng.random(len(m))
        r = np.sqrt(dm * (u ** (-1.0 / self.rho) - 1.0))
        th = rng.random(len(m)) * 2 * np.pi
        dlat = np.degrees(r * np.cos(th) / EARTH_RADIUS)
        dlon = np.degrees(r * np.sin(th) / (EARTH_RADIUS * np.cos(np.radians(lat))))
        return lat + dlat, lon + dlon

    def simulate(self, rng, n_cat, hist_t, hist_lat, hist_lon, hist_m, t0, length=1.0, drop_outside=True,
                 max_generations=10_000):
        """Catalogs of [t0, t0 + length): arrays (catalog_id, time offset in days, lat, lon, magnitude)."""
        tab = self.table
        age = t0 - hist_t
        M = self.mass(hist_m)
        F0 = tab.integral(age)
        F1 = tab.integral(age + length)
        lam = M * np.maximum(F1 - F0, 0.0)
        out = []
        nb = rng.poisson(self.mu * self.area * length, n_cat)
        cid = np.repeat(np.arange(n_cat), nb)
        if self.bg_points is None:
            s0, s1 = math.sin(math.radians(self.lat_min)), math.sin(math.radians(self.lat_max))
            lat = np.degrees(np.arcsin(s0 + rng.random(cid.size) * (s1 - s0)))
            lon = self.lon_min + rng.random(cid.size) * (self.lon_max - self.lon_min)
        else:
            lat, lon = self._near_points(rng, cid.size)
        gen = [(cid, rng.random(cid.size) * length, lat, lon, self._magnitudes(rng, cid.size))]
        L = lam.sum()
        if L > 0:
            nh = rng.poisson(L, n_cat)
            cid = np.repeat(np.arange(n_cat), nh)
            cum = np.cumsum(lam)
            par = np.minimum(np.searchsorted(cum, rng.random(cid.size) * cum[-1], side="right"), len(lam) - 1)
            v = F0[par] + rng.random(cid.size) * (F1[par] - F0[par])
            tt = np.clip(tab.inverse(v) - age[par], 0.0, length * (1 - 1e-12))
            la, lo = self._offsets(rng, hist_lat[par], hist_lon[par], hist_m[par])
            gen.append((cid, tt, la, lo, self._magnitudes(rng, cid.size)))
        parents = []
        for g in gen:
            keep = self._inside(g[2], g[3]) if drop_outside else np.ones(g[0].size, bool)
            g = tuple(a[keep] for a in g)
            out.append(g)
            parents.append(g)
        cur = tuple(np.concatenate([p[k] for p in parents]) for k in range(5))
        for _ in range(max_generations):
            if cur[0].size == 0:
                break
            remaining = length - cur[1]
            expn = self.mass(cur[4]) * tab.integral(remaining)
            n = rng.poisson(expn)
            if n.sum() == 0:
                break
            par = np.repeat(np.arange(cur[0].size), n)
            v = rng.random(par.size) * tab.integral(remaining[par])
            tt = cur[1][par] + tab.inverse(v)
            ok = tt < length
            par, tt = par[ok], tt[ok]
            la, lo = self._offsets(rng, cur[2][par], cur[3][par], cur[4][par])
            child = (cur[0][par], tt, la, lo, self._magnitudes(rng, par.size))
            if drop_outside:
                keep = self._inside(child[2], child[3])
                child = tuple(a[keep] for a in child)
            out.append(child)
            cur = child
        res = tuple(np.concatenate([o[k] for o in out]) for k in range(5))
        if not drop_outside:
            keep = self._inside(res[2], res[3])
            res = tuple(a[keep] for a in res)
        return res
