"""Non-neural baselines: Poisson, Smooth (adaptive smoothed seismicity), Separable (tapered temporal ETAS times the
smoothed density) and Hawkes-Gauss (space-time Hawkes process with one Gaussian kernel).

Smooth and Hawkes-Gauss densities are built in a local equirectangular projection centred on the rectangle R, where
R is a rectangle, and divided by the local area factor cos(lat)/cos(lat0), so that every density is per true km².
"""

import math

import numpy as np
from etas.inversion import _source_target_pairs, _time_integral, _time_integral_derivatives, coppersmith
from numba import njit, prange
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import qmc
from scipy.special import ndtr

from . import clean
from .kernels import EARTH_RADIUS, KIND_GAUSS, KIND_SEPARABLE, TimeTable, per_event, score_targets

LN10 = math.log(10)
# (log10 mu_T [events/day], log10 K, alpha_T, log10 c_T [days], p_T, log10 tau_T [days], log10 h [km])
BOUNDS = [(-3.0, 2.0), (-6.0, 1.0), (0.0, 3.0), (-6.0, 0.0), (0.5, 2.0), (0.0, 5.0), (-2.0, 2.0)]
NAMES = ["log10_mu", "log10_K", "alpha", "log10_c", "p", "log10_tau", "log10_h"]
FLOOR_KM = {"SanJac_10": 0.2, "SCEDC_30": 1.0, "WHITE_06": 0.2}
K_GRID = (2, 3, 5, 8, 12)
EPS_GRID = (1e-3, 1e-2, 1e-1)


class Projection:
    def __init__(self, unit):
        self.lat_min, self.lat_max, self.lon_min, self.lon_max = clean.region_bounds(unit)
        self.lat0 = math.radians((self.lat_min + self.lat_max) / 2)
        self.lon0 = math.radians((self.lon_min + self.lon_max) / 2)
        self.x0, self.y0 = self.xy(np.array([self.lat_min]), np.array([self.lon_min]))
        self.x1, self.y1 = self.xy(np.array([self.lat_max]), np.array([self.lon_max]))
        self.x0, self.y0, self.x1, self.y1 = float(self.x0[0]), float(self.y0[0]), float(self.x1[0]), float(self.y1[0])
        self.area = (self.x1 - self.x0) * (self.y1 - self.y0)

    def xy(self, lat, lon):
        lat = np.radians(np.asarray(lat, float))
        lon = np.radians(np.asarray(lon, float))
        return EARTH_RADIUS * (lon - self.lon0) * math.cos(self.lat0), EARTH_RADIUS * (lat - self.lat0)

    def jac(self, lat):
        """Projected area per true area at latitude ``lat`` (degrees)."""
        return math.cos(self.lat0) / np.cos(np.radians(np.asarray(lat, float)))

    def gauss_mass(self, x, y, h):
        """Mass inside R of isotropic Gaussians centred at (x, y) with sd h, and its derivative by h."""
        ax0, ax1 = (self.x0 - x) / h, (self.x1 - x) / h
        ay0, ay1 = (self.y0 - y) / h, (self.y1 - y) / h
        gx = ndtr(ax1) - ndtr(ax0)
        gy = ndtr(ay1) - ndtr(ay0)
        phi = lambda z: np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)  # noqa: E731
        dgx = -(phi(ax1) * ax1 - phi(ax0) * ax0) / h
        dgy = -(phi(ay1) * ay1 - phi(ay0) * ay0) / h
        return gx * gy, dgx * gy + gx * dgy


@njit(parallel=True, cache=True)
def _kde_sum(px, py, sx, sy, h, exclude_self):
    """Sum over sources of normalised Gaussian densities at points (exclude_self: point k is source k)."""
    n = px.shape[0]
    out = np.zeros(n)
    for k in prange(n):
        acc = 0.0
        for j in range(sx.shape[0]):
            if exclude_self and j == k:
                continue
            dx = px[k] - sx[j]
            dy = py[k] - sy[j]
            hj = h[j]
            r2 = dx * dx + dy * dy
            if r2 < 100.0 * hj * hj:
                acc += math.exp(-0.5 * r2 / (hj * hj)) / (2 * math.pi * hj * hj)
        out[k] = acc
    return out


class Smooth:
    """Time-independent smoothed seismicity; ``density`` is per true km² and integrates to 1 over R."""

    def __init__(self, unit, src_lat, src_lon, k, eps):
        self.proj = Projection(unit)
        self.k, self.eps = k, eps
        self.sx, self.sy = self.proj.xy(src_lat, src_lon)
        dist, _ = cKDTree(np.c_[self.sx, self.sy]).query(np.c_[self.sx, self.sy], k=k + 1)
        self.h = np.maximum(dist[:, k], FLOOR_KM[unit])
        self.Z = float(self.proj.gauss_mass(self.sx, self.sy, self.h)[0].sum())

    def density(self, lat, lon, leave_one_out=False):
        px, py = self.proj.xy(lat, lon)
        kde = _kde_sum(px, py, self.sx, self.sy, self.h, leave_one_out)
        return ((1 - self.eps) * kde / self.Z + self.eps / self.proj.area) * self.proj.jac(lat)


def tune_smooth(unit, fit_events, val_events):
    """Grid over k and eps, chosen by the validation log-likelihood of the spatial density."""
    grid = []
    for k in K_GRID:
        sm = Smooth(unit, fit_events["latitude"], fit_events["longitude"], k, 0.0)
        px, py = sm.proj.xy(val_events["latitude"], val_events["longitude"])
        kde = _kde_sum(px, py, sm.sx, sm.sy, sm.h, False) / sm.Z
        jac = sm.proj.jac(val_events["latitude"])
        for eps in EPS_GRID:
            s = ((1 - eps) * kde + eps / sm.proj.area) * jac
            grid.append({"k": k, "eps": eps, "val_mean_log_s": float(np.log(s).mean())})
    best = max(grid, key=lambda g: g["val_mean_log_s"])
    return best, grid


def soe_nodes(c, p, x_max=3e4, tol=1e-9, h=0.4):
    """Exponential sum for (x + c)^-p: (x + c)^-p = sum_q a_q exp(-s_q x) for 0 <= x <= x_max, from the trapezoidal
    rule on (x + c)^-p = int exp(p u - e^u (x + c)) du / Gamma(p); also d a_q / d c and d a_q / d p."""
    u_max = math.log(60.0 / c)
    u_min = -math.log(x_max) + math.log(tol) / p
    u = np.arange(u_min, u_max + h, h)
    s = np.exp(u)
    a = h * np.exp(p * u - s * c - math.lgamma(p))
    return s, a, -s * a, a * (u - _digamma(p))


def _digamma(x):
    from scipy.special import digamma
    return float(digamma(x))


@njit(cache=True)
def _sep_soe(t, m, j0, mc, alpha, tau, s, a):
    """Sums over earlier events of w_i k(t_j - t_i), w_i = exp(alpha (m_i - Mc)), and of the same terms times
    (m_i - Mc) and times (t_j - t_i), per node, by the exponential recursion; returns per-target node sums."""
    n = t.shape[0]
    Q = s.shape[0]
    R = np.zeros(Q)
    Ra = np.zeros(Q)
    Rt = np.zeros(Q)
    out = np.zeros((n - j0, 3, Q))
    w_prev = 0.0
    wa_prev = 0.0
    for j in range(n):
        if j > 0:
            d = t[j] - t[j - 1]
            for q in range(Q):
                e = math.exp(-(s[q] + 1.0 / tau) * d)
                Rt[q] = e * (Rt[q] + d * (R[q] + w_prev))
                R[q] = e * (R[q] + w_prev)
                Ra[q] = e * (Ra[q] + wa_prev)
        if j >= j0:
            for q in range(Q):
                out[j - j0, 0, q] = R[q]
                out[j - j0, 1, q] = Ra[q]
                out[j - j0, 2, q] = Rt[q]
        dm = m[j] - mc
        w_prev = math.exp(alpha * dm)
        wa_prev = w_prev * dm
    return out


def _sep_terms(t, m, j0, mc, mu, K, alpha, c, p, tau):
    """Per target: log lambda_T and the derivatives of log lambda_T by mu, K, alpha, c, p, tau."""
    s, a, da_c, da_p = soe_nodes(c, p)
    R = _sep_soe(t, m, j0, mc, alpha, tau, s, a)
    S = R[:, 0] @ a
    lam = mu + K * S
    out = np.empty((len(lam), 7))
    out[:, 0] = np.log(lam)
    out[:, 1] = 1.0 / lam
    out[:, 2] = S / lam
    out[:, 3] = K * (R[:, 1] @ a) / lam
    out[:, 4] = K * (R[:, 0] @ da_c) / lam
    out[:, 5] = K * (R[:, 0] @ da_p) / lam
    out[:, 6] = K * (R[:, 2] @ a) / (tau * tau) / lam
    return out


def _compensator(t, m, Ts, Te, mc, K, alpha, c, p, tau, mass=None, dmass=None):
    """Expected triggered events in [Ts, Te] and its derivatives (K, alpha, c, p, tau[, h])."""
    a = np.maximum(Ts - t, 0.0)
    b = Te - t
    keep = b > 0
    a, b, mm = a[keep], b[keep], m[keep] - mc
    I, dIc, dIo, dIt = _time_integral_derivatives(c, p - 1, tau, a, b)
    w = np.exp(alpha * mm)
    g = np.ones_like(w) if mass is None else mass[keep]
    S = (w * I * g).sum()
    d = [S, K * (w * mm * I * g).sum(), K * (w * dIc * g).sum(), K * (w * dIo * g).sum(), K * (w * dIt * g).sum()]
    if dmass is not None:
        d.append(K * (w * I * dmass[keep]).sum())
    return K * S, d


def _unpack(x):
    mu, K, alpha, c, p, tau = 10 ** x[0], 10 ** x[1], x[2], 10 ** x[3], x[4], 10 ** x[5]
    return mu, K, alpha, c, p, tau


class Separable:
    def __init__(self, unit, events, Ts, Te, smooth):
        self.unit, self.mc = unit, clean.UNITS[unit].mc
        sel = events["t"].to_numpy() < Te
        self.t = events["t"].to_numpy()[sel]
        self.m = events["magnitude"].to_numpy(float)[sel]
        self.Ts, self.Te = Ts, Te
        self.j0 = int(np.searchsorted(self.t, Ts, side="left"))
        self.smooth = smooth
        self.x = None

    def negll(self, x):
        mu, K, alpha, c, p, tau = _unpack(x)
        terms = _sep_terms(self.t, self.m, self.j0, self.mc, mu, K, alpha, c, p, tau).sum(axis=0)
        comp, dc = _compensator(self.t, self.m, self.Ts, self.Te, self.mc, K, alpha, c, p, tau)
        T = self.Te - self.Ts
        ll = terms[0] - mu * T - comp
        g = np.array([(terms[1] - T) * mu * LN10, (terms[2] - dc[0]) * K * LN10, terms[3] - dc[1],
                      (terms[4] - dc[2]) * c * LN10, terms[5] - dc[3], (terms[6] - dc[4]) * tau * LN10])
        if not np.isfinite(ll):
            return 1e300, np.zeros(6)
        return -ll, -g

    def fit(self, starts):
        best = None
        for x0 in starts:
            r = minimize(self.negll, x0[:6], jac=True, method="L-BFGS-B", bounds=BOUNDS[:6],
                         options={"maxiter": 500})
            if best is None or r.fun < best.fun:
                best = r
        self.x, self.result = best.x, best
        return self

    def score(self, events, targets):
        mu, K, alpha, c, p, tau = _unpack(self.x)
        t = events["t"].to_numpy()
        w = K * np.exp(alpha * (events["magnitude"].to_numpy(float) - self.mc))
        s = self.smooth.density(events["latitude"].to_numpy()[targets], events["longitude"].to_numpy()[targets])
        tab = TimeTable(c, p, tau)
        z = np.zeros(1)
        lam, star, Lam = score_targets(t, z, z, w, w, z, KIND_SEPARABLE, 0.0, 0.0, s, mu * s, mu, targets,
                                       t[targets - 1], c, p, tau, *tab.args(), 0, 0.0)
        return per_event(lam, star, Lam)

    def params(self):
        return dict(zip(NAMES[:6], map(float, self.x)))


@njit(parallel=True, cache=True)
def _hg_terms(offsets, src, dt, r2, m, s_tgt, mc, mu, K, alpha, c, p, tau, h):
    nt = offsets.shape[0] - 1
    out = np.zeros((nt, 8))
    h2 = h * h
    for q in prange(nt):
        s = 0.0
        sa = 0.0
        sc = 0.0
        sp = 0.0
        st = 0.0
        sh = 0.0
        for e in range(offsets[q], offsets[q + 1]):
            x = dt[e] + c
            lx = math.log(x)
            dm = m[src[e]] - mc
            phi = math.exp(-0.5 * r2[e] / h2) / (2 * math.pi * h2)
            k = math.exp(alpha * dm - dt[e] / tau - p * lx) * phi
            s += k
            sa += k * dm
            sc += k / x
            sp += k * lx
            st += k * dt[e]
            sh += k * (r2[e] / (h2 * h) - 2.0 / h)
        lam = mu * s_tgt[q] + K * s
        out[q, 0] = math.log(lam)
        out[q, 1] = s_tgt[q] / lam
        out[q, 2] = s / lam
        out[q, 3] = K * sa / lam
        out[q, 4] = -K * p * sc / lam
        out[q, 5] = -K * sp / lam
        out[q, 6] = K * st / (tau * tau) / lam
        out[q, 7] = K * sh / lam
    return out


def pair_table(lat, lon, mags, times, t, src_mask, tgt_mask):
    """Source-target pairs within 100 subsurface rupture lengths of the source (the ETAS inversion's rule)."""
    import pandas as pd
    df = pd.DataFrame({"time": times, "latitude": lat, "longitude": lon, "magnitude": mags})
    df["mc_current"] = 0.0
    df["distance_range_squared"] = np.square(coppersmith(df["magnitude"], 4)["SSRL"] * 100)
    df["source_to_end_time_distance"] = 0.0
    df["pos_source_to_start_time_distance"] = 0.0
    idx = np.arange(len(df))
    sources = df[src_mask].copy()
    sources.index = idx[src_mask]
    targets = df[tgt_mask].copy()
    targets.index = idx[tgt_mask]
    res = _source_target_pairs(sources, targets, earth_radius=EARTH_RADIUS)
    s = res.index.get_level_values(0).to_numpy()
    tg = res.index.get_level_values(1).to_numpy()
    return s, tg, t[tg] - t[s], res["spatial_distance_squared"].to_numpy()


class HawkesGauss:
    def __init__(self, unit, events, Ts, Te, smooth):
        self.unit, self.mc = unit, clean.UNITS[unit].mc
        self.proj = Projection(unit)
        sel = events["t"].to_numpy() < Te
        ev = events[sel]
        self.t = ev["t"].to_numpy()
        self.m = ev["magnitude"].to_numpy(float)
        self.Ts, self.Te = Ts, Te
        self.sx, self.sy = self.proj.xy(ev["latitude"], ev["longitude"])
        tgt_mask = self.t >= Ts
        src, tgt, dt, r2 = pair_table(ev["latitude"].to_numpy(), ev["longitude"].to_numpy(), self.m,
                                      ev["time"].to_numpy(), self.t, np.ones(len(ev), bool), tgt_mask)
        keep = dt > 0
        src, tgt, dt, r2 = src[keep], tgt[keep], dt[keep], r2[keep]
        order = np.lexsort((src, tgt))
        self.src, self.dt, self.r2 = src[order], dt[order], r2[order]
        tgt = tgt[order]
        targets = np.flatnonzero(tgt_mask)
        pos = np.searchsorted(targets, tgt)
        self.offsets = np.r_[0, np.cumsum(np.bincount(pos, minlength=len(targets)))].astype(np.int64)
        self.s_tgt = smooth.density(ev["latitude"].to_numpy()[targets], ev["longitude"].to_numpy()[targets],
                                    leave_one_out=False) if smooth is not None else None
        self.smooth = smooth
        self.n_pairs = len(self.src)
        self.x = None

    def set_loo_density(self, s_tgt):
        self.s_tgt = s_tgt

    def negll(self, x):
        mu, K, alpha, c, p, tau = _unpack(x)
        h = 10 ** x[6]
        terms = _hg_terms(self.offsets, self.src, self.dt, self.r2, self.m, self.s_tgt, self.mc, mu, K, alpha, c, p,
                          tau, h).sum(axis=0)
        mass, dmass = self.proj.gauss_mass(self.sx, self.sy, h)
        comp, dc = _compensator(self.t, self.m, self.Ts, self.Te, self.mc, K, alpha, c, p, tau, mass, dmass)
        T = self.Te - self.Ts
        ll = terms[0] - mu * T - comp
        g = np.array([(terms[1] - T) * mu * LN10, (terms[2] - dc[0]) * K * LN10, terms[3] - dc[1],
                      (terms[4] - dc[2]) * c * LN10, terms[5] - dc[3], (terms[6] - dc[4]) * tau * LN10,
                      (terms[7] - dc[5]) * h * LN10])
        if not np.isfinite(ll):
            return 1e300, np.zeros(7)
        return -ll, -g

    def fit(self, starts):
        best = None
        for x0 in starts:
            r = minimize(self.negll, x0, jac=True, method="L-BFGS-B", bounds=BOUNDS, options={"maxiter": 500})
            if best is None or r.fun < best.fun:
                best = r
        self.x, self.result = best.x, best
        return self

    def score(self, events, targets):
        mu, K, alpha, c, p, tau = _unpack(self.x)
        h = 10 ** self.x[6]
        t = events["t"].to_numpy()
        x, y = self.proj.xy(events["latitude"], events["longitude"])
        mass = self.proj.gauss_mass(x, y, h)[0]
        w = K * np.exp(alpha * (events["magnitude"].to_numpy(float) - self.mc))
        lat = np.radians(events["latitude"].to_numpy(float))
        lon = np.radians(events["longitude"].to_numpy(float))
        s = self.smooth.density(events["latitude"].to_numpy()[targets], events["longitude"].to_numpy()[targets])
        tab = TimeTable(c, p, tau)
        z = np.zeros(1)
        lam, star, Lam = score_targets(t, lat, lon, w, w * mass, z, KIND_GAUSS, 0.0, h, s, mu * s, mu, targets,
                                       t[targets - 1], c, p, tau, *tab.args(), 0, 0.0)
        return per_event(lam, star, Lam)

    def params(self):
        return dict(zip(NAMES, map(float, self.x)))


def starts(etas_params, area, mc, mref, n_lhs=5, seed=0, dim=7):
    """ETAS's temporal values (background per day, productivity at Mc over the plane, alpha, c, p, tau, sqrt(d) at
    Mc) plus Latin-hypercube points within the bounds."""
    p = etas_params
    k0, d, rho = 10 ** p["log10_k0"], 10 ** p["log10_d"], p["rho"]
    dm = d * math.exp(p["gamma"] * (mc - mref))
    K = k0 * math.exp(p["a"] * (mc - mref)) * math.pi / (rho * dm ** rho)
    x_etas = [p["log10_mu"] + math.log10(area), math.log10(K), p["a"] - rho * p["gamma"], p["log10_c"],
              1 + p["omega"], p["log10_tau"], math.log10(math.sqrt(dm))]
    x_etas = np.clip(x_etas, [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])
    lhs = qmc.LatinHypercube(d=7, seed=seed).random(n_lhs)
    lo, hi = np.array([b[0] for b in BOUNDS]), np.array([b[1] for b in BOUNDS])
    pts = [x_etas] + list(lo + lhs * (hi - lo))
    return [np.asarray(x[:dim], float) for x in pts]
