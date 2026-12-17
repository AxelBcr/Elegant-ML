"""Shared numerics: the tapered Omori time kernel and its integral table, distances, and an exact per-event scorer
for Hawkes models of the ETAS family (power-law, Gaussian or separable spatial part).

Units: time in days, distances in km, rates per km² and day.
"""

import math

import numpy as np
from etas.inversion import _time_integral
from numba import njit, prange

EARTH_RADIUS = 6378.1  # km, as etas


class TimeTable:
    """F(x) = int_0^x exp(-t/tau) (t + c)^-p dt on a log grid, for interpolation and inversion in numba code."""

    def __init__(self, c, p, tau, lo=1e-10, hi=1e7, n=200_001):
        self.c, self.p, self.tau = float(c), float(p), float(tau)
        self.logx0 = math.log(lo)
        self.dlogx = (math.log(hi) - math.log(lo)) / (n - 1)
        x = np.exp(self.logx0 + self.dlogx * np.arange(n))
        self.F = np.ascontiguousarray(_time_integral(self.c, self.p - 1, self.tau, 0.0, x), dtype=float)
        self.slope0 = self.c ** (-self.p)  # F(x) ~ x c^-p below the grid
        self.total = float(_time_integral(self.c, self.p - 1, self.tau, 0.0, np.inf))

    def args(self):
        return self.logx0, self.dlogx, self.F, self.slope0

    def integral(self, x):
        """F(x) for an array, vectorized."""
        return F_vec(np.asarray(x, dtype=float), *self.args())

    def inverse(self, v):
        """x with F(x) = v, for an array of values in [0, total)."""
        return Finv_vec(np.asarray(v, dtype=float), *self.args())


@njit(cache=True, inline="always")
def F_at(x, logx0, dlogx, F, slope0):
    if x <= 0.0:
        return 0.0
    u = (math.log(x) - logx0) / dlogx
    if u < 0.0:
        return x * slope0
    i = int(u)
    n = F.shape[0]
    if i >= n - 1:
        return F[n - 1]
    f = u - i
    return F[i] + f * (F[i + 1] - F[i])


@njit(cache=True)
def F_vec(x, logx0, dlogx, F, slope0):
    out = np.empty(x.shape[0])
    for k in range(x.shape[0]):
        out[k] = F_at(x[k], logx0, dlogx, F, slope0)
    return out


@njit(cache=True)
def Finv_vec(v, logx0, dlogx, F, slope0):
    out = np.empty(v.shape[0])
    n = F.shape[0]
    for k in range(v.shape[0]):
        val = v[k]
        if val <= F[0]:
            out[k] = val / slope0
            continue
        i = np.searchsorted(F, val) - 1
        if i >= n - 1:
            out[k] = math.exp(logx0 + dlogx * (n - 1))
            continue
        d = F[i + 1] - F[i]
        f = (val - F[i]) / d if d > 0 else 0.0
        out[k] = math.exp(logx0 + dlogx * (i + f))
    return out


@njit(cache=True, inline="always")
def hav_dist2(lat1, lon1, lat2, lon2):
    """Squared great-circle distance in km² (radians in), the etas formula."""
    s1 = math.sin((lat1 - lat2) / 2)
    s2 = math.sin((lon1 - lon2) / 2)
    a = s1 * s1 + math.cos(lat1) * math.cos(lat2) * s2 * s2
    d = 2 * EARTH_RADIUS * math.asin(math.sqrt(min(1.0, a)))
    return d * d


KIND_SEPARABLE, KIND_GAUSS, KIND_POWER = 0, 1, 2


@njit(parallel=True, cache=True)
def score_targets(t, lat, lon, A, M, d, kind, rho, h, s_tgt, mu_dens, mu_rate, targets, t_prev,
                  c, p, tau, logx0, dlogx, F, slope0, hist_n, hist_days):
    """For each target index j (into the time-sorted event arrays), the intensity at the event lambda_j, the
    space-integrated rate lambda*_j and the expected count Lambda_j between t_prev[j] and t_j.

    Source i adds A_i k(dt) S_ij to lambda_j, M_i k(dt) to lambda*_j and M_i [F(dt) - F(t_prev - t_i)] to Lambda_j,
    with S_ij = s(x_j) (separable), the Gaussian density with bandwidth h, or (r² + d_i)^-(1+rho) (power law).
    ``mu_dens[j]`` is the background density at the target, ``mu_rate`` the background rate in R.
    ``hist_n`` > 0 keeps only the last hist_n events; ``hist_days`` > 0 only sources younger than hist_days."""
    nt = targets.shape[0]
    lam = np.empty(nt)
    star = np.empty(nt)
    Lam = np.empty(nt)
    two_h2 = 2.0 * h * h
    gnorm = 1.0 / (math.pi * two_h2) if h > 0 else 0.0
    for q in prange(nt):
        j = targets[q]
        tj = t[j]
        tp = t_prev[q]
        i0 = 0
        if hist_n > 0:
            i0 = max(0, j - hist_n)
        trig = 0.0
        st = 0.0
        L = 0.0
        for i in range(i0, j):
            dt = tj - t[i]
            if dt <= 0.0:
                continue
            if hist_days > 0.0 and tp - t[i] >= hist_days:
                continue
            if hist_days > 0.0 and dt > hist_days:
                k = 0.0
            else:
                k = math.exp(-dt / tau) * (dt + c) ** (-p)
            if k > 0.0:
                if kind == 0:
                    sp = 1.0
                elif kind == 1:
                    r2 = hav_dist2(lat[j], lon[j], lat[i], lon[i])
                    sp = gnorm * math.exp(-r2 / two_h2)
                else:
                    r2 = hav_dist2(lat[j], lon[j], lat[i], lon[i])
                    sp = (r2 + d[i]) ** (-(1.0 + rho))
                trig += A[i] * k * sp
                st += M[i] * k
            upper = dt
            if hist_days > 0.0 and upper > hist_days:
                upper = hist_days
            lower = tp - t[i]
            if lower < 0.0:
                lower = 0.0
            if upper > lower:
                L += M[i] * (F_at(upper, logx0, dlogx, F, slope0) - F_at(lower, logx0, dlogx, F, slope0))
        if kind == 0:
            trig *= s_tgt[q]
        lam[q] = mu_dens[q] + trig
        star[q] = mu_rate + st
        Lam[q] = mu_rate * (tj - tp) + L
    return lam, star, Lam


def etas_source_terms(params, mags, mref):
    """A_i, d_i and M_i (plane-normalised mass) of ETAS sources with magnitudes ``mags``."""
    k0 = 10 ** params["log10_k0"]
    dd = 10 ** params["log10_d"]
    rho = params["rho"]
    A = k0 * np.exp(params["a"] * (mags - mref))
    d = dd * np.exp(params["gamma"] * (mags - mref))
    M = A * np.pi / (rho * d ** rho)
    return A, d, M


def score_etas(events, test_mask, params, mref, area, hist_n=0, hist_days=0.0, table=None):
    """Exact per-event LL, TLL, SLL of an ETAS model (spatial kernel normalised over the plane, as
    etas.evaluation) for the events flagged by ``test_mask``; ``events`` time-sorted, all sources included."""
    t = days(events["time"])
    lat = np.radians(events["latitude"].to_numpy(float))
    lon = np.radians(events["longitude"].to_numpy(float))
    A, d, M = etas_source_terms(params, events["magnitude"].to_numpy(float), mref)
    c, p, tau = 10 ** params["log10_c"], 1 + params["omega"], 10 ** params["log10_tau"]
    table = table or TimeTable(c, p, tau)
    targets = np.flatnonzero(np.asarray(test_mask))
    mu = 10 ** params["log10_mu"]
    t_prev = t[targets - 1]
    lam, star, Lam = score_targets(t, lat, lon, A, M, d, KIND_POWER, params["rho"], 0.0, np.zeros(len(targets)),
                                   np.full(len(targets), mu), mu * area, targets, t_prev, c, p, tau, *table.args(),
                                   hist_n, hist_days)
    return per_event(lam, star, Lam)


def per_event(lam, star, Lam):
    LL = np.log(lam) - Lam
    TLL = np.log(star) - Lam
    return {"LL": LL, "TLL": TLL, "SLL": LL - TLL, "lambd": lam, "lambd_star": star, "int_lambd": Lam}


def days(times, origin=None):
    """Times in days since ``origin`` (default 1970-01-01), as float64."""
    v = np.asarray(times, dtype="datetime64[ns]").astype(np.int64) / 86_400e9
    if origin is not None:
        v = v - np.datetime64(origin, "ns").astype(np.int64) / 86_400e9
    return v
