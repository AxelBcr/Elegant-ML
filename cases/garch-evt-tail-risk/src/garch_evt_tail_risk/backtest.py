"""Rolling one-day VaR and ES forecasts: every origin t fits on the n + 1 losses ending at t and forecasts t + 1."""

import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

from . import filters, tails

LEVELS = np.array([0.95, 0.975, 0.99, 0.995, 0.999])
ARMS = ["EVT", "N", "t", "skt", "FHS", "UEVT", "HS", "EVT_k50", "EVT_k150", "EVT_k200", "EVT_t"]
DIAG_EVERY = 20


def ljung_box_p(z, lags=10):
    z = z - z.mean()
    n = z.size
    acf = np.array([np.dot(z[k:], z[:-k]) for k in range(1, lags + 1)]) / np.dot(z, z)
    qstat = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lags + 1)))
    return float(stats.chi2.sf(qstat, lags))


def gpd_ks_p(z, k, xi, beta):
    """Kolmogorov-Smirnov p-value of the excesses' probability-integral transforms under the fitted GPD."""
    s = np.sort(z)[::-1]
    y = s[:k] - s[k]
    pit = 1.0 - np.exp(-y / beta) if abs(xi) < 1e-9 else 1.0 - (1.0 + xi * y / beta) ** (-1.0 / xi)
    return float(stats.kstest(pit, "uniform").pvalue)


def _fit_hygiene(xw, dist, prev, o, refit):
    """Warm-started fit; a failed fit is retried cold, then the previous parameters are carried forward.
    Between refits (refit=False) the previous parameters filter the new window."""
    if not refit and prev is not None:
        z, s, m = filters.filter_fixed(xw, prev, o)
        return prev, z, s, m, 0, 0
    res, retried = None, 0
    for start in ((prev, None) if prev is not None else (None,)):
        try:
            res = filters.fit(xw, dist, start, o)
        except (ValueError, np.linalg.LinAlgError):
            res = None
        if res is not None and res[4]:
            return res[0], res[1], res[2], res[3], retried, 0
        retried = 1
    if prev is not None:
        z, s, m = filters.filter_fixed(xw, prev, o)
        return prev, z, s, m, 1, 1
    return res[0], res[1], res[2], res[3], 1, 0  # first window of a chunk: keep the cold fit


def rolling_chunk(x, origins, n=1000, dists=("N", "t", "skt"), o=0, refit_every=1, extra=True, k=100):
    """Forecasts for test days origins + 1. Returns a dict of arrays indexed like `origins`.

    fc[i, arm, level, 0|1] holds VaR and ES before clipping; sig[i, d] the one-step volatility of filter d."""
    warnings.simplefilter("ignore")
    m, L = len(origins), LEVELS.size
    out = {
        "fc": np.full((m, len(ARMS), L, 2), np.nan),
        "sig": np.full((m, 3), np.nan),
        "params": {d: np.full((m, {"N": 4, "t": 5, "skt": 6}[d] + o), np.nan) for d in dists},
        "retried": {d: np.zeros(m, np.int8) for d in dists},
        "carried": {d: np.zeros(m, np.int8) for d in dists},
        "evt": np.full((m, 6), np.nan),  # xi, beta_u, u, se_xi, on_bound, gain-tail xi
        "xi_t": np.full(m, np.nan),
        "diag": np.full((m, 3), np.nan),  # Ljung-Box p of z, of z^2, KS p of the GPD fit (every 20th window)
    }
    prev = {d: None for d in dists}
    col = {"N": 0, "t": 1, "skt": 2}
    fc = out["fc"]
    for i, t in enumerate(origins):
        xw = x[t - n: t + 1]
        refit = (i % refit_every == 0) or any(prev[d] is None for d in dists)
        for d in dists:
            p, z, s, mu, r, c = _fit_hygiene(xw, d, prev[d], o, refit)
            prev[d] = p
            out["params"][d][i] = p
            out["retried"][d][i], out["carried"][d][i] = r, c
            out["sig"][i, col[d]] = s

            def put(arm, zq, es):
                fc[i, ARMS.index(arm), :, 0] = mu + s * np.asarray(zq)
                fc[i, ARMS.index(arm), :, 1] = mu + s * np.asarray(es)

            if d == "N":
                put("N", *tails.normal_tail(LEVELS))
                put("FHS", *tails.empirical_tail(z, LEVELS))
                zq, es, xi, beta, u, se, bound = tails.evt_tail(z, LEVELS, k)
                put("EVT", zq, es)
                gain = np.nan
                if extra:
                    for kk in (50, 150, 200):
                        put(f"EVT_k{kk}", *tails.evt_tail(z, LEVELS, kk)[:2])
                    gain = tails.evt_tail(-z, LEVELS, k)[2]
                out["evt"][i] = [xi, beta, u, se, bound, gain]
                if t % DIAG_EVERY == 0:
                    out["diag"][i] = [ljung_box_p(z), ljung_box_p(z**2), gpd_ks_p(z, k, xi, beta)]
            elif d == "t":
                put("t", *tails.std_t_tail(LEVELS, p[4 + o]))
                if extra:
                    zq, es, xi_t = tails.evt_tail(z, LEVELS, k)[:3]
                    put("EVT_t", zq, es)
                    out["xi_t"][i] = xi_t
            else:
                put("skt", *tails.skt_tail(LEVELS, p[4 + o], p[5 + o]))
        if extra:
            raw = x[t - n + 1: t + 1]
            fc[i, ARMS.index("UEVT")] = np.column_stack(tails.evt_tail(raw, LEVELS, k)[:2])
            fc[i, ARMS.index("HS")] = np.column_stack(tails.empirical_tail(raw, LEVELS))
    return out


def _merge(parts):
    def cat(vals):
        if isinstance(vals[0], dict):
            return {key: cat([v[key] for v in vals]) for key in vals[0]}
        return np.concatenate(vals)
    return cat(parts)


def rolling(series, n=1000, chunks=8, workers=None, **kw):
    """Run rolling_chunk over every test day of each series in `series` (name -> loss array), `chunks` contiguous
    chunks per series (each starts cold, so results are deterministic given the chunking), in parallel."""
    workers = workers or int(os.environ.get("GARCH_EVT_WORKERS", "8"))
    jobs = []
    for name, x in series.items():
        origins = np.arange(n, len(x) - 1)
        for part in np.array_split(origins, chunks):
            jobs.append((name, x, part))
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(rolling_chunk, x, part, n, **kw) for _, x, part in jobs]
        results = [f.result() for f in futs]
    out = {}
    for name in series:
        out[name] = _merge([r for (nm, _, _), r in zip(jobs, results) if nm == name])
    return out
