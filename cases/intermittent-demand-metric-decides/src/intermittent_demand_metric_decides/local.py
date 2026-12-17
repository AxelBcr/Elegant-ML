"""Per-series arms: SES, the Theta port, ETS, ADIDA (one series at a time), and Croston, SBA, TSB (vectorised).

Each per-series function returns (forecasts of months n+1..n+h, one-step fitted values of months 1..n).
"""

import numpy as np
from statsforecast.ets import ets_f, forecast_ets
from statsforecast.models import _adida

QNORM95 = 1.6448536269514722  # qnorm(0.95), the threshold of R's thetaf seasonality test


def ses(y: np.ndarray, h: int, m: int = 12):
    """R's ses: ets(x, "ANN", opt.crit = "mse"); returns mean, fitted, alpha."""
    mod = ets_f(np.asarray(y, float), m=m, model="ANN", opt_crit="mse")
    fc = forecast_ets(mod, h)
    return fc["mean"], fc["fitted"], float(mod["par"][0])


def ets(y: np.ndarray, h: int, m: int = 12):
    """statsforecast AutoETS(season_length=12): ets_f with model ZZZ, AICc, R's positivity and restriction rules."""
    mod = ets_f(np.asarray(y, float), m=m)
    fc = forecast_ets(mod, h)
    return fc["mean"], fc["fitted"]


def adida(y: np.ndarray, h: int):
    out = _adida(np.asarray(y, float), h, fitted=True)
    return out["mean"], out["fitted"]


def snaive(y: np.ndarray, h: int, m: int = 12) -> np.ndarray:
    """R's snaive: the last observed season repeated."""
    last = np.asarray(y, float)[-m:]
    return last[np.arange(h) % m]


def acf(x: np.ndarray, lag_max: int) -> np.ndarray:
    """R's acf: lags 1..lag_max of the demeaned series, divided by the lag-0 sum."""
    d = x - x.mean()
    c0 = d @ d
    return np.array([d[:-k] @ d[k:] for k in range(1, lag_max + 1)]) / c0


def decompose_multiplicative(x: np.ndarray, m: int = 12) -> np.ndarray:
    """R's decompose(type = "multiplicative") seasonal component (length n); NaN where R gives NaN."""
    n = x.size
    w = np.r_[0.5, np.ones(m - 1), 0.5] / m
    half = m // 2
    trend = np.full(n, np.nan)
    trend[half:n - half] = np.convolve(x, w, mode="valid")
    with np.errstate(invalid="ignore", divide="ignore"):
        season = x / trend
    figure = np.empty(m)
    for i in range(m):
        v = season[i::m]
        v = v[~np.isnan(v)]
        figure[i] = v.mean() if v.size else np.nan
    figure = figure / figure.mean()
    return np.tile(figure, n // m + 1)[:n]


class ThetaError(RuntimeError):
    """Where R's thetaf stops with an error (an NA in `if`), which sends the source to the seasonal naive."""


def theta(y: np.ndarray, h: int, m: int = 12, rule: str = "v8.13"):
    """forecast::thetaf ported from R/theta.R at tag v8.13 (rule "v8.13") or the master branch (rule "master")."""
    x = np.asarray(y, float)
    n = x.size
    seasonal = False
    if m > 1 and not np.all(x == x[0]) and n > 2 * m:
        r = acf(x, m)
        stat = np.sqrt((1 + 2 * np.sum(r[:-1] ** 2)) / n)
        seasonal = abs(r[m - 1]) / stat > QNORM95
    season = None
    if seasonal:
        season = decompose_multiplicative(x, m)
        thr = 1e-10 if rule == "v8.13" else 1e-4
        small = np.abs(season[~np.isnan(season)]) < thr
        if small.any():
            if rule == "master":
                seasonal = False  # master: switch to non-seasonal Theta
            # v8.13: warning only; x stays unadjusted and the forecast is still multiplied by the indices
        elif np.isnan(season).any():
            raise ThetaError("NA seasonal index")
        else:
            x = x / season
    mean, fitted, alpha = ses(x, h, m)
    slope = np.polyfit(np.arange(n), x, 1)[0]
    alpha = max(1e-10, alpha)
    mean = mean + slope / 2 * (np.arange(h) + (1 - (1 - alpha) ** n) / alpha)
    if seasonal:
        mean = mean * np.tile(season[-m:], h // m + 1)[:h]
        fitted = fitted * season
    return mean, fitted


ARMS = {"SES": lambda y, h: ses(y, h)[:2], "Theta": theta, "ETS": ets, "ADIDA": adida}


def run_series(y_row: np.ndarray, origins, h: int, arms=("SES", "Theta", "ETS", "ADIDA"), back: int = 12,
               fallback: bool = True, theta_rule: str = "v8.13"):
    """Forecasts (len(origins), h) and mean squared one-step fitted error over the last `back` months, per arm.

    An arm error falls back to the seasonal naive (the source's rule); NaN forecasts become 0. Returns
    {arm: (forecasts, sigma2, n_errors)}.
    """
    out = {}
    for arm in arms:
        f = np.empty((len(origins), h))
        s2 = np.empty(len(origins))
        errs = 0
        for k, o in enumerate(origins):
            hist = y_row[:o]
            try:
                mean, fit = (theta(hist, h, rule=theta_rule) if arm == "Theta" else ARMS[arm](hist, h))
            except Exception:
                if not fallback:
                    raise
                errs += 1
                mean, fit = snaive(hist, h), np.r_[np.full(12, np.nan), hist[:-12]]
            f[k] = np.nan_to_num(mean, nan=0.0)
            e = hist[-back:] - np.asarray(fit)[-back:]
            s2[k] = np.nanmean(e ** 2) if np.isfinite(e).any() else 0.0
        out[arm] = (f, s2, errs)
    return out


def _init(y: np.ndarray):
    """Initial size (mean size in months 1..12, 1 if none), gap (mean gap there, 12 if fewer than two demands),
    occurrence (share of demand months there, 1/12 if none), and the last demand month (0 if none)."""
    first = y[:, :12]
    pos = first > 0
    cnt = pos.sum(1)
    z = np.where(cnt > 0, first.sum(1) / np.maximum(cnt, 1), 1.0)
    p = np.where(cnt > 0, cnt / 12, 1 / 12)
    g = np.full(y.shape[0], 12.0)
    last = np.zeros(y.shape[0])
    for i in range(y.shape[0]):
        months = np.flatnonzero(pos[i]) + 1
        if months.size >= 2:
            g[i] = np.diff(months).mean()
        if months.size:
            last[i] = months[-1]
    return z, g, p, last


def croston_path(y: np.ndarray, alpha: float, sba: bool = False) -> np.ndarray:
    """fc[:, m] = forecast of month m+1 made after month m (m = 0..T); months 1..12 initialise, updates from 13."""
    n, T = y.shape
    z, g, _, last = _init(y)
    fc = np.empty((n, T + 1))
    fac = (1 - alpha / 2) if sba else 1.0
    fc[:, :13] = (fac * z / g)[:, None]
    for m in range(13, T + 1):
        d = y[:, m - 1]
        hit = d > 0
        q = m - last
        z = np.where(hit, z + alpha * (d - z), z)
        g = np.where(hit, g + alpha * (q - g), g)
        last = np.where(hit, m, last)
        fc[:, m] = fac * z / g
    return fc


def tsb_path(y: np.ndarray, alpha_z: float, alpha_p: float) -> np.ndarray:
    n, T = y.shape
    z, _, p, _ = _init(y)
    fc = np.empty((n, T + 1))
    fc[:, :13] = (p * z)[:, None]
    for m in range(13, T + 1):
        d = y[:, m - 1]
        hit = d > 0
        p = p + alpha_p * (hit - p)
        z = np.where(hit, z + alpha_z * (d - z), z)
        fc[:, m] = p * z
    return fc


def path_sigma2(y: np.ndarray, fc: np.ndarray, o: int, back: int = 12) -> np.ndarray:
    """Mean squared one-step error of a path over months o-back+1..o."""
    months = np.arange(o - back + 1, o + 1)
    return ((y[:, months - 1] - fc[:, months - 1]) ** 2).mean(1)
