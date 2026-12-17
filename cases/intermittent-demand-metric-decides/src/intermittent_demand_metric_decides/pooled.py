"""PR and PQR: one coefficient vector on the lags of all series, each series divided by its mean up to the origin.

Rows (i, t) have target month t (1-based) and lags y_{t-1}, ..., y_{t-L}; a horizon-H target is y_t + ... + y_{t+H-1}.
With no intercept, mu * (x/mu)'beta = x'beta, so the normalisation weights the rows of the fit and leaves forecasts
from raw lags unchanged (the source multiplies normalised forecasts back by the mean; the two agree to rounding).
"""

import warnings

import numpy as np
import statsmodels.api as sm
from scipy import sparse
from scipy.optimize import linprog
from sklearn.linear_model import QuantileRegressor

LAGS = 15


def series_means(y: np.ndarray, o: int) -> np.ndarray:
    """Mean of months 1..o per series, 1 when it is 0 (as the source)."""
    mu = y[:, :o].mean(axis=1)
    return np.where(mu == 0, 1.0, mu)


def design(y: np.ndarray, o: int, lags: int = LAGS, horizon: int = 1, parts=None, first: int | None = None,
           normalise: bool = True):
    """Normalised rows of the fit at origin o: X (rows, lags), target (rows,), part index (rows,), target month (rows,).

    Target months t run from lags+1 (or `first`) to o-horizon+1, so every target month is at or before o.
    """
    parts = np.arange(y.shape[0]) if parts is None else np.asarray(parts)
    mu = series_means(y, o)[parts] if normalise else np.ones(parts.size)
    t_first = lags + 1 if first is None else first
    months = np.arange(t_first, o - horizon + 2)
    cols = months - 1  # 0-based column of the target month
    X = np.stack([y[np.ix_(parts, cols - k)] for k in range(1, lags + 1)], axis=-1)  # (parts, months, lags)
    tgt = sum(y[np.ix_(parts, cols + j)] for j in range(horizon))
    X = X / mu[:, None, None]
    tgt = tgt / mu[:, None]
    pid = np.repeat(parts, months.size)
    tm = np.tile(months, parts.size)
    return X.reshape(-1, lags), tgt.reshape(-1), pid, tm


def fit_ols(X, t) -> np.ndarray:
    """OLS without intercept, as R's glm(y ~ Lag1 + ... + LagL + 0) with the Gaussian family."""
    return np.linalg.lstsq(X, t, rcond=None)[0]


def fit_quantile(X, t, tau: float) -> tuple[np.ndarray, float]:
    """Linear quantile regression without intercept: the dual LP max t'a s.t. X'a = 0, a in [tau-1, tau], solved by
    HiGHS; beta is the dual of the equality rows. Same optimum as scikit-learn's primal LP, about 100 times faster.
    Returns beta and the mean pinball loss."""
    r = linprog(-t, A_eq=sparse.csr_matrix(X.T), b_eq=np.zeros(X.shape[1]), bounds=(tau - 1, tau), method="highs")
    assert r.status == 0, r.message
    beta = -r.eqlin.marginals
    return beta, pinball_mean(t - X @ beta, tau)


def fit_quantile_sklearn(X, t, tau: float) -> tuple[np.ndarray, float]:
    """The plan's solver: scikit-learn QuantileRegressor(alpha=0, fit_intercept=False, solver="highs")."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = QuantileRegressor(quantile=tau, alpha=0.0, fit_intercept=False, solver="highs").fit(sparse.csc_matrix(X), t)
    return m.coef_.copy(), pinball_mean(t - X @ m.coef_, tau)


def fit_quantile_statsmodels(X, t, tau: float) -> tuple[np.ndarray, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        beta = np.asarray(sm.QuantReg(t, X).fit(q=tau, max_iter=5000).params)
    return beta, pinball_mean(t - X @ beta, tau)


def pinball_mean(u: np.ndarray, tau: float) -> float:
    return float(np.mean(u * (tau - (u < 0))))


def lag_matrix(y: np.ndarray, o: int, lags: int = LAGS) -> np.ndarray:
    """Lags at origin o for the forecast of month o+1: columns y_o, y_{o-1}, ..., y_{o-L+1}."""
    return y[:, o - lags:o][:, ::-1]


def forecast_recursive(y: np.ndarray, o: int, beta: np.ndarray, steps: int) -> np.ndarray:
    """Forecasts of months o+1..o+steps fed back as lags (the source's forec_recursive), on the raw scale."""
    lags = lag_matrix(y, o, beta.size).astype(float)
    out = np.empty((y.shape[0], steps))
    for s in range(steps):
        out[:, s] = lags @ beta
        lags = np.concatenate([out[:, s:s + 1], lags[:, :-1]], axis=1)
    return out


def forecast_direct(y: np.ndarray, o: int, beta: np.ndarray) -> np.ndarray:
    return lag_matrix(y, o, beta.size) @ beta


def insample_mse(y: np.ndarray, o: int, beta: np.ndarray, back: int = 12) -> np.ndarray:
    """Mean squared one-step error of the fit's predictions over months max(L+1, o-back+1)..o, per series."""
    lags = beta.size
    months = np.arange(max(lags + 1, o - back + 1), o + 1)
    err = np.stack([y[:, m - 1] - lag_matrix(y, m - 1, lags) @ beta for m in months], axis=1)
    return (err ** 2).mean(axis=1)
