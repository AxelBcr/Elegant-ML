"""Error measures: the source's MASE path (utils/error_calculator.R), MAE, RMSE, RMSSE and pinball loss."""

import numpy as np


def source_mase(fc: np.ndarray, test: np.ndarray, train: np.ndarray, seasonality: int = 12):
    """Per-series MASE as calculate_mase: lag-12 in-sample scale, lag 1 when the ratio is 0/0, infinite and
    undefined values dropped. Returns (kept values, boolean mask of kept series)."""
    mae = np.abs(test - fc).mean(1)
    s12 = np.abs(train[:, seasonality:] - train[:, :-seasonality]).mean(1)
    s1 = np.abs(np.diff(train, axis=1)).mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mase = mae / s12
        mase = np.where(np.isnan(mase), mae / s1, mase)
    keep = np.isfinite(mase)
    return mase[keep], keep


def source_errors(fc: np.ndarray, test: np.ndarray, train: np.ndarray) -> dict:
    """The source's summary: mean and median MASE (after its drop rule), MAE and RMSE over all series."""
    mase, keep = source_mase(fc, test, train)
    mae = np.abs(test - fc).mean(1)
    rmse = np.sqrt(((test - fc) ** 2).mean(1))
    return {"mean_mase": float(mase.mean()), "median_mase": float(np.median(mase)),
            "mean_mae": float(mae.mean()), "median_mae": float(np.median(mae)),
            "mean_rmse": float(rmse.mean()), "median_rmse": float(np.median(rmse)),
            "mase_dropped": int((~keep).sum())}


def pinball(u: np.ndarray, tau: float) -> np.ndarray:
    """rho_tau(u) = u (tau - 1{u < 0}), u = outcome minus quantile forecast."""
    return u * (tau - (u < 0))
