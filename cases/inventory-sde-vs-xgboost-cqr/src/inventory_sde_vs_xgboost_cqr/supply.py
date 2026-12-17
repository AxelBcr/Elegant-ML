"""Simulated supply: a two-state yield regime shared by all SKUs, driven by the calendar and recent demand."""

import numpy as np
import pandas as pd

P_DISRUPT, P_PEAK, P_DEMAND, P_RECOVER = 0.01, 0.04, 0.02, 0.2
NORMAL, DISRUPTED = (38.0, 2.0), (5.0, 5.0)


def peak_season(dates: pd.DatetimeIndex) -> np.ndarray:
    """s(t): 0 until 1 October, linear to 1 on 1 December, 1 until 31 December."""
    start = pd.to_datetime([f"{y}-10-01" for y in dates.year])
    full = pd.to_datetime([f"{y}-12-01" for y in dates.year])
    ramp = np.asarray((dates - start).days / (full - start).days, float)
    return np.where(dates.month >= 10, np.clip(ramp, 0.0, 1.0), 0.0)


def disruption_probability(dates: pd.DatetimeIndex, total_demand: np.ndarray, n_train: int) -> np.ndarray:
    """P(normal -> disrupted) per day from the calendar and the 5-day demand of the selected SKUs."""
    d5 = pd.Series(total_demand).rolling(5, min_periods=1).sum().to_numpy()
    month = dates.month.to_numpy()
    seasonal = pd.Series(d5[:n_train]).groupby(month[:n_train]).mean()
    high = d5 > seasonal.reindex(month).to_numpy()
    return P_DISRUPT + P_PEAK * peak_season(dates) + P_DEMAND * high


def simulate_yield(seed: int, p_disrupt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Yield rho_t and the regime (1 = disrupted) for every trading day; regime 0 on the first day."""
    rng = np.random.default_rng([seed, 7])
    n = len(p_disrupt)
    regime = np.zeros(n, int)
    u = rng.random(n)
    for t in range(1, n):
        regime[t] = (u[t] < p_disrupt[t - 1]) if regime[t - 1] == 0 else (u[t] >= P_RECOVER)
    rho = np.where(regime == 1, rng.beta(*DISRUPTED, n), rng.beta(*NORMAL, n))
    return rho, regime
