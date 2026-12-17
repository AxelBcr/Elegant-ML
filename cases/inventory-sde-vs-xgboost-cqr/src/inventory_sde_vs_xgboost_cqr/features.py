"""Features for the global XGBoost forecasters: one row per (origin, SKU, horizon), known at the origin."""

import numpy as np
import pandas as pd

ORIGIN_FEATURES = ["lag1", "lag2", "lag3", "lag4", "lag5", "lag6", "lag7", "mean7", "mean28", "mean91", "std28",
                   "zero28", "price"]
NAMES = ["sku", "horizon", *ORIGIN_FEATURES, "same_weekday8", "dow", "month", "doy", "to_xmas"]
TYPES = ["c"] + ["q"] * (len(NAMES) - 1)


def days_to_christmas(dates: pd.DatetimeIndex) -> np.ndarray:
    xmas = pd.to_datetime([f"{y}-12-25" for y in dates.year])
    past = dates > xmas
    xmas = xmas.where(~past, pd.to_datetime([f"{y + 1}-12-25" for y in dates.year]))
    return np.asarray((xmas - dates).days, float)


class Features:
    """Origin day o knows demand up to o - 1; the target of horizon h is day o + h - 1."""

    def __init__(self, demand: np.ndarray, price: np.ndarray, calendar: pd.DatetimeIndex):
        self.demand = demand
        n_days, n_skus = demand.shape
        d = pd.DataFrame(demand)
        past = d.shift(1)
        cols = [d.shift(k) for k in range(1, 8)]
        cols += [past.rolling(w, min_periods=1).mean() for w in (7, 28, 91)]
        cols += [past.rolling(28, min_periods=2).std(), (past == 0).where(past.notna()).rolling(28, min_periods=1).mean()]
        cols += [pd.DataFrame(price).ffill().shift(1)]
        self.origin = np.stack([c.to_numpy(float) for c in cols], axis=-1)  # (days, skus, F)
        # mean of the last 8 trading days with a given weekday, strictly before the origin
        self.calendar = calendar
        dow = calendar.day_of_week.to_numpy()
        self.same_wd = np.full((n_days + 1, 7, n_skus), np.nan)
        for wd in range(7):
            idx = np.flatnonzero(dow[:n_days] == wd)
            if len(idx) == 0:
                continue
            roll = pd.DataFrame(demand[idx]).rolling(8, min_periods=1).mean().to_numpy()
            k = np.searchsorted(idx, np.arange(n_days + 1)) - 1  # last day of that weekday before o
            ok = k >= 0
            self.same_wd[ok, wd] = roll[k[ok]]
        self.target_cal = np.stack([dow, calendar.month.to_numpy(), calendar.day_of_year.to_numpy(),
                                    days_to_christmas(calendar)], axis=-1).astype(float)

    def design(self, origins: np.ndarray, horizons: np.ndarray, skus: np.ndarray | None = None):
        """Rows for every (origin, sku, horizon); returns X (rows, F), target day index (rows,), sku index (rows,)."""
        n_skus = self.demand.shape[1]
        skus = np.arange(n_skus) if skus is None else skus
        o, j, h = (a.ravel() for a in np.meshgrid(origins, skus, horizons, indexing="ij"))
        tgt = o + h - 1
        cal = self.target_cal[tgt]
        sw = self.same_wd[o, cal[:, 0].astype(int), j]
        X = np.column_stack([j, h, self.origin[o, j], sw, cal]).astype(np.float32)
        return X, tgt, j

    def target(self, tgt: np.ndarray, j: np.ndarray) -> np.ndarray:
        return self.demand[tgt, j]

    def cumulative_target(self, o: np.ndarray, j: np.ndarray, span: int) -> np.ndarray:
        return sum(self.demand[o + k, j] for k in range(span))
