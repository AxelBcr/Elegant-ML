"""Clean UCI Online Retail II into daily unit demand per SKU on trading days, and select the 50 SKUs."""

import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .fetch import DATA, ZIP

TRAIN_END = pd.Timestamp("2011-05-31")
N_SKUS = 50
NON_PRODUCT = {"POST", "DOT", "C2", "C3", "M", "D", "S", "B", "BANK CHARGES", "ADJUST", "ADJUST2", "AMAZONFEE",
               "CRUK"}
CACHE = DATA / "clean.pkl"


@dataclass
class Sales:
    dates: pd.DatetimeIndex  # trading days
    skus: list[str]  # the selected SKUs
    demand: np.ndarray  # (days, skus) units
    price: np.ndarray  # (days, skus) quantity-weighted mean unit price, NaN on days without a sale
    n_train: int  # trading days up to TRAIN_END
    log: list[str]  # cleaning log


def extend_calendar(dates: pd.DatetimeIndex, n: int) -> pd.DatetimeIndex:
    """The trading days plus n future days, Sunday to Friday (the shop's usual week), for forecasts past the data."""
    extra = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=2 * n)
    return dates.append(extra[extra.day_of_week != 5][:n])


def _read_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    with zipfile.ZipFile(ZIP) as z, z.open("online_retail_II.xlsx") as f:
        sheets = pd.read_excel(f, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    a, b = sheets["Year 2009-2010"], sheets["Year 2010-2011"]
    return a, b


def _match_cancellations(df: pd.DataFrame) -> np.ndarray:
    """Indices of positive lines cancelled later: same StockCode, customer and quantity, latest earlier line first."""
    cust = df["Customer ID"].fillna(-1)
    pos = df[~df.Invoice.str.startswith("C") & (df.Quantity > 0)]
    canc = df[df.Invoice.str.startswith("C") & (df.Quantity < 0)].sort_values("InvoiceDate")
    pool: dict[tuple, list] = {}
    for i, code, c, q, t in zip(pos.index, pos.StockCode, cust[pos.index], pos.Quantity, pos.InvoiceDate):
        pool.setdefault((code, c, q), []).append((t, i))
    for v in pool.values():
        v.sort()
    matched = []
    for code, c, q, t in zip(canc.StockCode, cust[canc.index], -canc.Quantity, canc.InvoiceDate):
        lines = pool.get((code, c, q))
        if not lines:
            continue
        k = np.searchsorted([x[0] for x in lines], t, side="right") - 1  # latest line at or before the cancellation
        if k >= 0:
            matched.append(lines.pop(k)[1])
    return np.array(matched, dtype=int)


def clean(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    log = []
    overlap = a.InvoiceDate >= "2010-12-01"
    log.append(f"rows: {len(a)} (sheet 2009-2010) + {len(b)} (sheet 2010-2011); "
               f"dropped {int(overlap.sum())} rows of 2010-12-01..2010-12-09 present in both sheets")
    df = pd.concat([a[~overlap], b], ignore_index=True)
    df["StockCode"] = df.StockCode.str.strip().str.upper()
    cancels = df.Invoice.str.startswith("C")
    matched = _match_cancellations(df)
    log.append(f"cancellations: {int(cancels.sum())} lines; {len(matched)} matched an earlier line "
               f"({int(df.loc[matched, 'Quantity'].sum())} units), both removed")
    df = df.drop(index=matched)
    df = df[~df.Invoice.str.startswith("C")]
    for name, rule in [
        ("adjustments (invoice A...)", lambda x: x.Invoice.str.startswith("A")),
        ("non-positive quantity", lambda x: x.Quantity <= 0),
        ("non-positive price", lambda x: x.Price <= 0),
        ("non-product codes", lambda x: x.StockCode.isin(NON_PRODUCT) | x.StockCode.str.startswith("TEST")
         | x.StockCode.str.startswith("GIFT")),
    ]:
        mask = rule(df)
        log.append(f"{name}: dropped {int(mask.sum())} rows")
        df = df[~mask]
    log.append(f"kept {len(df)} rows, {df.StockCode.nunique()} SKUs")
    return df, log


def load() -> Sales:
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    df, log = clean(*_read_raw())
    df["Date"] = df.InvoiceDate.dt.normalize()
    df["Value"] = df.Quantity * df.Price
    daily = df.groupby(["Date", "StockCode"])[["Quantity", "Value"]].sum()
    qty = daily.Quantity.unstack(fill_value=0)
    dates = qty.index
    n_train = int((dates <= TRAIN_END).sum())
    log.append(f"trading days: {len(dates)} ({dates[0].date()}..{dates[-1].date()}), {n_train} in training")
    tr = qty.iloc[:n_train]
    frequent = tr.columns[(tr > 0).sum() >= n_train / 2]
    skus = list(tr[frequent].sum().sort_values(ascending=False).index[:N_SKUS])
    log.append(f"SKUs selling on at least half of the {n_train} training days: {len(frequent)}; "
               f"kept the {len(skus)} largest by training volume")
    val = daily.Value.unstack()[skus]
    sales = Sales(dates, skus, qty[skus].to_numpy(float), (val / qty[skus].replace(0, np.nan)).to_numpy(),
                  n_train, log)
    pd.to_pickle(sales, CACHE)
    return sales
