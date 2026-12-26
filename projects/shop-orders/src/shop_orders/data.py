"""The past sales: download, hash, cleaning, choice of the 50 products; and the contract every batch must meet."""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
RAW = DATA / "online_retail_ii.zip"
SALES = DATA / "sales.csv"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"  # CC BY 4.0, doi:10.24432/C5CG6D
RAW_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
SALES_SHA256 = "fefa320af04decd42690831d51ccce7ec8467c9ccea24dcfc13301c6ba6deb90"
OPENING = "2011-06-01"  # first evening of the daily run; every choice rests on the days before
N_PRODUCTS = 50
NON_PRODUCT = {"POST", "DOT", "C2", "C3", "M", "D", "S", "B", "BANK CHARGES", "ADJUST", "ADJUST2", "AMAZONFEE", "CRUK"}
# Whole numbers the contract accepts. The largest day of the past is 10,800 units; stock is negative when units are owed.
LIMITS = {"sold": (0, 20_000), "stock": (-100_000, 100_000), "on_order": (0, 100_000)}


class Refused(Exception):
    """Data that must not be used; the message says what to repair."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_raw() -> None:
    if not RAW.exists():
        raise Refused(f"{RAW} is missing: run `uv run shop fetch`")
    if sha256(RAW) != RAW_SHA256:
        raise Refused(f"{RAW} has changed since it was published: delete it, then run `uv run shop fetch`")


def fetch() -> None:
    DATA.mkdir(exist_ok=True)
    if not RAW.exists():
        print(f"downloading {URL}")
        part = RAW.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(RAW)
    check_raw()
    past_sales()


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Units sold per trading day (rows) and product (columns), as known in the evening of each day."""
    raw["StockCode"] = raw.StockCode.str.strip().str.upper()
    raw["day"] = raw.InvoiceDate.dt.strftime("%Y-%m-%d")
    raw["units"] = raw.Quantity.abs()
    raw["Customer ID"] = raw["Customer ID"].fillna(-1)
    sale = ["day", "StockCode", "Customer ID", "units"]
    cancelled = raw.Invoice.str.startswith("C")
    sold = raw[raw.Invoice.str.isdigit() & (raw.Quantity > 0) & (raw.Price > 0)
               & ~raw.StockCode.isin(NON_PRODUCT) & ~raw.StockCode.str.contains("^(?:TEST|GIFT)")]
    same_day = pd.MultiIndex.from_frame(sold[sale]).map(raw[cancelled].groupby(sale).size()).fillna(0)
    sold = sold[sold.groupby(sale).cumcount() >= same_day]
    return sold.pivot_table(index="day", columns="StockCode", values="units", aggfunc="sum", fill_value=0)


def choose(sales: pd.DataFrame) -> pd.DataFrame:
    """The largest sellers among products sold on at least half of the days before the opening."""
    past = sales[sales.index < OPENING]
    steady = past.columns[(past > 0).mean() >= 0.5]
    return sales[past[steady].sum().nlargest(N_PRODUCTS).index]


def past_sales() -> pd.DataFrame:
    """One line per trading day and product: day, product, sold. Rebuilt from the raw file when missing or altered."""
    if not SALES.exists() or sha256(SALES) != SALES_SHA256:
        check_raw()
        print(f"writing {SALES} from the raw file (about a minute)")
        with zipfile.ZipFile(RAW) as z, z.open("online_retail_II.xlsx") as f:
            first, second = pd.read_excel(f, sheet_name=None, dtype={"Invoice": str, "StockCode": str}).values()
        first = first[first.InvoiceDate < "2010-12-01"]  # 1 to 9 December 2010 are in both sheets
        sold = choose(clean(pd.concat([first, second], ignore_index=True)))
        sold.stack().rename("sold").rename_axis(["day", "product"]).to_csv(SALES, lineterminator="\n")
    return pd.read_csv(SALES, dtype=str)


def check(rows: pd.DataFrame, products: list[str], columns: list[str]) -> pd.DataFrame:
    """The contract: whole numbers within LIMITS, and each day one line for each product. Names the faulty column."""
    for name in ("day", "product", *columns):
        if name not in rows:
            raise Refused(f"column {name} is missing; found: {', '.join(map(str, rows))}")
    for name in columns:
        low, high = LIMITS[name]
        number = pd.to_numeric(rows[name], errors="coerce")
        wrong = rows[~(number.between(low, high) & (number % 1 == 0))]
        if len(wrong):
            line = wrong.iloc[0]
            raise Refused(f"column {name}: {line[name]!r} for product {line['product']} on {line['day']}; "
                          f"expected a whole number from {low} to {high}")
        rows = rows.assign(**{name: number.astype("int64")})
    unknown = rows[~rows["product"].isin(products)]
    if len(unknown):
        raise Refused(f"column product: {unknown['product'].iloc[0]!r} is unknown to the shop")
    lines = rows.groupby("day")["product"].agg(["size", "nunique"])
    uneven = lines[(lines != len(products)).any(axis=1)]
    if len(uneven):
        raise Refused(f"column product: {uneven.index[0]} has {uneven['size'].iloc[0]} lines for "
                      f"{uneven['nunique'].iloc[0]} products; expected one line for each of the {len(products)}")
    return rows


def table(rows: pd.DataFrame) -> pd.DataFrame:
    """Checked units sold, one row per day and one column per product, in the order of the past sales."""
    products = list(rows["product"].unique()[:N_PRODUCTS])
    return check(rows, products, ["sold"]).pivot(index="day", columns="product", values="sold")[products]
