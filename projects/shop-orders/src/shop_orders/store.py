"""The shop's log, one SQLite file: each evening's inputs, order, time and model version."""

import sqlite3
from pathlib import Path

import pandas as pd

from . import data

COLUMNS = ["day", "product", "sold", "stock", "on_order", "level", "ordered", "version", "written"]


def connect(state: Path) -> sqlite3.Connection:
    state.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(state / "shop.db")
    db.execute(f"CREATE TABLE IF NOT EXISTS evenings ({', '.join(COLUMNS)}, PRIMARY KEY (day, product))")
    return db


def save(db: sqlite3.Connection, rows: pd.DataFrame) -> None:
    values = rows[COLUMNS].astype(object).where(rows[COLUMNS].notna(), None).values.tolist()
    with db:
        db.executemany(f"INSERT OR REPLACE INTO evenings VALUES ({', '.join('?' * len(COLUMNS))})", values)


def evenings(db: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM evenings ORDER BY day", db)


def history(db: sqlite3.Connection) -> pd.DataFrame:
    """Units sold per day and product: the past up to the opening, then the evenings logged since."""
    past = data.past_sales()
    logged = evenings(db).dropna(subset="sold")
    return data.table(pd.concat([past[past.day < data.OPENING], logged[["day", "product", "sold"]]]))
