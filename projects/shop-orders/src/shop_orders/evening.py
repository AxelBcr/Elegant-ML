"""The daily run: tonight's file in, the order list out; and the replay of past evenings as if they were to come."""

from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, models, rule, store, watch
from .data import Refused

INPUTS = ["sold", "stock", "on_order"]


def read_file(path: Path, day: str, products: list[str]) -> pd.DataFrame:
    try:
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError as why:
        raise Refused(f"{path} is missing: export tonight's sales and stock there") from why
    except ValueError as why:
        raise Refused(f"{path} is unreadable: {why}") from why
    rows = data.check(rows, products, INPUTS)
    if set(rows.day) != {day}:
        raise Refused(f"column day: the file is about {', '.join(sorted(set(rows.day))) or 'no day'}, tonight is {day}")
    return rows.set_index("product").loc[products]


def run(state: Path, day: str) -> tuple[list[str], list[str]]:
    """Write the order list of the evening and log it. Returns the problems, which mean a fallback list, and the alarms."""
    with closing(store.connect(state)) as db:
        last = db.execute("SELECT max(day) FROM evenings WHERE sold IS NOT NULL").fetchone()[0]
        if last and day < last:
            raise Refused(f"evening {last} is already logged: {day} can no longer change")
        sales = store.history(db)
        sales = sales[sales.index < day]
        problems, model = [], None
        rows = pd.DataFrame(None, index=sales.columns, columns=INPUTS)
        try:
            rows = read_file(state / "inbox" / f"{day}.csv", day, list(sales.columns))
            sales.loc[day] = rows.sold
        except Refused as why:
            problems.append(str(why))
        try:
            model = models.current(state)
        except Refused as why:
            problems.append(str(why))

        if problems:
            level, ordered = None, np.ceil(sales.tail(rule.THUMB["window"]).mean())
            version = "FALLBACK: one average day"
        else:
            level = rule.levels(sales.to_numpy(), model["window"], model["cover"])[-1].astype(int)
            ordered = np.maximum(level - rows.stock - rows.on_order, 0)
            version = f"version {model['version']}"
        rows = rows.assign(day=day, level=level, ordered=ordered.astype(int), version=version,
                           written=datetime.now().isoformat(timespec="seconds")).reset_index()
        store.save(db, rows)
        orders = state / "orders"
        orders.mkdir(exist_ok=True)
        rows[["day", "product", "ordered", "stock", "on_order", "level", "version"]].to_csv(
            orders / f"{day}.csv", index=False)
        logged = store.evenings(db)
        alarms = [] if problems else watch.alarms(logged[logged.day <= day], sales, pd.Series(model["average"]))
    return problems, alarms


def replay(state: Path, last: str) -> None:
    """Play the real sales from the next evening to `last`. Stock and deliveries are simulated: every order arrives
    complete on the third trading day; the shelves are empty on the first evening."""
    sales = data.table(data.past_sales())
    (state / "inbox").mkdir(parents=True, exist_ok=True)
    with closing(store.connect(state)) as db:
        logged = store.evenings(db)
    done = logged.day.max() if len(logged) else ""
    memory = {name: list(logged.pivot(index="day", columns="product", values=name)[sales.columns].to_numpy(float))
              for name in ("stock", "ordered")} if len(logged) else {"stock": [], "ordered": []}
    for day in sales.index[(sales.index >= data.OPENING) & (sales.index > done) & (sales.index <= last)]:
        stock, ordered = memory["stock"], memory["ordered"]
        delivery = ordered[-rule.LEAD] if len(ordered) >= rule.LEAD else 0
        tonight = pd.DataFrame({"day": day, "product": sales.columns, "sold": sales.loc[day].to_numpy()})
        tonight["stock"] = (stock[-1] + delivery - tonight.sold).astype(int) if stock else 0
        tonight["on_order"] = np.sum(ordered[1 - rule.LEAD:], axis=0, dtype=int) if ordered else 0
        tonight.to_csv(state / "inbox" / f"{day}.csv", index=False)
        problems, alarms = run(state, day)
        for message in problems + alarms:
            print(day, message)
        stock.append(tonight.stock.to_numpy())
        ordered.append(pd.read_csv(state / "orders" / f"{day}.csv").ordered.to_numpy())
    closing_stock = np.array(memory["stock"])[rule.LEAD:]
    print(f"{len(memory['stock'])} evenings logged; cost at the end of the days since the first delivery: "
          f"{rule.cost(closing_stock).sum():,.0f}")
