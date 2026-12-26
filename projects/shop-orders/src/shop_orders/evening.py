"""The daily run: tonight's file in, the order list out; and the replay of past evenings as if they were to come."""

import shutil
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, models, rule, watch
from .data import Refused

INPUTS = list(data.LIMITS)


def read_file(path: Path, day: str, products: list[str]) -> pd.DataFrame:
    try:
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as why:
        raise Refused(f"{path} is missing, damaged or held by another program: {why}") from why
    rows = data.check(rows, products, INPUTS)
    if set(rows.day) != {day}:
        raise Refused(f"column day: the file is about {', '.join(sorted(set(rows.day))) or 'no day'}, tonight is {day}")
    return rows.set_index("product").loc[products]


def run(state: Path, day: str) -> tuple[list[str], list[str]]:
    """Write and log the evening's order list. Returns the problems, which mean a fallback list, and the messages.

    An evening followed by others only has its inputs corrected. A failed rerun leaves the log and the list alone."""
    if not data.OPENING <= day <= date.today().isoformat():
        raise Refused(f"{day} is before the opening, {data.OPENING}, or after today, {date.today()}: "
                      "check the date typed, or the clock of this computer")
    inbox = state / "inbox" / f"{day}.csv"
    logged = data.log(state)
    known = logged.dropna(subset="sold").day
    if len(known) and day < known.max():
        sent = logged[logged.day == day].set_index("product")
        if sent.empty:
            raise Refused(f"{day} was never run and {known.max()} is already logged. If {known.max()} is a wrong day: "
                          f"`uv run shop forget {known.max()}`")
        data.save(state, sent.assign(**read_file(inbox, day, list(sent.index))[INPUTS]).reset_index())
        return [], [f"NOTE {day} is corrected in the log; its order list stays as it was sent"]

    sales = data.history(state)
    newest, sales = sales.index[-1], sales[sales.index < day]
    problems, model, rows = [], None, pd.DataFrame(None, index=sales.columns, columns=INPUTS)
    try:
        rows = read_file(inbox, day, list(sales.columns))
        sales.loc[day] = rows.sold
    except Refused as why:
        problems.append(str(why))
    try:
        model = models.current(state)
    except Refused as why:
        problems.append(str(why))
    if problems and day in set(known):
        raise Refused(f"{'; '.join(problems)}. The log and the order list of {day} stay as they were")

    if problems:
        level, ordered = None, np.ceil(sales.tail(rule.THUMB["window"]).mean())
        version = "FALLBACK: one average day"
    else:
        level = rule.levels(sales.to_numpy(), model["window"], model["cover"])[-1].astype(int)
        ordered = np.maximum(level - rows.stock - rows.on_order, 0)
        version = f"version {model['version']}"
    rows = rows.assign(day=day, level=level, ordered=ordered.astype(int), version=version,
                       written=datetime.now().isoformat(timespec="seconds")).reset_index()
    (state / "orders").mkdir(exist_ok=True)
    listed = rows[["day", "product", "ordered", "stock", "on_order", "level", "version"]]
    listed.to_csv(state / "orders" / f"{day}.csv", index=False)
    data.save(state, rows)
    if problems:
        return problems, []
    logged = data.log(state)
    messages = watch.alarms(logged[logged.day <= day], sales, pd.Series(model["average"]))
    if newest < model["seen_to"]:
        messages.append(f"NOTE the log stopped on {newest}, but version {model['version']} was made with sales up to "
                        f"{model['seen_to']}: put back the last copy of {state / 'shop.db'}")
    return [], messages


def replay(folder: Path, last: str) -> None:
    """Play the real sales from the opening to `last` in a folder emptied first, with a model trained there. Stock and
    deliveries are simulated: shelves empty on the first evening, every order complete on the third trading day."""
    if folder.exists():
        shutil.rmtree(folder)
    print(models.train(folder))
    sales = data.table(data.past_sales())
    stock, ordered = [], []
    for day in sales.index[(sales.index >= data.OPENING) & (sales.index <= last)]:
        tonight = pd.DataFrame({"day": day, "product": sales.columns, "sold": sales.loc[day].to_numpy()})
        delivery = ordered[-rule.LEAD] if len(ordered) >= rule.LEAD else 0
        tonight["stock"] = stock[-1] + delivery - tonight.sold if stock else 0
        tonight["on_order"] = np.sum(ordered[1 - rule.LEAD:], axis=0, dtype=int)
        tonight.to_csv(folder / "inbox" / f"{day}.csv", index=False)
        problems, messages = run(folder, day)
        for message in problems + messages:
            print(day, message)
        stock.append(tonight.stock.to_numpy())
        ordered.append(pd.read_csv(folder / "orders" / f"{day}.csv").ordered.to_numpy())
    print(f"{len(stock)} evenings in {folder}; cost at the end of the days since the first delivery: "
          f"{rule.cost(np.array(stock)[rule.LEAD:]).sum():,.0f}")
