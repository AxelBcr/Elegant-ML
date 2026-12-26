"""Section by section, what breaks must be noticed. Sales are invented here, so no download is needed."""

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shop_orders import data, evaluate, evening, models, rule, store, watch
from shop_orders.data import Refused

DAYS = [day.strftime("%Y-%m-%d") for day in pd.bdate_range("2010-08-02", "2011-12-09")]
CODES = [f"P{number:02}" for number in range(50)]
OPEN = DAYS.index(data.OPENING)


@pytest.fixture(scope="module")
def sales(tmp_path_factory):
    """Uneven sales, products of very different sizes, behind an accepted raw file."""
    draw = np.random.default_rng(1)
    units = draw.poisson(draw.gamma(1.0, np.geomspace(5, 200, 50), (len(DAYS), 50)))
    table = pd.DataFrame(units, pd.Index(DAYS, name="day"), pd.Index(CODES, name="product"))
    raw = tmp_path_factory.mktemp("data") / "raw.zip"
    raw.write_bytes(b"as published")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data, "RAW", raw)
        patch.setattr(data, "RAW_SHA256", data.sha256(raw))
        patch.setattr(data, "past_sales", lambda: table.stack().rename("sold").reset_index().astype(str))
        yield table


@pytest.fixture(scope="module")
def fifty_evenings(sales, tmp_path_factory):
    state = tmp_path_factory.mktemp("shop")
    models.train(state)
    evening.replay(state, DAYS[OPEN + 49])
    return state


@pytest.fixture
def shop(fifty_evenings, tmp_path):
    """A shop of its own for each test, version 1 in use and 50 evenings behind it."""
    return Path(shutil.copytree(fifty_evenings, tmp_path / "state"))


def tonight(shop, change=None) -> tuple[list[str], list[str]]:
    """Run the last evening again, its file first altered by `change`."""
    path = shop / "inbox" / f"{DAYS[OPEN + 49]}.csv"
    rows = pd.read_csv(path)
    (change(rows) if change else rows).to_csv(path, index=False)
    return evening.run(shop, path.stem)


def orders(shop) -> pd.DataFrame:
    return pd.read_csv(shop / "orders" / f"{DAYS[OPEN + 49]}.csv").set_index("product")


def test_level_is_cover_times_the_average_of_the_last_window():
    sold = np.array([[90, 1], [10, 2], [20, 3], [33, 4]])
    assert rule.levels(sold, window=2, cover=3).tolist() == [[150, 5], [45, 8], [80, 11]]


def test_costs_are_those_of_a_shop_run_day_by_day(sales):
    sold = sales.to_numpy()[:80, :5]
    level = rule.levels(sold[:-rule.LEAD], 10, 6.0)
    stock, ordered, total = np.zeros(5), [], 0
    for night, day in enumerate(sold[9:]):
        stock += ordered[night - 3] if night >= 3 else 0
        stock -= day if night else 0
        total += sum(units if units > 0 else -19 * units for units in stock) if night >= 3 else 0
        if night < len(level):
            ordered.append(np.maximum(level[night] - stock - sum(ordered[-2:]), 0))
    assert rule.costs(level, sold[9:]).sum() == total


def test_tuning_finds_the_cover_that_costs_nothing():
    assert rule.tune(np.full((120, 2), 10))["cover"] == rule.LEAD


def test_no_candidate_sees_the_days_to_come(sales):
    changed = sales.copy()
    changed.iloc[121:] = 7
    simple, changed_simple = (evaluate.simple_levels(each.to_numpy(), 120, 121) for each in (sales, changed))
    trees, changed_trees = (evaluate.tree_levels(each, 120, 121, (3, 200, 0.03, 20, True)) for each in (sales, changed))
    assert (simple == changed_simple).all() and (trees == changed_trees).all()


def test_cleaning_keeps_what_was_known_that_evening():
    lines = [("1", "a1 ", 5, "2011-01-03 09:00", 1.0, 7), ("2", "A1", 8, "2011-01-03 10:00", 1.0, 7),
             ("C3", "A1", -8, "2011-01-03 11:00", 1.0, 7), ("C4", "A1", -5, "2011-01-04 09:00", 1.0, 7),
             ("5", "A1", 3, "2011-01-04 09:00", 0.0, 7), ("6", "POST", 1, "2011-01-04 09:00", 9.0, 7)]
    raw = pd.DataFrame(lines, columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"])
    raw["InvoiceDate"] = pd.to_datetime(raw.InvoiceDate)
    assert data.clean(raw).to_dict() == {"A1": {"2011-01-03": 5}}


def test_one_changed_byte_stops_the_training(shop, monkeypatch, tmp_path):
    monkeypatch.setattr(data, "RAW", tmp_path / "raw.zip")
    data.RAW.write_bytes(b"as publisheD")
    with pytest.raises(Refused, match="has changed"):
        models.train(shop)


@pytest.mark.parametrize("column, change", [
    ("sold", lambda rows: rows.rename(columns={"sold": "units"})),
    ("sold", lambda rows: rows.assign(sold=-200)),
    ("stock", lambda rows: rows.assign(stock="many")),
    ("on_order", lambda rows: rows.assign(on_order=np.nan)),
    ("product", lambda rows: rows.replace({"product": {"P07": "P99"}})),
    ("product", lambda rows: rows.iloc[1:]),
    ("day", lambda rows: rows.assign(day="2011-06-01")),
])
def test_a_faulty_file_is_named_and_a_marked_fallback_is_written(shop, sales, column, change):
    problems, _ = tonight(shop, change)
    assert f"column {column}" in problems[0]
    assert orders(shop).version.str.startswith("FALLBACK").all()
    assert (orders(shop).ordered == np.ceil(sales.iloc[OPEN + 29:OPEN + 49].mean())).all()


def test_an_evening_by_hand(shop, sales):
    model = models.current(shop)
    tonight(shop, lambda rows: rows.assign(stock=100, on_order=7))
    average = sales.iloc[OPEN + 50 - model["window"]:OPEN + 50].mean()
    assert (orders(shop).ordered == np.maximum(np.ceil(model["cover"] * average) - 107, 0)).all()


def test_twice_the_same_evening_is_logged_once(shop):
    first = orders(shop)
    tonight(shop)
    with closing(store.connect(shop)) as db:
        assert len(store.evenings(db)) == 50 * 50
    assert orders(shop).equals(first)


def test_without_a_model_the_list_is_a_marked_fallback(shop):
    (shop / "models" / "current").unlink()
    problems, _ = tonight(shop)
    assert "no usable model" in problems[0] and orders(shop).version.str.startswith("FALLBACK").all()


def test_a_mistyped_evening_blocks_nothing(shop):
    assert evening.run(shop, "2012-01-01")[0]
    assert tonight(shop) == ([], [])


def test_the_replay_costs_what_the_evaluation_says(shop, sales, capsys):
    evening.replay(shop, DAYS[-1])
    tuned = {name: models.current(shop)[name] for name in rule.THUMB}
    values = sales.to_numpy()
    level = rule.levels(values[OPEN + 1 - tuned["window"]:-rule.LEAD], **tuned)
    assert f"{rule.costs(level, values[OPEN:]).sum():,.0f}" in capsys.readouterr().out


def test_the_way_back_gives_the_first_orders_again(shop):
    tonight(shop)
    first = orders(shop)
    other = {**models.current(shop), "version": 2, "cover": 11.0, "replaces": 1}
    (shop / "models" / "2.json").write_text(json.dumps(other))
    (shop / "models" / "current").write_text("2")
    tonight(shop)
    assert not orders(shop).ordered.equals(first.ordered)
    models.back(shop)
    tonight(shop)
    assert orders(shop).equals(first)


@pytest.mark.parametrize("break_it, message", [
    (lambda sold, draw: draw.permutation(sold.ravel()).reshape(sold.shape), "do not follow their own past"),
    (lambda sold, draw: np.where(np.arange(len(sold))[:, None] < len(sold) - 60, sold // 3, sold * 3), "cost over"),
])
def test_the_gate_keeps_the_model_in_use(shop, sales, monkeypatch, break_it, message):
    broken = pd.DataFrame(break_it(sales.to_numpy(), np.random.default_rng(0)), sales.index, sales.columns)
    monkeypatch.setattr(store, "history", lambda db: broken.iloc[:OPEN + 50])
    if message == "cost over":
        monkeypatch.setattr(rule, "tune", lambda sold: {"window": 60, "cover": 3.0})
    with pytest.raises(Refused, match=message):
        models.train(shop)
    assert models.current(shop)["version"] == 1


def test_a_damaged_log_or_too_few_evenings_keep_the_model_in_use(shop):
    with closing(sqlite3.connect(shop / "shop.db")) as db, db:
        db.execute("UPDATE evenings SET sold = 'x' WHERE day = ? AND product = 'P03'", [DAYS[OPEN + 5]])
    with pytest.raises(Refused, match="column sold: 'x' for product P03"):
        models.train(shop)
    with closing(sqlite3.connect(shop / "shop.db")) as db, db:
        db.execute("DELETE FROM evenings WHERE day > ?", [DAYS[OPEN + 4]])
    with pytest.raises(Refused, match="too few rows"):
        models.train(shop)
    assert models.current(shop)["version"] == 1


@pytest.mark.parametrize("column, name", [
    ("sold", "stock or sold"), ("stock", "stock or sold"), ("on_order", "on_order")])
def test_an_input_times_one_and_a_half_is_named(shop, column, name):
    assert tonight(shop)[1] == []
    _, alarms = tonight(shop, lambda rows: rows.assign(**{column: (rows[column] * 1.5).astype(int)}))
    assert [alarm for alarm in alarms if alarm.startswith(f"LOOK {name}:")]


def test_a_rise_of_all_sales_is_named(sales):
    window, average = sales.iloc[OPEN:OPEN + 20], sales.iloc[:OPEN].mean()
    assert watch.sold_alarm(window, average) == []
    assert "LOOK sold" in watch.sold_alarm(window * 1.5, average)[0]


def test_shuffled_outcomes_raise_the_outcome_alarm(shop):
    with closing(store.connect(shop)) as db:
        logged = store.evenings(db).tail(23 * 50)
    level, sold = (logged.pivot(index="day", columns="product", values=name).to_numpy(float)
                   for name in ("level", "sold"))
    need = rule.need(sold)
    assert watch.outcome_alarms(level[:20], level[:20], need) == []
    shuffled = np.random.default_rng(0).permutation(need.ravel()).reshape(need.shape)
    assert "ranking" in watch.outcome_alarms(level[:20], level[:20], shuffled)[0]
