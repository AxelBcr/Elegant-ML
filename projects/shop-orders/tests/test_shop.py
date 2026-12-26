"""Section by section, what breaks must be noticed. Sales are invented here, so no download is needed."""

import json
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shop_orders import data, evaluate, evening, models, rule, watch
from shop_orders.data import Refused

DAYS = [day.strftime("%Y-%m-%d") for day in pd.bdate_range("2010-08-02", "2011-12-09")]
CODES = [f"P{number:02}" for number in range(50)]
OPEN = DAYS.index(data.OPENING)
LAST = DAYS[OPEN + 49]
PAST_SALES = data.past_sales


@pytest.fixture(scope="module")
def sales():
    """Uneven sales, products of very different sizes."""
    draw = np.random.default_rng(1)
    units = draw.poisson(draw.gamma(1.0, np.geomspace(5, 200, 50), (len(DAYS), 50)))
    table = pd.DataFrame(units, pd.Index(DAYS, name="day"), pd.Index(CODES, name="product"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data, "past_sales", lambda: table.stack().rename("sold").reset_index().astype(str))
        yield table


@pytest.fixture(scope="module")
def fifty_evenings(sales, tmp_path_factory):
    state = tmp_path_factory.mktemp("shop")
    evening.replay(state, LAST)
    return state


@pytest.fixture
def shop(fifty_evenings, tmp_path):
    """A shop of its own for each test, version 1 in use and 50 evenings behind it."""
    return Path(shutil.copytree(fifty_evenings, tmp_path / "state"))


def export(shop, day, change=lambda rows: rows) -> None:
    """Write the file of `day`: that of the last evening, altered by `change`."""
    rows = pd.read_csv(shop / "inbox" / f"{LAST}.csv").assign(day=day)
    change(rows).to_csv(shop / "inbox" / f"{day}.csv", index=False)


def tonight(shop, change=lambda rows: rows) -> tuple[list[str], list[str]]:
    """Live the last evening as if for the first time, its file altered by `change`."""
    data.forget(shop, LAST)
    export(shop, LAST, change)
    return evening.run(shop, LAST)


def orders(shop, day=LAST) -> pd.DataFrame:
    return pd.read_csv(shop / "orders" / f"{day}.csv").set_index("product")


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


def test_changed_data_files_are_refused(shop, monkeypatch, tmp_path):
    monkeypatch.setattr(data, "past_sales", PAST_SALES)
    for name in ("RAW", "SALES"):
        monkeypatch.setattr(data, name, tmp_path / name)
        (tmp_path / name).write_bytes(b"changed")
    for command in (lambda: models.train(shop), lambda: evening.run(shop, LAST)):
        with pytest.raises(Refused, match="has changed"):
            command()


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
    assert evening.run(shop, LAST) == ([], [])
    assert len(data.log(shop)) == 50 * 50 and orders(shop).equals(first)


@pytest.mark.parametrize("break_it", [Path.unlink, lambda model: model.write_text('{"version": 1}')])
def test_without_a_usable_model_the_list_is_a_marked_fallback(shop, break_it):
    break_it(shop / "models" / "1.json")
    problems, _ = tonight(shop)
    assert "no usable model" in problems[0] and orders(shop).version.str.startswith("FALLBACK").all()


@pytest.mark.parametrize("replace", [lambda path: None, Path.mkdir])
def test_a_rerun_without_a_readable_file_leaves_log_and_list_alone(shop, replace):
    before, listed, path = data.log(shop), orders(shop), shop / "inbox" / f"{LAST}.csv"
    path.unlink()
    replace(path)
    with pytest.raises(Refused, match="stay as they were"):
        evening.run(shop, LAST)
    assert data.log(shop).equals(before) and orders(shop).equals(listed)


def test_a_past_evening_is_corrected_and_its_list_kept(shop):
    day = DAYS[OPEN + 30]
    listed = orders(shop, day)
    export(shop, day, lambda rows: rows.assign(sold=5, stock=6, on_order=7))
    assert "corrected" in evening.run(shop, day)[1][0]
    logged = data.log(shop).set_index(["day", "product"]).loc[day].loc[listed.index]
    assert (logged[["sold", "stock", "on_order"]] == [5, 6, 7]).all(axis=None)
    assert orders(shop, day).equals(listed) and (logged.ordered == listed.ordered).all()


def test_a_wrong_day_is_refused_or_can_be_forgotten(shop):
    for day in ("2011-05-30", "2999-01-01"):
        with pytest.raises(Refused, match="check the date typed"):
            evening.run(shop, day)
    for day in ("2021-07-01", DAYS[OPEN + 50]):
        export(shop, day)
    evening.run(shop, "2021-07-01")
    with pytest.raises(Refused, match="shop forget 2021-07-01"):
        evening.run(shop, DAYS[OPEN + 50])
    data.forget(shop, "2021-07-01")
    assert evening.run(shop, DAYS[OPEN + 50])[0] == []


def test_what_cannot_be_checked_is_said(shop):
    with closing(data.connect(shop)) as db, db:
        db.execute("UPDATE evenings SET sold = NULL, stock = NULL, on_order = NULL WHERE day = ?", [DAYS[OPEN + 48]])
    assert "stock not checked" in tonight(shop)[1][0]
    record = json.loads((shop / "models" / "1.json").read_text())
    (shop / "models" / "1.json").write_text(json.dumps({**record, "seen_to": LAST}))
    (shop / "shop.db").unlink()
    assert "put back the last copy" in evening.run(shop, LAST)[1][-1]


def test_the_replay_starts_afresh_and_costs_what_the_evaluation_says(shop, sales, capsys):
    evening.run(shop, "2011-11-15")
    evening.replay(shop, DAYS[-1])
    tuned = {name: models.current(shop)[name] for name in rule.THUMB}
    values = sales.to_numpy()
    level = rule.levels(values[OPEN + 1 - tuned["window"]:-rule.LEAD], **tuned)
    assert f"{rule.costs(level, values[OPEN:]).sum():,.0f}" in capsys.readouterr().out


def test_the_way_back_gives_the_first_orders_again(shop):
    first = orders(shop)
    other = {**models.current(shop), "version": 2, "cover": 11.0, "replaces": 1}
    (shop / "models" / "2.json").write_text(json.dumps(other))
    (shop / "models" / "current").write_text("2")
    tonight(shop)
    assert not orders(shop).ordered.equals(first.ordered)
    models.back(shop)
    tonight(shop)
    assert orders(shop).equals(first)


def test_the_gate_keeps_the_model_in_use(shop, sales, monkeypatch):
    with monkeypatch.context() as patch, pytest.raises(Refused, match="cost over"):
        patch.setattr(rule, "tune", lambda sold: {"window": 60, "cover": 3.0})
        models.train(shop)
    shuffled = np.random.default_rng(0).permutation(sales.to_numpy().ravel()).reshape(sales.shape)
    monkeypatch.setattr(data, "history", lambda state: pd.DataFrame(shuffled, sales.index, sales.columns))
    with pytest.raises(Refused, match="do not follow their own past"):
        models.train(shop)
    assert models.current(shop)["version"] == 1


def test_a_damaged_log_or_too_few_evenings_keep_the_model_in_use(shop):
    with closing(data.connect(shop)) as db, db:
        db.execute("UPDATE evenings SET sold = 'x' WHERE day = ? AND product = 'P03'", [DAYS[OPEN + 5]])
    with pytest.raises(Refused, match="column sold: 'x' for product P03"):
        models.train(shop)
    with closing(data.connect(shop)) as db, db:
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
    logged = data.log(shop).tail(23 * 50)
    level, sold = (logged.pivot(index="day", columns="product", values=name).to_numpy(float)
                   for name in ("level", "sold"))
    need = rule.need(sold)
    assert watch.outcome_alarms(level[:20], level[:20], need) == []
    shuffled = np.random.default_rng(0).permutation(need.ravel()).reshape(need.shape)
    assert "ranking" in watch.outcome_alarms(level[:20], level[:20], shuffled)[0]
