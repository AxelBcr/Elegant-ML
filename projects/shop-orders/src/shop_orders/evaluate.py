"""The scores behind the choice, written to results/. Every candidate is judged on the same evenings and products."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import data, models, rule, watch

RESULTS = Path(__file__).resolve().parents[2] / "results"
VALIDATION = "2010-09"  # first month scored
ADDED = {"rule of thumb at 8 days (added after the test)": {"window": 20, "cover": 8.0}}  # a tester's question
# heavier candidate: boosted trees for the 95 percent level of the sales to cover; (depth, leaf, rate, rounds, calendar)
TREES = {f"trees, depth {depth}{', calendar' * calendar}, leaf {leaf}": (depth, leaf, rate, rounds, calendar)
         for depth, leaf, rate, rounds in [(3, 100, 0.05, 200), (6, 50, 0.05, 200), (3, 200, 0.03, 150)]
         for calendar in (False, True)}


def simple_levels(values: np.ndarray, start: int, stop: int, tuned: dict | None = None) -> np.ndarray:
    """Levels of the evenings start to stop - 1, tuned on the rows before start unless the settings are given."""
    tuned = tuned or rule.tune(values[:start])
    return rule.levels(values[start + 1 - tuned["window"]:stop], **tuned)


def tree_levels(sales: pd.DataFrame, start: int, stop: int, setting: tuple) -> np.ndarray:
    """The same from the trees, which predict the sales to cover as a multiple of the product's 60-day average."""
    depth, leaf, rate, rounds, calendar = setting
    when, average = pd.to_datetime(sales.index), {window: sales.rolling(window).mean() for window in (1, 5, 10, 20, 60)}
    scale = average[60] + 1
    labels = np.broadcast_arrays(np.arange(sales.shape[1]), when.day_of_week.to_numpy()[:, None],
                                 when.day_of_year.to_numpy()[:, None])[:2 + calendar]
    inputs = np.stack([*(average[window] / scale for window in (1, 5, 10, 20)), np.log(scale),
                       (sales == 0).rolling(20).mean(), *labels], axis=-1)
    scale = scale.to_numpy()
    fit = slice(max(rule.WINDOWS) - 1, start - rule.LEAD)
    trees = HistGradientBoostingRegressor(
        loss="quantile", quantile=rule.SHORT / (rule.SHORT + rule.HOLD), max_depth=depth, min_samples_leaf=leaf,
        learning_rate=rate, max_iter=rounds, categorical_features=[6], early_stopping=False, random_state=0)
    target = rule.need(sales.to_numpy())[fit.start:fit.stop] / scale[fit]
    trees.fit(inputs[fit].reshape(-1, inputs.shape[-1]), target.ravel(), sample_weight=scale[fit].ravel())
    asked = trees.predict(inputs[start:stop].reshape(-1, inputs.shape[-1])).reshape(-1, sales.shape[1])
    return np.ceil(np.maximum(asked, 0) * scale[start:stop])


def compare(cost: dict[str, np.ndarray]) -> pd.DataFrame:
    """Total cost, and the difference to the simple rule with its 90 percent interval: products, and blocks of 20
    consecutive evenings, are drawn again together 2,000 times."""
    evenings, products = cost["simple rule"].shape
    draw, rows = np.random.default_rng(0), []
    blocks = draw.integers(0, evenings - 19, (2000, -(-evenings // 20)))
    chosen = draw.integers(0, products, (2000, products))
    for name, each in cost.items():
        gap = each - cost["simple rule"]
        drawn = [gap[(b[:, None] + np.arange(20)).ravel()[:evenings]].sum(axis=0)[c].sum()
                 for b, c in zip(blocks, chosen)]
        low, high = np.quantile(drawn, [0.05, 0.95])
        rows.append([name, each.size, each.sum(), gap.sum(), low, high])
    return pd.DataFrame(rows, columns=["candidate", "rows", "cost", "minus_simple_rule", "low", "high"]).round(0)


def split(cost: dict[str, np.ndarray], labels: pd.Series | pd.Index, axis: int) -> pd.DataFrame:
    """Rows and costs by group of evenings (axis 0) or of products (axis 1)."""
    table = pd.DataFrame({name: each.sum(axis=1 - axis) for name, each in cost.items()})
    table.insert(0, "rows", cost["simple rule"].shape[1 - axis])
    return table.groupby(labels, observed=True).sum().reset_index()


def write(table: pd.DataFrame, name: str) -> None:
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(f"\n{name}\n{table.to_string(index=False)}")


def validation() -> None:
    sales = data.table(data.past_sales())
    sales = sales[sales.index < data.OPENING]
    values, months = sales.to_numpy(), sales.index.str[:7].rename("month")
    starts = [months.get_loc(month).start for month in months.unique() if month >= VALIDATION]
    first, last = starts[0], len(sales) - rule.LEAD
    spans = list(zip(starts, starts[1:] + [last]))
    once = rule.tune(values[:first])
    level = {"rule of thumb": simple_levels(values, first, last, rule.THUMB),
             "simple rule": np.vstack([simple_levels(values, *span) for span in spans]),
             "simple rule, tuned once": simple_levels(values, first, last, once)}
    ageing = list(level)
    for name, setting in TREES.items():
        level[name] = np.vstack([tree_levels(sales, *span, setting) for span in spans])
    level |= {name: simple_levels(values, first, last, fixed) for name, fixed in ADDED.items()}
    cost = {name: rule.costs(each, values[first:]) for name, each in level.items()}
    write(compare(cost), "validation")
    write(split({name: cost[name] for name in ageing}, months[first:last], 0), "ageing")
    write(past_alarms(sales, first, once), "alarms_on_past")


def past_alarms(sales: pd.DataFrame, first: int, once: dict) -> pd.DataFrame:
    """The alarms on past windows, one every 10 evenings, as lived with a rule made before the first of them; then the
    same windows with sales times 1.5, outcomes shuffled, and product codes swapped from the first evening on."""
    values, average = sales.to_numpy(), sales.iloc[:first].mean()
    level = simple_levels(values, first, len(sales) - rule.LEAD, once)
    need, position = rule.need(values[first:]).astype(float), rule.positions(level, values[first:])
    rows, draw, swap = [], np.random.default_rng(0), np.random.default_rng(1)
    for start in range(0, len(level) - watch.WINDOW + 1, 10):
        at, day = slice(start, start + watch.WINDOW), first + start
        recent, shuffled = sales.iloc[day:day + watch.WINDOW], draw.permutation(need[at].ravel())
        caught = 0
        for _ in range(10):
            mixed = np.vstack([values[:day], values[day:, swap.permutation(values.shape[1])]])
            swapped = simple_levels(mixed, day, day + watch.WINDOW, once)
            caught += watch.ranking(swapped, rule.need(mixed[day:])[:watch.WINDOW]) < watch.RANKING
        rows.append({
            "from": recent.index[0], "to": recent.index[-1], "sold_ratio": recent.mean().sum() / average.sum(),
            "products_over_3": (recent.mean() / average > watch.JUMP).sum(),
            "ranking": watch.ranking(level[at], need[at]), "short": (position[at] < need[at]).mean(),
            "alarms": len(watch.sold_alarm(recent, average)
                          + watch.outcome_alarms(level[at], position[at], need[at])),
            "sold_x1.5_alarm": len(watch.sold_alarm(recent * 1.5, average)),
            "shuffled_alarm": watch.ranking(level[at], shuffled) < watch.RANKING,
            "swaps_caught_of_10": caught})
    return pd.DataFrame(rows).round(3)


def test() -> None:
    sales = data.table(data.past_sales())
    values, opening, last = sales.to_numpy(), int((sales.index < data.OPENING).sum()), len(sales) - rule.LEAD
    scores = pd.read_csv(RESULTS / "validation.csv").set_index("candidate").cost
    trees = scores[list(TREES)].idxmin()
    fixed = {"rule of thumb": rule.THUMB, "simple rule": models.candidate(sales.iloc[:opening])[0], **ADDED}
    level = {name: simple_levels(values, opening, last, each) for name, each in fixed.items()}
    level[trees] = tree_levels(sales, opening, last, TREES[trees])
    cost = {name: rule.costs(each, values[opening:]) for name, each in level.items()}
    write(compare(cost), "test")
    write(split(cost, sales.index[opening:last].str[:7].rename("month"), 0), "test_by_month")
    size = sales.iloc[:opening].mean().rank(ascending=False).to_numpy()
    groups = pd.cut(size, [0, 10, 30, 50], labels=["10 best sellers", "next 20", "last 20"])
    write(split(cost, pd.Series(groups, name="products"), 1), "test_by_seller")
