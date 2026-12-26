"""The scores behind the choice, written to results/. Every candidate is judged on the same evenings and products."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import data, models, rule, watch

RESULTS = Path(__file__).resolve().parents[2] / "results"
VALIDATION = "2010-09"  # first month scored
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
    when = pd.to_datetime(sales.index)
    average = {window: sales.rolling(window).mean() for window in (1, 5, 10, 20, 60)}
    scale = average[60] + 1
    columns = [average[window] / scale for window in (1, 5, 10, 20)] + [np.log(scale), (sales == 0).rolling(20).mean()]
    by_day = [when.day_of_week] + [when.day_of_year] * calendar
    columns += [np.tile(np.arange(sales.shape[1]), (len(sales), 1))]
    columns += [np.repeat(np.asarray(day)[:, None], sales.shape[1], axis=1) for day in by_day]
    inputs, scale = np.stack([np.asarray(column, float) for column in columns], axis=-1), scale.to_numpy()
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


def by_month(cost: dict[str, np.ndarray], days: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({name: each.sum(axis=1) for name, each in cost.items()}, days).groupby(lambda day: day[:7]).sum()


def write(table: pd.DataFrame, name: str, index: bool = False) -> None:
    table.to_csv(RESULTS / f"{name}.csv", index=index, float_format="%.10g", lineterminator="\n")
    print(f"\n{name}\n{table.to_string(index=index)}")


def load() -> tuple[pd.DataFrame, int]:
    data.check_raw()
    sales = data.table(data.past_sales())
    return sales, int((sales.index < data.OPENING).sum())


def validation() -> None:
    sales, opening = load()
    sales = sales.iloc[:opening]
    values, days = sales.to_numpy(), sales.index
    months = sorted({day[:7] for day in days if day >= VALIDATION})
    starts = [int((days < month).sum()) for month in months] + [opening - rule.LEAD]
    first, last = starts[0], starts[-1]
    monthly = lambda levels: np.vstack([levels(*span) for span in zip(starts, starts[1:])])
    once = rule.tune(values[:first])
    level = {"rule of thumb": simple_levels(values, first, last, rule.THUMB),
             "simple rule": monthly(lambda *span: simple_levels(values, *span)),
             "simple rule, tuned once": simple_levels(values, first, last, once)}
    for name, setting in TREES.items():
        level[name] = monthly(lambda *span: tree_levels(sales, *span, setting))
    cost = {name: rule.costs(each, values[first:]) for name, each in level.items()}
    write(compare(cost), "validation")
    write(by_month({name: cost[name] for name in list(cost)[:3]}, days[first:last]), "ageing", index=True)
    write(past_alarms(sales, first, level["simple rule, tuned once"]), "alarms_on_past")


def past_alarms(sales: pd.DataFrame, first: int, level: np.ndarray) -> pd.DataFrame:
    """The alarms on past windows, one every 10 evenings, as lived with a rule made before the first of them; then the
    same windows with sales times 1.5, and with outcomes shuffled."""
    average, later = sales.iloc[:first].mean(), sales.iloc[first:]
    need, position = rule.need(later.to_numpy()).astype(float), rule.positions(level, later.to_numpy())
    rows, draw = [], np.random.default_rng(0)
    for start in range(0, len(level) - watch.WINDOW + 1, 10):
        at = slice(start, start + watch.WINDOW)
        recent, shuffled = later.iloc[at], draw.permutation(need[at].ravel()).reshape(need[at].shape)
        rows.append({
            "from": recent.index[0], "to": recent.index[-1], "sold_ratio": recent.mean().sum() / average.sum(),
            "products_over_3": (recent.mean() / average > watch.JUMP).sum(),
            "ranking": watch.ranking(level[at], need[at]), "short": (position[at] < need[at]).mean(),
            "alarms": len(watch.sold_alarm(recent, average) + watch.outcome_alarms(level[at], position[at], need[at])),
            "sold_x1.5_alarm": len(watch.sold_alarm(recent * 1.5, average)),
            "shuffled_ranking": watch.ranking(level[at], shuffled),
            "shuffled_alarm": len(watch.outcome_alarms(level[at], position[at], shuffled)) > 0})
    return pd.DataFrame(rows).round(3)


def test() -> None:
    sales, opening = load()
    values, last = sales.to_numpy(), len(sales) - rule.LEAD
    scores = pd.read_csv(RESULTS / "validation.csv").set_index("candidate").cost
    trees = scores[list(TREES)].idxmin()
    level = {"rule of thumb": simple_levels(values, opening, last, rule.THUMB),
             "simple rule": simple_levels(values, opening, last, models.candidate(sales.iloc[:opening])[0]),
             trees: tree_levels(sales, opening, last, TREES[trees])}
    cost = {name: rule.costs(each, values[opening:]) for name, each in level.items()}
    write(compare(cost), "test")
    write(by_month(cost, sales.index[opening:last]), "test_by_month", index=True)
    size = sales.iloc[:opening].mean().rank(ascending=False)
    groups = pd.cut(size, [0, 10, 30, 50], labels=["10 best sellers", "next 20", "last 20"])
    segments = pd.DataFrame({name: each.sum(axis=0) for name, each in cost.items()}, sales.columns).groupby(
        groups, observed=True).sum()
    segments.insert(0, "rows", groups.value_counts() * (last - opening))
    write(segments.rename_axis("products").reset_index(), "test_by_seller")
