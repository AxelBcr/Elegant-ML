"""Everything the report and the page show, computed on the validation evenings and written to report/data.json.

    uv run python report/data.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from shop_orders import data, evaluate, rule

HERE = Path(__file__).parent
WINDOW, SEED = 40, 0
DAYS = np.arange(1, 20.25, 0.25)
PRICES = [1, 2, 3, 4, 5, 7, 9, 12, 15, 19, 25, 30, 40, 50, 75, 99]  # units left over that one missing unit is worth


def average(sales: np.ndarray, window: int, first: int, last: int) -> np.ndarray:
    """Average day of each product over the last `window` trading days, for the evenings first to last - 1."""
    return pd.DataFrame(sales).rolling(window).mean().to_numpy()[first:last]


def end_stock(level: np.ndarray, sales: np.ndarray, need: np.ndarray) -> np.ndarray:
    return rule.positions(np.ceil(level), sales) - need


def cheapest(base: np.ndarray, sales: np.ndarray, need: np.ndarray) -> tuple[float, np.ndarray]:
    """The number of days with the lowest total cost at the shop's prices, and its cost per evening and product."""
    tried = [rule.cost(end_stock(days * base, sales, need)) for days in DAYS]
    best = int(np.argmin([each.sum() for each in tried]))
    return float(DAYS[best]), tried[best]


def interval(gap: np.ndarray) -> list[float]:
    """90 percent interval of a total: products, and blocks of 20 evenings, drawn again together (as in BAR.md)."""
    table = evaluate.compare({"simple rule": np.zeros_like(gap), "gap": gap})
    return table.loc[1, ["low", "high"]].tolist()


def main() -> None:
    table = data.table(data.past_sales())
    table = table[table.index < data.OPENING]
    values, days = table.to_numpy(), table.index
    first, last = int((days < evaluate.VALIDATION).sum()), len(days) - rule.LEAD
    sales, need, base = values[first:], rule.need(values[first:]), average(values, WINDOW, first, last)

    left, short, weighted, squares = [], [], [], []
    for each in DAYS:
        end = end_stock(each * base, sales, need)
        left.append(int(np.maximum(end, 0).sum()))
        short.append(int(np.maximum(-end, 0).sum()))
        weighted.append(round(float((base * (end < 0)).sum() / base.sum()), 4))
        squares.append((end < 0).sum(axis=1).tolist())
    theorem = [[price, float(DAYS[k]), round(1 / (1 + price), 4), weighted[k]] for price in PRICES
               for k in [int(np.argmin(np.array(left) + price * np.array(short)))]]

    # Each piece of the rule taken out, the days tuned again each time; the last line takes out nothing that matters.
    draw = np.random.default_rng(SEED)
    held, ours = cheapest(base, sales, need)
    since = pd.DataFrame(values).expanding().mean().to_numpy()[first:last]
    pieces = {
        "the price (4 days, by habit)": rule.cost(end_stock(4 * base, sales, need)),
        "an average per product": cheapest(np.repeat(base.mean(axis=1, keepdims=True), 50, 1), sales, need)[1],
        "the last 40 days (all the past)": cheapest(since, sales, need)[1],
        "nothing (levels shaken by 5 %)": cheapest(base * draw.normal(1, 0.05, base.shape), sales, need)[1],
    }
    pieces = [{"without": name, "extra": float((cost - ours).sum()), "interval": interval(cost - ours)}
              for name, cost in pieces.items()]

    # Where it breaks: deliveries that take longer than the three days the rule was tuned for.
    delays = []
    for delay in range(1, 9):
        late = sum(values[first + k:last - 8 + rule.LEAD + k] for k in range(1, delay + 1))
        rows = slice(0, len(late))
        costs = [rule.cost(end_stock(each * base[rows], sales[rows], late)).sum() for each in DAYS]
        delays.append({"delay": delay, "tuned_for_3": float(costs[DAYS.tolist().index(held)]),
                       "tuned_again": float(min(costs)), "days": float(DAYS[int(np.argmin(costs))])})

    shown = sorted(draw.choice(values.shape[1], 9, replace=False).tolist())
    result = {
        "evenings": [days[first], days[last - 1]], "count": last - first, "products": values.shape[1],
        "days": DAYS.tolist(), "prices": PRICES, "left": left, "short": short, "weighted": weighted,
        "squares": squares, "theorem": theorem, "held": held, "cost": float(ours.sum()),
        "pieces": pieces, "delays": delays, "seed": SEED,
        "sample": [{"product": table.columns[k], "sold": values[first - WINDOW:last, k].tolist()} for k in shown],
        "validation": pd.read_csv(evaluate.RESULTS / "validation.csv").to_dict("records"),
        "test": pd.read_csv(evaluate.RESULTS / "test.csv").to_dict("records"),
    }
    (HERE / "data.json").write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8", newline="\n")
    print(f"held {held} days, cost {ours.sum():,.0f}")
    for price, best, share, seen in theorem:
        print(f"price {price:>3}: hold {best:>5} days, theory {share:.3f}, seen {seen:.3f}")
    for piece in pieces:
        print(piece)
    for delay in delays:
        print(delay)


if __name__ == "__main__":
    main()
