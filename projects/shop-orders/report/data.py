"""Everything the report and the page show, computed on the evenings that set the rule and written to report/data.json.

    uv run python report/data.py
"""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shop_orders import data, evaluate, rule

HERE = Path(__file__).parent
WINDOW, SEED = 40, 0
DAYS = np.arange(0.5, 45.25, 0.25)
DELAYS = range(1, 9)  # days a delivery takes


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
    values, first, last = table.to_numpy(), max(rule.WINDOWS) - 1, len(table) - max(DELAYS)
    sales, base = values[first:last], table.rolling(WINDOW).mean().to_numpy()[first:last]
    needs = {delay: sum(values[first + day:last + day] for day in range(1, delay + 1)) for delay in DELAYS}

    delays = []
    for delay, need in needs.items():
        ends = [end_stock(days * base, sales, need) for days in DAYS]
        delays.append({
            "left": [int(np.maximum(end, 0).sum()) for end in ends],
            "short": [int(np.maximum(-end, 0).sum()) for end in ends],
            "chance": [round(float((base * (end < 0)).sum() / base.sum()), 4) for end in ends],
        })

    # Each piece of the rule taken out, the days tuned again each time; the last one is a change that should not matter.
    draw, need = np.random.default_rng(SEED), needs[rule.LEAD]
    held, ours = cheapest(base, sales, need)
    pieces = {
        "the price: 4 days held": rule.cost(end_stock(4 * base, sales, need)),
        "each product's own average": cheapest(np.repeat(base.mean(axis=1, keepdims=True), 50, 1), sales, need)[1],
        "the last 40 days: all the past instead": cheapest(table.expanding().mean().to_numpy()[first:last], sales, need)[1],
        "chance alone: orders shaken by 5 %": cheapest(base * draw.normal(1, 0.05, base.shape), sales, need)[1],
    }
    shown = sorted(draw.choice(values.shape[1], 6, replace=False).tolist())
    result = {
        "count": last - first, "products": values.shape[1],
        "days": DAYS.tolist(), "delays": delays, "held": held, "cost": float(ours.sum()),
        "pieces": [{"without": name, "extra": float((cost - ours).sum()), "interval": interval(cost - ours)}
                   for name, cost in pieces.items()],
        "dates": table.index[first:last].tolist(), "missing": (end_stock(held * base, sales, need) < 0).sum(axis=1).tolist(),
        "warm": first, "sales": base64.b64encode(values.astype("<u2").tobytes()).decode(),
        "names": [json.loads((HERE / "names.json").read_text(encoding="utf-8"))[code] for code in table.columns],
        "sample": [{"product": table.columns[k], "sold": values[first - WINDOW + 1:last, k].tolist()} for k in shown],
        "test": pd.read_csv(evaluate.RESULTS / "test.csv").to_dict("records"),
    }
    (HERE / "data.json").write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8", newline="\n")
    print(f"held {held} days over {last - first} evenings, cost {ours.sum():,.0f}", *result["pieces"], sep="\n")


if __name__ == "__main__":
    main()
