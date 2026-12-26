"""The rule: keep `cover` average days of sales in stock or on order, an average day measured over `window` days."""

import numpy as np

LEAD = 3  # an evening's order is on the shelf in the morning of the third trading day after it
HOLD, SHORT = 1, 19  # cost per unit left, and per unit short, at the end of each day
WINDOWS = (5, 10, 20, 40, 60)
COVERS = np.arange(3, 12.25, 0.25)
THUMB = {"window": 20, "cover": 4.0}  # rule of thumb: four times last month's average day


def levels(sales: np.ndarray, window: int, cover: float) -> np.ndarray:
    """Units to have in stock or on order each evening, from the evening that closes the first full window on."""
    total = np.cumsum(np.vstack([np.zeros_like(sales[:1]), sales]), axis=0)
    return np.ceil(cover * (total[window:] - total[:-window]) / window)


def positions(level: np.ndarray, sales: np.ndarray) -> np.ndarray:
    """Stock plus units on the way after each evening's order, which fills up to the level; a position already above
    it sells down. `level` starts on the same evening as `sales`; the first evening starts from empty shelves."""
    position = level.copy()
    for t in range(1, len(level)):
        position[t] = np.maximum(position[t - 1] - sales[t], level[t])
    return position


def costs(level: np.ndarray, sales: np.ndarray) -> np.ndarray:
    """Cost of each evening's order, on the stock at the end of the day it arrives. `sales` has LEAD more rows."""
    return cost(positions(level, sales) - need(sales))


def cost(stock: np.ndarray) -> np.ndarray:
    """Cost of a stock at the end of a day; negative stock is units owed."""
    return np.where(stock > 0, HOLD * stock, -SHORT * stock)


def need(sales: np.ndarray) -> np.ndarray:
    """Units sold between each evening and the end of the day its order arrives."""
    return sum(sales[day:len(sales) - LEAD + day] for day in range(1, LEAD + 1))


def tune(sales: np.ndarray) -> dict:
    """The window and cover with the lowest total cost on these past sales, every pair on the same evenings."""
    first = max(WINDOWS) - 1
    total = {(w, float(c)): costs(levels(sales[first + 1 - w:-LEAD], w, c), sales[first:]).sum()
             for w in WINDOWS for c in COVERS}
    window, cover = min(total, key=total.get)
    return {"window": window, "cover": cover}
