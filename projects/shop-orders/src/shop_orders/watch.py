"""The alarms. Every threshold comes from `results/alarms_on_past.csv`, windows before the opening."""

import numpy as np
import pandas as pd

from . import rule

WINDOW = 20  # evenings pooled: 1,000 lines
SOLD = (0.6, 1.3)  # total sales against the training average
JUMP, JUMPS = 3, 5  # or this many products each selling this many times their training average
GAP = 0.1  # units missing from the stock books, as a share of an average day
RANKING = 0.15  # rank correlation between levels and the sales they had to cover
SHORT = 0.12  # share of orders that fell short


def sold_alarm(recent: pd.DataFrame, average: pd.Series) -> list[str]:
    """The window's sales against the training average, in total and product by product."""
    total, each = recent.mean().sum() / average.sum(), recent.mean() / average
    if SOLD[0] <= total <= SOLD[1] and (each > JUMP).sum() < JUMPS:
        return []
    names = ", ".join(f"{code} (x{ratio:.1f})" for code, ratio in each.nlargest(3).items())
    return [f"LOOK sold: {total:.2f} times the training average over {len(recent)} evenings; highest: {names}"]


def books_alarms(logged: dict[str, np.ndarray], average: pd.Series) -> list[str]:
    """Tonight's stock and units on order against last evening's, the deliveries due and the units sold."""
    stock, sold, on_order, ordered = (logged[name] for name in ("stock", "sold", "on_order", "ordered"))
    if len(stock) <= rule.LEAD or np.isnan(stock[-2]).any():
        return ["NOTE stock not checked tonight: the log lacks last evening's stock or the orders of 3 evenings ago"]
    due = stock[-2] + ordered[-1 - rule.LEAD] - sold[-1]
    gaps = {"stock or sold": stock[-1] - due, "on_order": on_order[-1] - ordered[-rule.LEAD:-1].sum(axis=0)}
    return [f"LOOK {name}: {np.nansum(abs(gap)):.0f} units differ from last evening's stock, orders and deliveries"
            for name, gap in gaps.items() if np.nansum(abs(gap)) > GAP * average.sum()]


def ranking(level: np.ndarray, need: np.ndarray) -> float:
    """Spearman correlation: near 0 when outcomes no longer belong to their product and day."""
    return pd.Series(level.ravel()).corr(pd.Series(need.ravel()), method="spearman")


def outcome_alarms(level: np.ndarray, position: np.ndarray, need: np.ndarray) -> list[str]:
    known = ~np.isnan(level + need)
    rank, short = ranking(level, need), (position < need)[known].mean()
    found = [f"ACT outcome: ranking {rank:.2f}, alarm under {RANKING}"] if not rank >= RANKING else []
    return found + ([f"ACT outcome: {short:.0%} of orders fell short, alarm over {SHORT:.0%}"] if short > SHORT else [])


def alarms(evenings: pd.DataFrame, sales: pd.DataFrame, average: pd.Series) -> list[str]:
    """Everything to say tonight, from the evenings logged so far, tonight's included."""
    logged = {name: evenings.pivot(index="day", columns="product", values=name)[sales.columns].to_numpy(float)
              for name in ("sold", "stock", "on_order", "level", "ordered")}
    found = sold_alarm(sales.tail(WINDOW), average) + books_alarms(logged, average)
    if len(logged["sold"]) >= WINDOW + rule.LEAD:
        position = logged["stock"] + logged["on_order"] + logged["ordered"]
        judged = slice(-WINDOW - rule.LEAD, -rule.LEAD)
        found += outcome_alarms(logged["level"][judged], position[judged], rule.need(logged["sold"])[-WINDOW:])
    return found
