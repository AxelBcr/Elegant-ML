"""The figures of report.py, one function each. Every number comes from data.json."""

import json
from pathlib import Path

import look
import matplotlib.pyplot as plt
import numpy as np

data = json.loads(Path(__file__).with_name("data.json").read_text(encoding="utf-8"))
days = np.array(data["days"])
PRICE, DELAY = 19, 3  # the shop's: units left over that one missing unit is worth, days a delivery takes
PRICES = [1, 2, 3, 4, 5, 7, 9, 12, 15, 19, 25, 30, 40, 50, 75, 99]
look.style()


def cost(price: int, delay: int) -> np.ndarray:
    """Cost per evening for each number of days held, in units left over."""
    end = data["delays"][delay - 1]
    return (np.array(end["left"]) + price * np.array(end["short"])) / data["count"]


def rivals() -> None:
    names = {"rule of thumb": "4 days of the 20-day average, by habit", "trees": "boosted trees, a learned model",
             "rule of thumb at 8 days": "8 days of the 20-day average"}
    rows = {row["candidate"].split(" (")[0].split(",")[0]: row for row in data["test"]}
    ours = rows.pop("simple rule")
    fig, ax = look.figure(2.7)
    look.gaps(ax, [(names[name], *(row[key] / 1e6 for key in ("minus_simple_rule", "low", "high")))
                   for name, row in rows.items()])
    look.title(ax, "Cost above the rule, in millions of units",
               f"The rule costs {ours['cost'] / 1e6:.2f}. 90 % intervals. Left of zero: cheaper than it.")
    look.show(fig, "Cost above the rule: " + ", ".join(
        f"{names[name]} {row['minus_simple_rule'] / 1e6:+.2f} million" for name, row in rows.items()))


def sales() -> None:
    fig, axes = plt.subplots(3, 2, figsize=(4.8, 4.6), sharex=True)
    for ax, each in zip(axes.flat, data["sample"]):
        sold = np.array(each["sold"])
        ax.bar(np.arange(len(sold)), sold, width=1, color=look.LIGHT)
        ax.plot(np.arange(39, len(sold)), np.convolve(sold, np.ones(40) / 40, "valid"), color=look.OURS, lw=2)
        ax.set_ylim(0, np.quantile(sold, 0.985) * 1.15)
        ax.set_title(f"product {each['product']}", fontsize=9, color=look.SOFT, loc="left")
        ax.set_xticks([])
    fig.suptitle("Units sold per day; blue: average of the last 40", x=0.01, ha="left", fontsize=11, fontweight="bold")
    look.show(fig, "Daily sales of six products: spiky from day to day, slow in their 40-day average")


def idea() -> None:
    curve, asked = cost(PRICE, DELAY) / 1000, 100 / (1 + PRICE)
    chance, best = np.array(data["delays"][DELAY - 1]["chance"]) * 100, int(curve.argmin())
    fig, (top, low) = plt.subplots(2, 1, figsize=(4.8, 4.8), sharex=True, height_ratios=[3, 2])
    top.plot(days, curve, color=look.OURS, lw=2.5)
    top.plot(4, curve[days == 4], "o", color=look.SOFT, ms=8)
    top.annotate("4 days", (4, curve[days == 4][0]), (9, 5), textcoords="offset points", color=look.SOFT)
    top.annotate(f"{days[best]:g} days", (days[best], curve[best]), (0, -18), textcoords="offset points", ha="center",
                 color=look.OURS, fontweight="bold")
    top.set(xlim=(0.5, 20.5), ylim=(0, curve[best] * 2.8))
    look.title(top, "Cost per evening, in thousands of units")
    low.plot(days, chance, color=look.OURS, lw=2.5)
    low.axhline(asked, color=look.GIVEN, lw=2)
    low.annotate(f"the price allows 1 in {1 + PRICE}", (20, asked), (0, 6), textcoords="offset points", ha="right",
                 color=look.GIVEN, fontweight="bold")
    low.set(ylim=(0, 60), xlabel="days of stock held", xticks=[4, 8, 12, 16, 20])
    look.title(low, "Chance that a product runs out, in %")
    for ax, value in ((top, curve[best]), (low, chance[best])):
        ax.axvline(days[best], color=look.SOFT, lw=1, ls=(0, (4, 4)), zorder=0)
        ax.plot(days[best], value, "o", color=look.OURS, ms=8)
    look.show(fig, f"The cost is lowest at {days[best]:g} days of stock, where a product runs out {chance[best]:.1f} % of the "
                   f"time; the price allows {asked:.1f} %")


def everywhere() -> None:
    asked, seen = [], []
    for price in PRICES:
        for delay, end in enumerate(data["delays"], 1):
            asked.append(100 / (1 + price))
            seen.append(100 * end["chance"][int(cost(price, delay).argmin())])
    ticks = [1, 2, 5, 10, 20, 50]
    fig, ax = look.figure(3.8)
    ax.plot([0.8, 60], [0.8, 60], color=look.GIVEN, lw=2)
    ax.plot(asked, seen, "o", color=look.OURS, ms=6, alpha=0.45, mew=0)
    ax.set(xscale="log", yscale="log", xlabel="allowed by the price, in %")
    ax.set_xticks(ticks, ticks)
    ax.set_yticks(ticks, ticks)
    ax.minorticks_off()
    look.title(ax, "Chance of running out at the cheapest stock, in %",
               f"{len(seen)} shops: {len(PRICES)} prices, deliveries in 1 to {len(data['delays'])} days")
    ratio = np.array(seen) / np.array(asked)
    look.show(fig, f"In {len(seen)} simulated shops the chance of running out at the cheapest stock is {ratio.min():.2f} to "
                   f"{ratio.max():.2f} times the one the price allows")


def without() -> None:
    fig, ax = look.figure(3.3)
    look.gaps(ax, [(piece["without"], *(value / 1e6 for value in (piece["extra"], *piece["interval"])))
                   for piece in data["pieces"]], look.OURS)
    look.title(ax, "Cost added by taking a piece out, in millions",
               f"Whole rule: {data['cost'] / 1e6:.1f} on the {data['count']} evenings that set it. Grey: may be chance.")
    look.show(fig, "Cost added without each piece: " + ", ".join(
        f"{piece['without']} {piece['extra'] / 1e6:+.2f} million" for piece in data["pieces"]))


def breaks() -> None:
    x = np.arange(1, len(data["delays"]) + 1)
    curves = np.array([cost(PRICE, delay) for delay in x]) / 1000
    kept, best = curves[:, days == data["held"]].ravel(), curves.argmin(axis=1)
    again = curves.min(axis=1)
    fig, ax = look.figure(3.2)
    ax.plot(x, kept, "o-", color=look.OURS, lw=2.5)
    ax.plot(x, again, "o-", color=look.SOFT, lw=1.5)
    side = {"textcoords": "offset points", "ha": "right", "fontweight": "bold"}
    ax.annotate(f"still {data['held']:g} days", (x[-1], kept[-1]), (-12, -2), color=look.OURS, **side)
    ax.annotate(f"tuned again: {days[best[-1]]:g} days", (x[-1], again[-1]), (4, -34), color=look.SOFT, **side)
    ax.set(ylim=(0, kept[-1] * 1.06), xlabel="days a delivery takes")
    look.title(ax, "Cost per evening, in thousands of units")
    look.show(fig, f"With 8 days of stock kept, an evening costs {kept[2]:.0f} thousand at 3 days of delivery, {kept[5]:.0f} at "
                   f"6 and {kept[-1]:.0f} at 8; tuned again, {again[2]:.0f}, {again[5]:.0f} and {again[-1]:.0f}")


def missed() -> None:
    missing, dates = np.array(data["missing"]), data["dates"]
    starts = [i for i, day in enumerate(dates) if i and day[:7] != dates[i - 1][:7]][1::3]
    fig, ax = look.figure(2.4)
    ax.bar(np.arange(len(missing)), missing, width=1, color=look.BAD)
    ax.set_yticks([0, 5, 10])
    ax.set_xticks(starts, [np.datetime64(dates[i]).astype(object).strftime("%b %Y") for i in starts])
    look.title(ax, f"Products missing per evening, of {data['products']}")
    look.show(fig, f"On average {missing.mean():.1f} products are missing per evening, at worst {missing.max()}, on "
                   f"{dates[int(missing.argmax())]}")
