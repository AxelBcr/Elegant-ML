"""The figures of report.py, one function each. Every number comes from data.json."""

import json
from pathlib import Path

import look
import matplotlib.pyplot as plt
import numpy as np

data = json.loads(Path(__file__).with_name("data.json").read_text(encoding="utf-8"))
days = np.array(data["days"])
look.style()


def rivals() -> None:
    names = {"rule of thumb": "4 days, by habit", "simple rule": "this rule"}
    rows = {names.get(row["candidate"], "boosted trees" if row["candidate"].startswith("trees") else "8 days, by hand"): row
            for row in data["test"]}
    ours = rows.pop("this rule")
    fig, ax = look.figure(2.6)
    look.gaps(ax, [(name, *(row[key] / 1e6 for key in ("minus_simple_rule", "low", "high"))) for name, row in rows.items()])
    look.title(ax, f"Extra cost over this rule, in millions (this rule: {ours['cost'] / 1e6:.2f})",
               "90 % interval, products and blocks of 20 evenings drawn again. Left of zero: cheaper than this rule.")
    look.show(fig, "Extra cost over the rule: " + ", ".join(
        f"{name} {row['minus_simple_rule'] / 1e6:+.2f} million" for name, row in rows.items()))


def sales() -> None:
    fig, axes = plt.subplots(3, 3, figsize=(9, 5), sharex=True)
    for ax, each in zip(axes.flat, data["sample"]):
        sold = np.array(each["sold"])
        ax.bar(np.arange(len(sold)), sold, width=1, color=look.LIGHT)
        ax.plot(np.arange(39, len(sold)), np.convolve(sold, np.ones(40) / 40, "valid"), color=look.OURS, lw=2)
        ax.set_ylim(0, np.quantile(sold, 0.985) * 1.15)
        ax.set_title(each["product"], fontsize=10, color=look.SOFT, loc="left")
        ax.set_xticks([])
    fig.suptitle(f"Units sold per day, 9 products of 50 drawn at random (seed {data['seed']}); in blue, the last 40 days",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    look.show(fig, "Daily sales of nine products: spiky from day to day, slow in their 40-day average")


def idea(price: int) -> None:
    cost = (np.array(data["left"]) + price * np.array(data["short"])) / data["count"] / 1000
    risk, asked, best = np.array(data["weighted"]) * 100, 100 / (1 + price), int(cost.argmin())
    fig, (top, low) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, height_ratios=[3, 2])
    top.plot(days, cost, color=look.OURS, lw=2.5)
    top.plot(4, cost[days == 4], "o", color=look.SOFT, ms=9)
    top.annotate("4 days, by habit", (4, cost[days == 4][0]), (10, 6), textcoords="offset points", color=look.SOFT)
    top.set_ylim(0, cost[best] * 2.8)
    look.title(top, "Cost per evening, in thousands")
    low.plot(days, risk, color=look.OURS, lw=2.5)
    low.axhline(asked, color=look.GIVEN, lw=1.5)
    low.annotate(f"the price asks for 1 in {1 + price}", (20, asked), (0, 6), textcoords="offset points", ha="right",
                 color=look.GIVEN, fontweight="bold")
    low.set(ylim=(0, 60), xlabel="days of stock held", xticks=[4, 8, 12, 16, 20])
    look.title(low, "Chance that a product runs out, in %")
    for ax, value in ((top, cost[best]), (low, risk[best])):
        ax.axvline(days[best], color=look.SOFT, lw=1, ls=(0, (4, 4)))
        ax.plot(days[best], value, "o", color=look.OURS, ms=9)
    look.show(fig, f"The cost is lowest at {days[best]} days of stock, where a product runs out {risk[best]:.1f} % of the "
                   f"time; the price asks for {asked:.1f} %")


def every_price() -> None:
    table, ticks = np.array(data["theorem"]), [1, 2, 5, 10, 20, 50]
    fig, ax = look.figure(4.2)
    ax.plot([0.8, 60], [0.8, 60], color=look.GIVEN, lw=1.5)
    ax.plot(table[:, 2] * 100, table[:, 3] * 100, "o", color=look.OURS, ms=8)
    for price, held, asked, seen in table[[0, 3, 9, 15]]:
        ax.annotate(f"{price:.0f} to 1: {held:g} days", (asked * 100, seen * 100), (12, -14), textcoords="offset points",
                    color=look.SOFT)
    ax.set(xscale="log", yscale="log", xlabel="asked by the price, in %")
    ax.set_xticks(ticks, ticks)
    ax.set_yticks(ticks, ticks)
    ax.minorticks_off()
    look.title(ax, "Chance of running out at the cheapest stock, seen in the shop, in %")
    look.show(fig, f"For {len(table)} price ratios from 1 to 99, the chance of running out at the cheapest stock lies on "
                   "the line given by the price")


def without() -> None:
    fig, ax = look.figure(2.9)
    look.gaps(ax, [(piece["without"], *(value / 1e6 for value in (piece["extra"], *piece["interval"])))
                   for piece in data["pieces"]])
    look.title(ax, f"Extra cost without it, in millions (whole rule: {data['cost'] / 1e6:.2f})",
               "Days tuned again each time. The last line shows the size of chance.")
    look.show(fig, "Extra cost without each piece: " + ", ".join(
        f"{piece['without']} {piece['extra'] / 1e6:+.2f} million" for piece in data["pieces"]))


def breaks() -> None:
    x, kept, again = ([each[key] for each in data["delays"]] for key in ("delay", "tuned_for_3", "tuned_again"))
    kept, again = np.array(kept) / 1e6, np.array(again) / 1e6
    fig, ax = look.figure(3.6)
    ax.plot(x, kept, "o-", color=look.OURS, lw=2.5)
    ax.plot(x, again, "o-", color=look.SOFT, lw=1.5)
    ax.axvline(3, color=look.GIVEN, lw=1.5)
    side = {"textcoords": "offset points", "ha": "right"}
    ax.annotate("tuned here", (3, kept[-1]), (-8, 0), color=look.GIVEN, fontweight="bold", **side)
    ax.annotate(f"still {data['held']:g} days of stock", (x[-1], kept[-1]), (-12, 0), color=look.OURS, fontweight="bold", **side)
    ax.annotate("tuned again", (x[-1], again[-1]), (0, 9), color=look.SOFT, **side)
    ax.set(ylim=(0, kept[-1] * 1.06), xlabel="days a delivery takes")
    look.title(ax, "Total cost, in millions")
    look.show(fig, f"With the same stock, the cost goes from {kept[2]:.1f} million at 3 days of delivery to {kept[5]:.1f} at 6 "
                   f"and {kept[-1]:.1f} at 8")


def missed() -> None:
    missing = np.array(data["squares"][days.tolist().index(data["held"])])
    grid = np.full((4, 54), np.nan)
    grid.flat[:len(missing)] = missing
    fig, ax = look.figure(1.7)
    image = ax.imshow(grid, cmap=look.REDS, vmin=0, vmax=missing.max())
    ax.set_axis_off()
    fig.colorbar(image, ax=ax, shrink=0.55, aspect=6, pad=0.01, ticks=[0, missing.max()]).outline.set_visible(False)
    look.title(ax, f"Products missing, of {data['products']}: {data['count']} evenings from {data['evenings'][0]}")
    look.show(fig, f"On average {missing.mean():.1f} products are missing per evening, at worst {missing.max()}")
