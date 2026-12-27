"""The figures of report.py, one function each. Every number comes from data.json, the test photos from ../results/."""

import base64
import io
import json
from pathlib import Path

import look
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

HERE = Path(__file__).parent
data = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
sheet = json.loads((HERE / "../results/images_seed0.json").read_text(encoding="utf-8"))
MARGIN = 10  # of BAR.md
SPREAD = 1.14  # sets the two arms side by side
look.style()


def gaps(ax: plt.Axes, arms: dict, color: str = look.SOFT) -> str:
    look.gaps(ax, [(name, arm["extra"], *arm["interval"]) for name, arm in arms.items()], color, digits=0)
    return ", ".join(f"{name} {arm['extra']:+.0f}" for name, arm in arms.items())


def rivals() -> None:
    fig, ax = look.figure(2.4)
    ax.axvspan(-MARGIN, MARGIN, color=look.LIGHT, alpha=0.35, lw=0, zorder=0)
    said = gaps(ax, data["rivals"])
    ax.set(xlim=(-15, 15), xlabel="grey band: a tie, as set before any result")
    look.title(ax, "Cost above the one-number rule, per 1,000 photos",
               f"The rule costs {data['test']['temperature'][-1]:.0f}. 90 % intervals. Left of zero: cheaper than it.")
    look.show(fig, f"Cost above the rule with 10,000 labelled photos: {said}; both intervals pass the tie margin")


def pictures(photos: list[dict], rows: int, columns: int, height: float) -> tuple[plt.Figure, list]:
    fig, axes = plt.subplots(rows, columns, figsize=(4.8, height))
    for ax, photo in zip(axes.flat, photos):
        ax.imshow(plt.imread(io.BytesIO(base64.b64decode(photo["image"].split(",")[1]))), cmap="gray")
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
    return fig, list(zip(axes.flat, photos))


def photos() -> None:
    fig, tiles = pictures(sheet["sample"], 5, 8, 3.4)
    wrong = [(ax, photo) for ax, photo in tiles if photo["said"] != photo["truth"]]
    for ax, _ in wrong:
        ax.spines[:].set(visible=True, color=look.BAD, linewidth=3)
    fig.suptitle(f"40 photos drawn at random; red: the {len(wrong)} wrong labels", x=0.01, ha="left", fontsize=11,
                 fontweight="bold")
    look.show(fig, "Forty random photos of clothes. Wrong labels: "
                   + ", ".join(f"{photo['truth']} called {photo['said']}" for _, photo in wrong))


def idea() -> None:
    sizes = sorted({size for _, size, _ in data["few"]})
    fig, ax = look.figure(3.4)
    means = {}
    for arm, color, shift in (("tuned", look.SOFT, SPREAD), ("temperature", look.OURS, 1 / SPREAD)):
        costs = np.array([[cost for name, size, cost in data["few"] if (name, size) == (arm, each)] for each in sizes])
        x, means[arm] = np.array(sizes) * shift, costs.mean(axis=1)
        ax.plot(x, costs, "o", color=color, ms=5, alpha=0.4, mew=0)
        ax.plot(x, means[arm], "_", color=color, ms=13, mew=3)
    ours, tuned = means["temperature"], means["tuned"]
    side = {"textcoords": "offset points", "fontweight": "bold"}
    ax.annotate("tuned threshold", (sizes[0] * SPREAD, 785), (9, -4), color=look.SOFT, **side)
    ax.annotate(f"{tuned[0]:.0f}", (sizes[0] * SPREAD, tuned[0]), (9, -4), color=look.SOFT, **side)
    ax.annotate(f"one number: {ours[0]:.0f}", (sizes[0] / SPREAD, 455), (-6, -18), color=look.OURS, **side)
    ax.set(xscale="log", ylim=(0, 850), xlim=(70, 14000), xlabel="labelled photos to learn from")
    ax.set_xticks(sizes, [f"{size:,}" for size in sizes])
    ax.xaxis.set_minor_locator(NullLocator())
    look.title(ax, "Cost per 1,000 photos", "1 per look by a person, plus the price of each wrong label kept.\nDots: 5 trainings. Bars: their mean.")
    look.show(fig, "Mean cost with " + "; ".join(
        f"{size:,} labelled photos: one number {a:.0f}, tuned threshold {b:.0f}" for size, a, b in zip(sizes, ours, tuned)))


def everywhere() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.9), sharey=True)
    for ax, when, name, color in zip(axes, ("before", "after"), ("as the network says", "divided by one number"),
                                     (look.SOFT, look.OURS)):
        sure, right = 100 * np.array([[a, b] for moment, a, b in data["sure"] if moment == when]).T
        ax.plot([30, 100], [30, 100], color=look.GIVEN, lw=2)
        ax.plot(sure, right, "o", color=color, ms=6, alpha=0.5, mew=0)
        ax.set(xlim=(30, 102), ylim=(30, 102), xticks=[40, 60, 80, 100], yticks=[40, 60, 80, 100], aspect="equal")
        ax.set_title(name, fontsize=10, color=color, loc="left", fontweight="bold")
    fig.suptitle("Labels that are right, in %", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.supxlabel("how sure the network is, in %; orange: a promise kept", fontsize=10, color=look.SOFT)
    look.show(fig, "Share of right labels against confidence, five trainings: under the diagonal before, on it after")


def without() -> None:
    fig, ax = look.figure(2.9)
    said = gaps(ax, data["pieces"], look.OURS)
    look.title(ax, "Cost added by taking a piece out", "Per 1,000 photos. Learned from 10,000. 90 % intervals.")
    look.show(fig, f"Cost added without each piece: {said}")


def price() -> None:
    cost, gap, low, high = np.array(data["by_price"]).T
    x = np.arange(len(cost))
    fig, ax = look.figure(3)
    ax.axhline(0, color=look.SOFT, lw=2)
    ax.vlines(x, low, high, color=look.OURS, lw=3)
    ax.plot(x, gap, "o", color=look.OURS, ms=8)
    ax.annotate("tuned threshold", (0, 0), (-8, 12), textcoords="offset points", color=look.SOFT, fontweight="bold")
    ax.annotate(f"{gap[-1]:+.0f}", (x[-1], gap[-1]), (-10, -4), textcoords="offset points", ha="right", color=look.OURS,
                fontweight="bold")
    ax.set_xticks(x, cost.astype(int))
    ax.set_xlabel("price of a wrong label, in looks by a person")
    look.title(ax, "Cost above a tuned threshold", "Per 1,000 photos. Learned from 10,000. 90 % intervals.")
    look.show(fig, "Cost above a tuned threshold: " + ", ".join(f"{b:+.0f} at a price of {a:.0f}" for a, b in zip(cost, gap)))


def framing() -> None:
    rows = data["off_centre"]
    x = sorted({row["pixels"] for row in rows})
    fig, ax = look.figure(3.2)
    ends = {}
    for name, color in (("again", look.SOFT), ("kept", look.OURS)):
        costs = np.array([[row[name] for row in rows if row["pixels"] == pixels] for pixels in x])
        ends[name] = costs.mean(axis=1)
        ax.plot(x, costs, "o", color=color, ms=5, alpha=0.35, mew=0)
        ax.plot(x, ends[name], "o-", color=color, lw=2.5, ms=7)
    ax.axhline(1000, color=look.INK, lw=1.5, ls=(0, (4, 3)))
    side = {"textcoords": "offset points", "fontweight": "bold"}
    ax.annotate("a person every time", (0, 1000), (0, 6), textcoords="offset points", color=look.INK)
    ax.annotate("same number", (2.5, ends["kept"][2:].mean()), (-12, 4), ha="right", color=look.OURS, **side)
    ax.annotate("fitted again", (x[-1], ends["again"][-1]), (0, -20), ha="right", color=look.SOFT, **side)
    ax.set(ylim=(0, None), xticks=x, xlabel="shift to the right, in pixels of 28")
    look.title(ax, "Cost per 1,000 photos", "Calibration photos, shifted right. A wrong label costs 10 looks.\nSmall dots: 5 trainings.")
    look.show(fig, "Cost when photos are framed off centre: " + "; ".join(
        f"{a} pixels: {b:.0f} with the same number, {c:.0f} fitted again" for a, b, c in zip(x, ends["kept"], ends["again"])))


def missed() -> None:
    worst = sorted(sheet["errors"], key=lambda photo: -photo["sure_scaled"])[:12]
    least = int(1000 * min(photo["sure_scaled"] for photo in worst)) / 10  # with the rule, rounded down
    fig, tiles = pictures(worst, 3, 4, 5)
    for ax, photo in tiles:
        ax.set_title(f"called {photo['said']}", fontsize=9, color=look.BAD, pad=3)
        ax.set_xlabel(photo["truth"], fontsize=9, color=look.INK)
    fig.suptitle(f"The 12 surest mistakes, over {least} % sure\nred: the network's label, black: the true one", x=0.01, ha="left", fontsize=11, fontweight="bold")
    look.show(fig, "Twelve wrong labels: " + ", ".join(f"{photo['truth']} called {photo['said']}" for photo in worst))
