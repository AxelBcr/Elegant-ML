"""One look for every figure of a report. Copy it beside report.py."""

import io

import matplotlib.pyplot as plt
from IPython.display import Image, display
from matplotlib.colors import LinearSegmentedColormap

OURS, GIVEN, SOFT, LIGHT, INK, BAD = "#0b62b8", "#c4560a", "#6b7076", "#d5d2ca", "#1c1e21", "#b3261e"
REDS = LinearSegmentedColormap.from_list("reds", ["#efece5", BAD])


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 130, "figure.constrained_layout.use": True, "figure.facecolor": "white", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": LIGHT,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ebe8e1", "axes.axisbelow": True,
        "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": SOFT, "xtick.major.size": 0, "ytick.major.size": 0,
    })


def figure(height: float) -> tuple[plt.Figure, plt.Axes]:
    return plt.subplots(figsize=(9, height))


def title(ax: plt.Axes, text: str, small: str = "") -> None:
    ax.set_title(text, loc="left", fontsize=12, fontweight="bold", color=INK, pad=24 if small else 10)
    if small:
        ax.annotate(small, (0, 1), (0, 8), xycoords="axes fraction", textcoords="offset points", fontsize=9.5, color=SOFT)


def gaps(ax: plt.Axes, rows: list[tuple[str, float, float, float]]) -> None:
    """Paired differences to our solution: name, gap, low, high. Grey when the interval holds zero."""
    for line, (_, gap, low, high) in enumerate(rows):
        color = SOFT if low <= 0 <= high else OURS if gap > 0 else BAD
        ax.plot([low, high], [line, line], color=color, lw=3, solid_capstyle="round")
        ax.plot(gap, line, "o", color=color, ms=9)
        ax.annotate(f"{gap:+.2f}", (gap, line), (0, 9), textcoords="offset points", ha="center", color=color, fontweight="bold")
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_yticks(range(len(rows)), [name for name, *_ in rows], color=INK)
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.grid(False)


def show(fig: plt.Figure, alt: str) -> None:
    """Displays the figure with a sentence that says what it shows, for a reader who cannot see it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    display(Image(buffer.getvalue(), alt=alt))
