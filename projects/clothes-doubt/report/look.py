"""One look for every figure of a report. Copy it beside report.py. Figures are 4.8 inches wide: readable on a phone."""

import io

import matplotlib.pyplot as plt
from IPython.display import Image, display
from matplotlib.colors import LinearSegmentedColormap

OURS, GIVEN, SOFT, LIGHT, INK, BAD = "#0b62b8", "#c4560a", "#6b7076", "#d5d2ca", "#1c1e21", "#b3261e"
REDS = LinearSegmentedColormap.from_list("reds", ["#efece5", BAD])


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 200, "figure.constrained_layout.use": True, "figure.facecolor": "white", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": LIGHT,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ebe8e1", "axes.axisbelow": True,
        "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": SOFT, "xtick.major.size": 0, "ytick.major.size": 0,
    })


def figure(height: float) -> tuple[plt.Figure, plt.Axes]:
    return plt.subplots(figsize=(4.8, height))


def title(ax: plt.Axes, text: str, small: str = "") -> None:
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", color=INK, pad=9 + 13 * len(small.splitlines()))
    if small:
        ax.annotate(small, (0, 1), (0, 7), xycoords="axes fraction", textcoords="offset points", fontsize=9, color=SOFT)


def gaps(ax: plt.Axes, rows: list[tuple[str, float, float, float]], color: str = SOFT, digits: int = 2) -> None:
    """Paired differences to our solution: name, gap, low, high. Grey when the interval holds zero."""
    text = {"textcoords": "offset points", "bbox": {"facecolor": "white", "edgecolor": "none", "pad": 1}}
    for line, (name, gap, low, high) in enumerate(rows):
        shade = SOFT if low <= 0 <= high else color
        ax.plot([low, high], [line, line], color=shade, lw=3, solid_capstyle="round")
        ax.plot(gap, line, "o", color=shade, ms=8)
        ax.annotate(name, (0, line), (0, 9), xycoords=("axes fraction", "data"), color=INK, **text)
        ax.annotate(f"{gap:+.{digits}f}", (1, line), (0, 9), xycoords=("axes fraction", "data"), ha="right", color=shade,
                    fontweight="bold", **text)
    ax.axvline(0, color=INK, lw=1.2, zorder=0)
    ax.set_yticks([])
    ax.set_ylim(len(rows) - 0.6, -0.75)
    ax.grid(False)


def show(fig: plt.Figure, alt: str) -> None:
    """Displays the figure with a sentence that says what it shows, for a reader who cannot see it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    display(Image(buffer.getvalue(), alt=alt))
