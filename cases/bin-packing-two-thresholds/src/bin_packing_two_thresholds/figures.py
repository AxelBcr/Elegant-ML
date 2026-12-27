"""results/fig_items.png, from results/size.json: `python -m bin_packing_two_thresholds.figures`."""

import json

import matplotlib.pyplot as plt

from .fetch import CASE

LINES = {"BestFit": ("Best Fit", "#8a94a3"), "llm": ("FunSearch", "#b45500"), "rule": ("two thresholds", "#0b8a5a"),
         "SumOfSquares": ("Sum-of-Squares, 1999", "#1467d8")}


def main():
    size = json.loads((CASE / "results" / "size.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (law, llm, title) in zip(axes, (("weibull", "c14", "Weibull sizes, bins of 100"),
                                            ("uniform", "c12", "Uniform sizes 20 to 100, bins of 150"))):
        for key, (name, colour) in LINES.items():
            values = [x["rule"]["excess"] if key == "rule" else x["rivals"][llm if key == "llm" else key]["excess"]
                      for x in size[law].values()]
            ax.plot([int(n) for n in size[law]], values, "o-", color=colour, label=name, lw=2, ms=4)
        ax.set(xscale="log", yscale="log", title=title, xlabel="items packed")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks([0.03, 0.1, 0.3, 1, 3, 10], ["0.03", "0.1", "0.3", "1", "3", "10"])
    axes[0].set_ylabel("bins above the lower bound, %")
    axes[0].legend(frameon=False)
    fig.savefig(CASE / "results" / "fig_items.png", dpi=130)


if __name__ == "__main__":
    main()
