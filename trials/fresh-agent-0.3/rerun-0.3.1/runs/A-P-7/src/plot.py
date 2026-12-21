"""Figures from results/*. Usage: uv run python src/plot.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"
o = pd.read_csv(RES / "oof_predictions_mean_over_repeats.csv")
s = json.loads((RES / "summary.json").read_text())
lc = pd.read_csv(RES / "learning_curve.csv")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a, m, t in [(ax[0], "A3_abrams_scm", "Abrams + SCM + age (6 params)"), (ax[1], "GBT", "Gradient-boosted trees")]:
    a.scatter(o.y, o[m], s=6, alpha=0.5, color="#1f77b4")
    a.plot([0, 85], [0, 85], color="k", lw=1)
    a.set_xlabel("measured strength (MPa)"); a.set_ylabel("out-of-fold prediction (MPa)")
    r = s["models"][m]["rmse_pooled"]; a.set_title(f"{t}\nRMSE {r:.2f} MPa")
for m, c in [("A3", "#d62728"), ("GBT", "#1f77b4"), ("linear", "#7f7f7f")]:
    ax[2].plot(lc.mean_n_train, lc[m], marker="o", color=c, label=m)
ax[2].set_xscale("log"); ax[2].set_xlabel("training rows"); ax[2].set_ylabel("test RMSE (MPa)")
ax[2].set_title("Learning curve (grouped CV)"); ax[2].legend()
fig.tight_layout(); fig.savefig(RES / "figure_main.png", dpi=130)
