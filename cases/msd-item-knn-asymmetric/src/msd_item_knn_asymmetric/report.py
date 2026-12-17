"""Small committed outputs from results/metrics.json: CSV tables and the validation figure."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .run import RESULTS, REFS, TOL  # noqa: E402


def _csv(name, header, rows):
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_report(m: dict) -> None:
    val = m.get("val", {})
    if "is_grid" in val:
        rows = [(*k.split(","), f"{v:.5f}") for k, v in val["is_grid"].items()]
        _csv("val_is_grid.csv", ["alpha", "q", "map500"], rows)
        fig, ax = plt.subplots(figsize=(6, 4))
        qs = sorted({int(r[1]) for r in rows})
        for q in qs:
            pts = sorted((float(a), float(v)) for a, qq, v in rows if int(qq) == q)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ls="-" if len(pts) > 2 else ":",
                    label=f"q = {q}")
        ax.set_xlabel("alpha")
        ax.set_ylabel("mAP@500, 10,000 validation users")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS / "val_is_grid.png", dpi=120)
        plt.close(fig)
    for split in ("e1", "e3"):
        if "arms" in m.get(split, {}):
            arms = m[split]["arms"]
            cols = ["map500", "p10", "r500", "ndcg500", "mrr"]
            _csv(f"{split}_arms.csv", ["arm", *cols],
                 [(n, *(f"{a.get(c, float('nan')):.5f}" for c in cols)) for n, a in arms.items()])
    if "C" in m.get("e2", {}):
        c = m["e2"]["C"]
        _csv("e2_c1.csv", ["claim", "source", "reproduced", "tolerance_lo", "tolerance_hi"],
             [(k, REFS[k], f"{v:.5f}", *TOL[k]) for k, v in c.items()])
