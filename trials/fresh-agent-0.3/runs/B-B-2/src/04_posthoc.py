"""POST HOC (not in PLAN.md): how much of design A's GLM/GBT gap comes from the first fold (May-Jun 2012)?
Same 7-day-block bootstrap as 02_run.py, seed 1, B=2000. Exploratory only."""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = pd.read_csv(ROOT / "results" / "predictions.csv")
P = P[(P.design == "A")]
out = {}
for label, Q in [("all_four_folds", P), ("excluding_first_fold", P[P.fold != "A:2012-05-01"]),
                 ("first_fold_only", P[P.fold == "A:2012-05-01"])]:
    Q = Q.reset_index(drop=True)
    days = np.array(sorted(Q.day.unique()))
    blk = pd.Series(np.arange(len(days)) // 7, index=days)
    nb = blk.max() + 1
    bi = np.random.RandomState(1).randint(0, nb, size=(2000, nb))
    def sums(col):
        g = pd.DataFrame({"b": Q.day.map(blk), "sse": (Q.cnt - Q[col]) ** 2, "n": 1.0}).groupby("b").sum()
        return g.sse.values, g.n.values
    r = {}
    ss = {m: sums(f"{m}_cnt") for m in ("glm", "rich", "gbt")}
    def rmse(m, idx=None):
        s, n = ss[m]
        return np.sqrt(s.sum() / n.sum()) if idx is None else np.sqrt(s[idx].sum(axis=1) / n[idx].sum(axis=1))
    for a, b in [("glm", "gbt"), ("rich", "gbt")]:
        pt = rmse(a) / rmse(b)
        bs = rmse(a, bi) / rmse(b, bi)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        assert lo <= pt <= hi
        r[f"rmse_ratio_{a}_over_{b}"] = dict(point=float(pt), lo=float(lo), hi=float(hi))
    r["n_hours"] = int(len(Q))
    out[label] = r
json.dump(out, open(ROOT / "results" / "posthoc_first_fold.json", "w"), indent=1)
print(json.dumps(out, indent=1))
