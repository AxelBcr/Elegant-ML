"""Screening, no model fit."""
import pandas as pd, json

d = pd.read_csv("data/raw/winequality-red.csv", sep=";")
o = {"shape": list(d.shape), "missing": int(d.isna().sum().sum()),
     "duplicate_rows": int(d.duplicated().sum()),
     "quality_counts": {int(k): int(v) for k, v in d.quality.value_counts().sort_index().items()},
     "ranges": {c: [float(d[c].min()), float(d[c].max())] for c in d.columns}}
json.dump(o, open("results/screening.json", "w"), indent=1)
print(json.dumps(o))
