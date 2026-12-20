import pandas as pd, json
d = pd.read_csv("data/winequality-red.csv", sep=";")
o = {"shape": list(d.shape), "missing": int(d.isna().sum().sum()),
     "duplicate_rows": int(d.duplicated().sum()),
     "quality_counts": {int(k): int(v) for k, v in d.quality.value_counts().sort_index().items()}}
d.describe().T.to_csv("results/screen_describe.csv")
json.dump(o, open("results/screen.json", "w"), indent=1)
print(o)
print(d.describe().T[["min", "max"]])
