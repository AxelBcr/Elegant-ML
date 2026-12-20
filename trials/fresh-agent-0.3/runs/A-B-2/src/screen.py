"""Data screening, no model fit. usage: screen.py data.csv out.json"""
import pandas as pd, json, sys

df = pd.read_csv(sys.argv[1])
df.columns = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age", "strength"]
feat = df.columns[:-1]
out = {
    "n_rows": len(df),
    "missing": int(df.isna().sum().sum()),
    "exact_duplicate_rows": int(df.duplicated().sum()),
    "duplicate_feature_rows": int(df.duplicated(subset=feat).sum()),
    "ages": sorted(df.age.unique().tolist()),
    "n_ages": int(df.age.nunique()),
    "cement_zero": int((df.cement == 0).sum()),
    "water_zero": int((df.water == 0).sum()),
    "rows_sharing_mix_with_other_age": int(df.drop(columns=["age", "strength"]).round(1).duplicated(keep=False).sum()),
    "describe": df.describe().round(3).to_dict(),
}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print({k: v for k, v in out.items() if k != "describe"})
print(df.describe().round(2).T[["min", "max", "mean"]])
