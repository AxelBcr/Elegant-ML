"""Data screening, no model fit."""
import sys, json, pandas as pd

df = pd.read_csv(sys.argv[1])
out = {"shape": list(df.shape), "columns": list(df.columns), "missing": int(df.isna().sum().sum()),
       "exact_duplicate_rows": int(df.duplicated().sum()),
       "duplicate_feature_rows": int(df.iloc[:, :-1].duplicated().sum()),
       "describe": json.loads(df.describe().T.to_json()),
       "age_values": sorted(df.iloc[:, 7].unique().tolist()),
       "rows_zero_cement": int((df.iloc[:, 0] == 0).sum())}
json.dump(out, open("results/screening.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "describe"})
