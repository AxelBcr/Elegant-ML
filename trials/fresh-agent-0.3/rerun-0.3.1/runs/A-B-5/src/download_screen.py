"""Download UCI 165 (CC BY 4.0), record sha256, screen with no model fit."""
import hashlib, json, requests, pandas as pd

URL = "https://archive.ics.uci.edu/static/public/165/data.csv"
r = requests.get(URL, timeout=60)
r.raise_for_status()
open("data/concrete.csv", "wb").write(r.content)
df = pd.read_csv("data/concrete.csv")
feat = df.iloc[:, :-1]
out = {
    "url": URL, "licence": "CC BY 4.0", "sha256": hashlib.sha256(r.content).hexdigest(),
    "bytes": len(r.content), "shape": list(df.shape), "columns": list(df.columns),
    "missing": df.isna().sum().to_dict(),
    "describe": json.loads(df.describe().T.to_json()),
    "exact_duplicate_rows": int(df.duplicated().sum()),
    "duplicate_feature_rows": int(feat.duplicated().sum()),
    "age_values": sorted(df.iloc[:, 7].unique().tolist()),
    "rows_water_or_cement_zero": int(((df.iloc[:, 3] == 0) | (df.iloc[:, 0] == 0)).sum()),
    "distinct_mix_recipes_ignoring_age": int(feat.drop(columns=df.columns[7]).drop_duplicates().shape[0]),
}
json.dump(out, open("results/data_screen.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "describe"}, indent=1))
print(df.describe().T[["min", "max", "mean"]])
