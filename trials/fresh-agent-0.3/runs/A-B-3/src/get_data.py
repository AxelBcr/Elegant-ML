"""Download UCI 165 and screen it (no model fit). Writes data/concrete.csv and results/screening.json."""
import hashlib, io, json, urllib.request
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/165/data.csv"
raw = urllib.request.urlopen(URL).read()
open("data/concrete.csv", "wb").write(raw)
df = pd.read_csv(io.BytesIO(raw))
feat = list(df.columns[:8])
s = {
    "url": URL, "licence": "CC BY 4.0 (stated on UCI dataset page)",
    "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
    "shape": list(df.shape), "columns": list(df.columns),
    "missing_cells": int(df.isna().sum().sum()),
    "exact_duplicate_rows": int(df.duplicated().sum()),
    "rows_sharing_all_8_features_with_earlier_row": int(df.duplicated(subset=feat).sum()),
    "age_values": sorted(df["Age"].unique().tolist()),
    "distinct_mixes_7_components": int(df.drop_duplicates(subset=feat[:7]).shape[0]),
    "rows_in_mixes_seen_at_2plus_ages": int(df.groupby(feat[:7])[feat[7]].transform("size").gt(1).sum()),
    "n_cement_zero": int((df["Cement"] == 0).sum()),
    "n_water_zero": int((df["Water"] == 0).sum()),
    "describe": json.loads(df.describe().T.to_json()),
}
json.dump(s, open("results/screening.json", "w"), indent=1)
print(json.dumps({k: v for k, v in s.items() if k != "describe"}, indent=1))
print(df.describe().T.to_string())
