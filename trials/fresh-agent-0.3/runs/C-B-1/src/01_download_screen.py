"""Download red wine file (UCI 186, CC BY 4.0), record sha256, screen with no model fit."""
import hashlib, io, json, urllib.request, zipfile, pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
raw = urllib.request.urlopen(URL, timeout=60).read()
out = {"url": URL, "licence": "CC BY 4.0 (UCI dataset 186, Cortez et al. 2009)",
       "zip_sha256": hashlib.sha256(raw).hexdigest()}
z = zipfile.ZipFile(io.BytesIO(raw))
out["zip_members"] = z.namelist()
(ROOT / "data").mkdir(exist_ok=True)
for n in z.namelist():
    b = z.read(n)
    if n.endswith("winequality-red.csv"):
        (ROOT / "data" / "winequality-red.csv").write_bytes(b)
        out["red_csv_sha256"] = hashlib.sha256(b).hexdigest()
df = pd.read_csv(ROOT / "data" / "winequality-red.csv", sep=";")
feats = [c for c in df.columns if c != "quality"]
out["n_rows"], out["n_cols"] = df.shape
out["columns"] = list(df.columns)
out["missing_total"] = int(df.isna().sum().sum())
out["quality_counts"] = {int(k): int(v) for k, v in df.quality.value_counts().sort_index().items()}
out["exact_duplicate_rows"] = int(df.duplicated().sum())
out["ranges"] = {c: [float(df[c].min()), float(df[c].max())] for c in df.columns}
out["corr_with_quality"] = {c: round(float(df[c].corr(df.quality)), 3) for c in feats}
(ROOT / "results" / "data_screen.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
