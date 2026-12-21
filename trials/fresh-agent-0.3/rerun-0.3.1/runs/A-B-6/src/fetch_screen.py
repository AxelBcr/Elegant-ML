"""Download UCI 165 and screen it (no model fit)."""
import hashlib, json, urllib.request, zipfile, pathlib
import pandas as pd

root = pathlib.Path(__file__).resolve().parent.parent
URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
raw = root / "data" / "raw"
raw.mkdir(parents=True, exist_ok=True)
(root / "results").mkdir(exist_ok=True)
zp = raw / "concrete.zip"
if not zp.exists():
    zp.write_bytes(urllib.request.urlopen(URL, timeout=60).read())
sha = {"concrete.zip": hashlib.sha256(zp.read_bytes()).hexdigest()}
with zipfile.ZipFile(zp) as z:
    names = z.namelist()
    xl = [n for n in names if n.lower().endswith(".xls")][0]
    (raw / "Concrete_Data.xls").write_bytes(z.read(xl))
sha["Concrete_Data.xls"] = hashlib.sha256((raw / "Concrete_Data.xls").read_bytes()).hexdigest()
df = pd.read_excel(raw / "Concrete_Data.xls")
df.columns = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age", "strength"]
df.to_csv(root / "data" / "concrete.csv", index=False)
feat = list(df.columns[:-1])
scr = {
    "url": URL, "licence": "CC BY 4.0", "sha256": sha, "zip_members": names,
    "n_rows": len(df), "n_missing": int(df.isna().sum().sum()),
    "n_exact_duplicate_rows": int(df.duplicated().sum()),
    "n_duplicate_feature_rows": int(df.duplicated(subset=feat).sum()),
    "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in df},
    "ages": sorted(df.age.unique().tolist()),
    "n_zero_cement": int((df.cement == 0).sum()),
}
(root / "results" / "screening.json").write_text(json.dumps(scr, indent=1))
print(json.dumps(scr, indent=1))
