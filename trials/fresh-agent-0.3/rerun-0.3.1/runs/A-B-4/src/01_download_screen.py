"""Download UCI 165 and screen it (no model fit). Licence: CC BY 4.0 (UCI page)."""
import hashlib, io, json, urllib.request, zipfile, pathlib
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
raw = pathlib.Path("data/raw")
raw.mkdir(parents=True, exist_ok=True)
zb = urllib.request.urlopen(URL).read()
(raw / "concrete.zip").write_bytes(zb)
out = {"url": URL, "licence": "CC BY 4.0", "sha256": {"concrete.zip": hashlib.sha256(zb).hexdigest()}}
z = zipfile.ZipFile(io.BytesIO(zb))
for n in z.namelist():
    b = z.read(n)
    (raw / pathlib.Path(n).name).write_bytes(b)
    out["sha256"][n] = hashlib.sha256(b).hexdigest()
xl = [n for n in z.namelist() if n.lower().endswith((".xls", ".xlsx"))][0]
df = pd.read_excel(io.BytesIO(z.read(xl)))
df.columns = ["cement", "slag", "flyash", "water", "superplast", "coarse", "fine", "age", "strength"]
df.to_csv("data/concrete.csv", index=False)
mix = df.columns[:7].tolist()
out["n_rows"] = len(df)
out["missing"] = int(df.isna().sum().sum())
out["exact_duplicate_rows"] = int(df.duplicated().sum())
out["rows_sharing_mix_with_earlier_row"] = int(df.duplicated(subset=mix).sum())
out["n_unique_mixes"] = int(len(df.drop_duplicates(subset=mix)))
out["ranges"] = df.describe().T[["min", "max", "mean"]].round(3).to_dict("index")
out["age_values"] = sorted(df.age.unique().tolist())
json.dump(out, open("results/screening.json", "w"), indent=1)
print(json.dumps(out, indent=1))
