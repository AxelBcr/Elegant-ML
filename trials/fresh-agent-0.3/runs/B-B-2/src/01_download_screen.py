"""Download UCI dataset 275 (CC BY 4.0), record sha256, screen with no model fit."""
import hashlib, io, json, urllib.request, zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
raw = urllib.request.urlopen(URL, timeout=60).read()
out = {"url": URL, "licence": "CC BY 4.0 (UCI dataset 275)", "zip_sha256": hashlib.sha256(raw).hexdigest()}
(ROOT / "data").mkdir(exist_ok=True)
z = zipfile.ZipFile(io.BytesIO(raw))
out["files"] = {}
for n in z.namelist():
    b = z.read(n)
    (ROOT / "data" / Path(n).name).write_bytes(b)
    out["files"][n] = hashlib.sha256(b).hexdigest()

df = pd.read_csv(ROOT / "data" / "hour.csv", parse_dates=["dteday"])
s = {}
s["rows"] = len(df)
s["missing_cells"] = int(df.isna().sum().sum())
s["duplicate_rows"] = int(df.duplicated().sum())
s["duplicate_date_hour"] = int(df.duplicated(["dteday", "hr"]).sum())
s["date_min"], s["date_max"] = str(df.dteday.min().date()), str(df.dteday.max().date())
full = pd.date_range(df.dteday.min(), df.dteday.max() + pd.Timedelta(hours=23), freq="h")
have = df.dteday + pd.to_timedelta(df.hr, unit="h")
s["hours_in_span"] = len(full)
s["hours_absent_from_file"] = len(full) - have.nunique()
s["cnt_equals_casual_plus_registered"] = bool((df.cnt == df.casual + df.registered).all())
s["ranges"] = {c: [float(df[c].min()), float(df[c].max())] for c in
               ["casual", "registered", "cnt", "temp", "atemp", "hum", "windspeed", "weathersit", "season", "hr"]}
s["zero_counts"] = {c: int((df[c] == 0).sum()) for c in ["casual", "registered", "cnt"]}
s["mean_var"] = {c: [float(df[c].mean()), float(df[c].var())] for c in ["casual", "registered", "cnt"]}
s["hum_zero_rows"] = int((df.hum == 0).sum())
s["weathersit_counts"] = df.weathersit.value_counts().sort_index().to_dict()
s["rows_per_year"] = df.yr.value_counts().sort_index().to_dict()
s["leakage_note"] = ("casual, registered and cnt are all outcomes; cnt=casual+registered. "
                     "No model may use any of them (or lags) as features. instant is a time index, not a feature.")
out["screen"] = s
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "data_screen.json").write_text(json.dumps(out, indent=2, default=str))
print(json.dumps(out, indent=2, default=str))
