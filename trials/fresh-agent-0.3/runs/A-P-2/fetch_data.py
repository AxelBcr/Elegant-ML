"""Download UCI Concrete Compressive Strength (id 165), verify/record sha256, write data/concrete.csv."""
import hashlib, io, json, pathlib, urllib.request, zipfile
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
D = pathlib.Path("data"); D.mkdir(exist_ok=True)
HASHFILE = pathlib.Path("data_sha256.json")
COLS = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age", "strength"]

raw = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-script"}), timeout=60).read()
h = hashlib.sha256(raw).hexdigest()
if HASHFILE.exists():
    exp = json.loads(HASHFILE.read_text())["zip_sha256"]
    assert h == exp, f"hash mismatch {h} != {exp}"
else:
    HASHFILE.write_text(json.dumps({"url": URL, "zip_sha256": h}, indent=1))
z = zipfile.ZipFile(io.BytesIO(raw))
print(z.namelist())
name = [n for n in z.namelist() if n.lower().endswith((".xls", ".xlsx"))][0]
df = pd.read_excel(io.BytesIO(z.read(name)))
assert df.shape == (1030, 9), df.shape
df.columns = COLS
df.to_csv(D / "concrete.csv", index=False)
print(df.shape, h)
