"""Download UCI Bike Sharing (id 275), extract hour.csv, record sha256."""
import hashlib, io, urllib.request, zipfile, pathlib
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
d = pathlib.Path("data"); d.mkdir(exist_ok=True)
raw = urllib.request.urlopen(URL, timeout=60).read()
z = zipfile.ZipFile(io.BytesIO(raw))
h = z.read("hour.csv")
(d / "hour.csv").write_bytes(h)
pathlib.Path("results").mkdir(exist_ok=True)
txt = f"zip_sha256 {hashlib.sha256(raw).hexdigest()}\nhour.csv_sha256 {hashlib.sha256(h).hexdigest()}\nrows {h.count(b'\n')-1}\n"
pathlib.Path("results/data_hash.txt").write_text(txt); print(txt)
