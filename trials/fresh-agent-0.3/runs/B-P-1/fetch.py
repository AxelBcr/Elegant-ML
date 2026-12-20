"""Download UCI Bike Sharing (id 275) into data/ and print its SHA-256."""
import hashlib, io, sys, urllib.request, zipfile, pathlib
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
out = pathlib.Path(__file__).parent / "data"; out.mkdir(exist_ok=True)
raw = urllib.request.urlopen(URL, timeout=60).read()
print("zip sha256", hashlib.sha256(raw).hexdigest())
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    (out / "hour.csv").write_bytes(z.read("hour.csv"))
print("hour.csv sha256", hashlib.sha256((out / "hour.csv").read_bytes()).hexdigest())
