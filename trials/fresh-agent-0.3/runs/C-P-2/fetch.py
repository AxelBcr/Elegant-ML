"""Download UCI Wine Quality (id 186), extract the red file into data_raw/, print its sha256."""
import hashlib, io, sys, urllib.request, zipfile, pathlib

URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
out = pathlib.Path("data_raw")
out.mkdir(exist_ok=True)
target = out / "winequality-red.csv"
if not target.exists():
    raw = urllib.request.urlopen(URL, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        target.write_bytes(z.read("winequality-red.csv"))
h = hashlib.sha256(target.read_bytes()).hexdigest()
print("sha256", h)
pathlib.Path("results").mkdir(exist_ok=True)
pathlib.Path("results/data_sha256.txt").write_text(h + "\n")
