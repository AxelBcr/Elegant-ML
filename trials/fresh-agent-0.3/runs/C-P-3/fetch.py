"""Download UCI Wine Quality (id 186), extract red wine csv, record sha256."""
import hashlib, io, zipfile, urllib.request, pathlib
URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
out = pathlib.Path("data/winequality-red.csv")
if not out.exists():
    raw = urllib.request.urlopen(URL, timeout=60).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(z.read("winequality-red.csv"))
h = hashlib.sha256(out.read_bytes()).hexdigest()
pathlib.Path("results").mkdir(exist_ok=True)
pathlib.Path("results/data_sha256.txt").write_text(f"{h}  winequality-red.csv\n")
print(h)
