"""Download UCI Wine Quality (dataset 186) into data/ and record the SHA-256 of the red file."""
import hashlib, io, sys, urllib.request, zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out.mkdir(exist_ok=True)
raw = urllib.request.urlopen(URL, timeout=60).read()
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    red = z.read("winequality-red.csv")
(out / "winequality-red.csv").write_bytes(red)
h = hashlib.sha256(red).hexdigest()
print("winequality-red.csv sha256", h, len(red), "bytes")
Path("results").mkdir(exist_ok=True)
Path("results/data_hash.txt").write_text(f"{h}  winequality-red.csv\n")
