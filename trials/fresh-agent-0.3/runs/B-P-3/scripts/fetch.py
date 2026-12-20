"""Download UCI Bike Sharing (dataset 275), verify sha256, extract hour.csv into data/raw/."""
import hashlib, io, sys, urllib.request, zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
out.mkdir(parents=True, exist_ok=True)
if not (out / "hour.csv").exists():
    blob = urllib.request.urlopen(URL, timeout=60).read()
    h = hashlib.sha256(blob).hexdigest()
    assert h == SHA, f"hash mismatch {h}"
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        (out / "hour.csv").write_bytes(z.read("hour.csv"))
print("ok", out / "hour.csv")
