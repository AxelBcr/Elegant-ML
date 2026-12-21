"""Download UCI dataset 165 (Concrete Compressive Strength) into data/ and check its hash.
The zip is untrusted: it is only extracted to data/raw and read with pandas."""
import hashlib, io, sys, urllib.request, zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
OUT = Path("data/raw")
# SHA-256 of the xls inside the zip; pinned after the first successful fetch (empty = print only)
EXPECTED_SHA256 = "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4"

OUT.mkdir(parents=True, exist_ok=True)
raw = urllib.request.urlopen(URL, timeout=60).read()
z = zipfile.ZipFile(io.BytesIO(raw))
print(z.namelist())
for n in z.namelist():
    if n.lower().endswith((".xls", ".xlsx")):
        data = z.read(n)
        h = hashlib.sha256(data).hexdigest()
        (OUT / Path(n).name).write_bytes(data)
        print(n, len(data), h)
        if EXPECTED_SHA256 and h != EXPECTED_SHA256:
            sys.exit("hash mismatch")
