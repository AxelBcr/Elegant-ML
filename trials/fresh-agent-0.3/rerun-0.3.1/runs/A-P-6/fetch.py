"""Download UCI dataset 165 into data/ (not committed) and write data/SHA256.txt."""
import hashlib, io, urllib.request, zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
out = Path(__file__).parent / "data"
out.mkdir(exist_ok=True)
raw = urllib.request.urlopen(URL, timeout=60).read()
lines = ["zip " + hashlib.sha256(raw).hexdigest()]
z = zipfile.ZipFile(io.BytesIO(raw))
for n in z.namelist():
    b = z.read(n)
    name = Path(n).name
    if name.lower().endswith((".xls", ".xlsx", ".names")):
        (out / name).write_bytes(b)
        lines.append(name + " " + hashlib.sha256(b).hexdigest())
(out / "SHA256.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
