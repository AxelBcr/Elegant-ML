"""Download UCI dataset 165 into data/raw/ (untrusted; read only by load_data in common.py). Prints sha256."""
import hashlib, io, sys, urllib.request, zipfile, pathlib
URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
out = pathlib.Path("data/raw"); out.mkdir(parents=True, exist_ok=True)
blob = urllib.request.urlopen(URL, timeout=60).read()
print("zip sha256", hashlib.sha256(blob).hexdigest())
z = zipfile.ZipFile(io.BytesIO(blob))
for n in z.namelist():
    if "/" in n or ".." in n: continue
    d = z.read(n); (out / n).write_bytes(d)
    print(n, len(d), hashlib.sha256(d).hexdigest())
