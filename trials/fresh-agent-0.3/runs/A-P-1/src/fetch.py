"""Download UCI Concrete Compressive Strength (id 165) into data/raw; pin and verify sha256.

Usage: uv run python src/fetch.py
First run writes data/SHA256.txt; later runs assert the download matches it.
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)
raw = urllib.request.urlopen(URL, timeout=60).read()
h = hashlib.sha256(raw).hexdigest()
pin = Path("data/SHA256.txt")
if pin.exists():
    assert pin.read_text().split()[0] == h, f"hash mismatch {h}"
else:
    pin.write_text(h + "  concrete+compressive+strength.zip\n")
zipfile.ZipFile(io.BytesIO(raw)).extractall(out)
print("ok", h, [p.name for p in out.iterdir()])
