"""Download UCI 165 (Concrete Compressive Strength) into data/raw/ and verify its sha256.
Usage: uv run python src/fetch_data.py   (first run prints the hash; EXPECTED_SHA256 pins it afterwards)"""
import hashlib, io, sys, urllib.request, zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
EXPECTED_SHA256 = "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    blob = urllib.request.urlopen(URL, timeout=60).read()
    h = hashlib.sha256(blob).hexdigest()
    print("zip sha256", h)
    if EXPECTED_SHA256 and h != EXPECTED_SHA256:
        sys.exit("hash mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for n in z.namelist():
            print("member", n)
            if n.lower().endswith((".xls", ".xlsx", ".csv", ".names")) and "/" not in n:
                (OUT / n).write_bytes(z.read(n))
                print("wrote", n)
    (OUT / "zip.sha256").write_text(h)


if __name__ == "__main__":
    main()
