"""Download the Retrosheet files into data/, check their zip CRCs and sha256, then build and hash the derived table.

Retrosheet serves about 20 KB/s per connection and answers range requests, so each file comes in 4 parallel ranges.
A file already in data/ is only checked. Brown's copy of his supplement (no stated licence) is left out: the identity
test reads it when someone places it in data/ by hand (URL and sha256 in the README).
"""

import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import data

FILES = {
    "batting.zip": ("https://retrosheet.org/downloads/batting.zip", 67_886_338,
                    "c503fc782cb79817b4609aa6c9d14fba2a3cb3ef4bec0510f955a893c2b35431"),
    "allplayers.zip": ("https://retrosheet.org/downloads/allplayers.zip", 2_857_968,
                       "623863b59089eb66d41f165fc8eaf8730512e58dc10904a9248d85d06c4dfa71"),
}
DERIVED_HASHES = data.CASE / "results" / "derived_sha256.json"
PARTS = 4


def _range(url: str, start: int, end: int, dest: Path) -> None:
    for attempt in range(8):
        have = dest.stat().st_size if dest.exists() else 0
        if have == end - start + 1:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}",
                                                   "User-Agent": "elegant-ml-case/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, dest.open("ab") as f:
                if r.status != 206:
                    raise OSError(f"expected HTTP 206, got {r.status}")
                while chunk := r.read(1 << 16):
                    f.write(chunk)
        except OSError as e:
            print(f"  {dest.name}: {e}; retry {attempt + 1}")
            time.sleep(2 ** attempt)
    if dest.stat().st_size != end - start + 1:
        sys.exit(f"{dest.name}: incomplete after 8 attempts")


def download(name: str, url: str, size: int) -> None:
    path = data.DATA / name
    bounds = [(k * size // PARTS, (k + 1) * size // PARTS - 1) for k in range(PARTS)]
    parts = [path.with_name(f"{name}.part{k}") for k in range(PARTS)]
    print(f"downloading {url} ({size:,} bytes, {PARTS} ranges)")
    with ThreadPoolExecutor(PARTS) as ex:
        list(ex.map(lambda a: _range(url, *a), [(s, e, p) for (s, e), p in zip(bounds, parts)]))
    with path.open("wb") as out:
        for p in parts:
            out.write(p.read_bytes())
            p.unlink()


def main() -> None:
    data.DATA.mkdir(exist_ok=True)
    for name, (url, size, want) in FILES.items():
        path = data.DATA / name
        if not path.exists():
            download(name, url, size)
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
        if bad is not None:
            sys.exit(f"{name}: CRC error in member {bad}; delete the file to download again")
        got = data.sha256(path)
        print(f"{name}: {path.stat().st_size:,} bytes, zip CRCs pass, sha256 {got}")
        if got != want:
            sys.exit(f"{name}: sha256 mismatch: expected {want}, got {got}. Retrosheet republishes its files; "
                     "the derived-table hash below shows whether the case's inputs changed.")
    print("building the derived tables")
    hashes = data.build()
    for k, v in hashes.items():
        print(f"{k}: sha256 {v}")
    if DERIVED_HASHES.exists():
        stored = json.loads(DERIVED_HASHES.read_text())
        if stored != hashes:
            sys.exit(f"derived tables differ from {DERIVED_HASHES.name}: {stored}")
        print(f"derived tables match {DERIVED_HASHES.relative_to(data.CASE)}")
    else:
        DERIVED_HASHES.parent.mkdir(exist_ok=True)
        DERIVED_HASHES.write_text(json.dumps(hashes, indent=1) + "\n")
        print(f"stored in {DERIVED_HASHES.relative_to(data.CASE)}")


if __name__ == "__main__":
    main()
