"""Download UCI Online Retail II into data/ and check its sha256 against the write-up's front matter."""

import hashlib
import re
import sys
import urllib.request
from pathlib import Path

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"
ZIP = DATA / "online_retail_ii.zip"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def expected_sha256() -> str:
    text = (CASE / "README.md").read_text(encoding="utf-8")
    return re.search(r"^\s*sha256:\s*([0-9a-f]{64})\s*$", text, re.M).group(1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    DATA.mkdir(exist_ok=True)
    if not ZIP.exists():
        print(f"downloading {URL}")
        tmp = ZIP.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(ZIP)
    got, want = sha256(ZIP), expected_sha256()
    print(f"{ZIP.name}: {ZIP.stat().st_size} bytes, sha256 {got}")
    if got != want:
        sys.exit(f"sha256 mismatch: expected {want} (README front matter); delete {ZIP} to download again")
    print("sha256 matches the write-up")


if __name__ == "__main__":
    main()
