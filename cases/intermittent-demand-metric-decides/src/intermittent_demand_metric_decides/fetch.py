"""Download the two Monash car parts files from Zenodo into data/, check each sha256 against the write-up, unzip."""

import hashlib
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"


def expected() -> list[tuple[str, str]]:
    """(url, sha256) pairs of the write-up's front matter, in order."""
    front = (CASE / "README.md").read_text(encoding="utf-8").split("---")[1]
    urls = re.findall(r"^\s*url:\s*(\S+)\s*$", front, re.M)
    shas = re.findall(r"^\s*sha256:\s*([0-9a-f]{64})\s*$", front, re.M)
    assert len(urls) == len(shas) == 2, (urls, shas)
    return list(zip(urls, shas))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    DATA.mkdir(exist_ok=True)
    for url, want in expected():
        name = url.split("/files/")[1].split("/")[0]
        zpath = DATA / name
        if not zpath.exists():
            print(f"downloading {url}")
            tmp = zpath.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(zpath)
        got = sha256(zpath)
        print(f"{name}: {zpath.stat().st_size} bytes, sha256 {got}")
        if got != want:
            sys.exit(f"sha256 mismatch: expected {want} (README front matter); delete {zpath} to download again")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(DATA)
    print("both files match the write-up; .tsf files extracted")


if __name__ == "__main__":
    main()
