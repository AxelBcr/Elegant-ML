"""Download the two MSD Challenge zips into data/ and check their sha256.

The Million Song Dataset site serves plain HTTP only (HTTPS on port 443 was refused on 2026-12-16), so the
pinned sha256 carries the integrity check. Echo Nest terms: the files stay in the git-ignored data/.
"""

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"

FILES = {
    "train_triplets.txt.zip": (
        [
            "http://millionsongdataset.com/sites/default/files/challenge/train_triplets.txt.zip",
            "http://labrosa.ee.columbia.edu/~dpwe/tmp/train_triplets.txt.zip",
        ],
        512_137_572,
        "307d95b69a8c7aa6dca3e2c078dd0493828991e1861caa3ee7680cb4ee6210e9",
    ),
    "EvalDataYear1MSDWebsite.zip": (
        ["http://millionsongdataset.com/sites/default/files/challenge/EvalDataYear1MSDWebsite.zip"],
        37_077_317,
        "054e4a05e4ad0be391b86c3d47118a27eecc3b7117e3b0f51748142ec84d88ea",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> Path:
    urls, size, digest = FILES[name]
    path = DATA / name
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        for url in urls:
            try:
                print(f"downloading {url}", flush=True)
                with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
                break
            except OSError as e:
                print(f"  failed: {e}", flush=True)
        else:
            sys.exit(f"could not download {name}")
        part.replace(path)
    got_size, got = path.stat().st_size, sha256(path)
    print(f"{name}: {got_size} bytes, sha256 {got}")
    if got_size != size or got != digest:
        sys.exit(f"{name}: expected {size} bytes and sha256 {digest}; refusing the file")
    return path


def main() -> None:
    DATA.mkdir(exist_ok=True)
    for name in FILES:
        fetch(name)


if __name__ == "__main__":
    main()
