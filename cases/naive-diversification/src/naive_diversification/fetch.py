"""Download the Fama-French files listed in the write-up's front matter into data/ and check them.

Default: the V2005, V2005-alt and V2024 files; bytes and sha256 must equal the front matter, a mismatch stops the
script. The four live files of the library, which French replaces every month, are fetched when data/live/ lacks them
(the C7 live rows need them) or on `--live`, which replaces them; their hashes and CRSP release are recorded in
results/live_vintage.json and every live result is labelled with that release.
"""

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

CASE = Path(__file__).resolve().parents[2]
RESULTS = CASE / "results"
ENTRY = re.compile(
    r"- path: (?P<path>\S+)\s+url: (?P<url>\S+)\s+bytes: (?P<bytes>\d+)\s+sha256: (?P<sha256>[0-9a-f]{64})"
)


def manifest() -> list[dict]:
    front = (CASE / "README.md").read_text(encoding="utf-8").split("\n---", 1)[0]
    return [m.groupdict() | {"bytes": int(m["bytes"])} for m in ENTRY.finditer(front)]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, dest: Path, tries: int = 6) -> None:
    # The Wayback Machine answers HTTP 429 under load: back off 5, 10, 20, ... seconds.
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "naive-diversification-reproduction/0.1"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                tmp.write_bytes(r.read())
            tmp.replace(dest)
            return
        except OSError as e:
            if k == tries - 1:
                raise
            wait = 5 * 2**k
            print(f"  {e}; retry in {wait} s")
            time.sleep(wait)


def crsp_release(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        head = z.read(z.namelist()[0])[:300].decode("latin-1")
    m = re.search(r"(\d{6}) CRSP database", head)
    return m.group(1) if m else "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="fetch the live files and record their hashes")
    args = ap.parse_args()
    live = [f for f in manifest() if f["path"].startswith("data/live/")]
    fixed = [f for f in manifest() if not f["path"].startswith("data/live/")]

    if not args.live:
        for f in fixed:
            dest = CASE / f["path"]
            if not (dest.exists() and sha256(dest) == f["sha256"]):
                print(f"downloading {f['url']}")
                download(f["url"], dest)
            got = sha256(dest)
            size = dest.stat().st_size
            if got != f["sha256"] or size != f["bytes"]:
                dest.unlink()
                sys.exit(f"{f['path']}: {size} bytes, sha256 {got}; the write-up expects {f['bytes']} bytes, "
                         f"{f['sha256']}. File removed; the source changed or the download failed.")
            print(f"ok {f['path']} ({size} bytes, release {crsp_release(dest)})")
        if all((CASE / f["path"]).exists() for f in live):
            return

    record = {}
    for f in live:
        dest = CASE / f["path"]
        print(f"downloading {f['url']}")
        download(f["url"], dest)
        got = sha256(dest)
        record[f["path"]] = {"sha256": got, "bytes": dest.stat().st_size, "release": crsp_release(dest),
                             "matches_write_up": got == f["sha256"]}
        print(f"{f['path']}: release {record[f['path']]['release']}, sha256 {got}"
              f"{'' if got == f['sha256'] else ' (differs from the write-up: new monthly release)'}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "live_vintage.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
