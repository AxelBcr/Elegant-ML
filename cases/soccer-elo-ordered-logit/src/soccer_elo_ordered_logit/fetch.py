"""Download the five data files into data/ and check each sha256 against the write-up's hashes."""

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = DATA / "cache"

# name, url, sha256 (README, Reproduction, Data; the v2.0 hash is also the front matter's)
FILES = [
    ("ISDBv2.0.txt", "https://osf.io/download/239jv/",
     "57d5d92b3cfdfdffaec8d9b53e6f349907cad580390140d3a246090fe1662eae"),
    ("ISDBv1.0.txt", "https://osf.io/download/9ckzn/",
     "d036ac816ed48c2a1c7105e0f4c75fca391b99ea277b5f48fa0170e3208d2b37"),
    ("Prediction_set_real_outcomes.xlsx", "https://osf.io/download/pefa8/",
     "9a6916025ec5e7228b806ad79fc7986b71ff9c4d42d2590f24db6dc7f17e11d3"),
    ("Hubacek_predictions_20170330.xlsx", "https://osf.io/download/bh587/",
     "55a46667ecef6ff44ae7ecda759bd2b8528d86952ac58f7205014a76c1993cc2"),
    ("Constantinou_predictions_(Team_ACC).xlsx", "https://osf.io/download/rm4h5/",
     "b64c1f162207db7a71139fe73c2cf5e580adf23958961512ca0b56bff4adeba2"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    DATA.mkdir(exist_ok=True)
    for name, url, expected in FILES:
        path = DATA / name
        if not path.exists():
            print(f"downloading {name} from {url}", flush=True)
            tmp = path.with_suffix(path.suffix + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": "elegant-ml-case/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.replace(path)
        got = sha256(path)
        if got != expected:
            sys.exit(f"{name}: sha256 {got} differs from the expected {expected}; delete the file and rerun")
        print(f"{name}: {path.stat().st_size:,} bytes, sha256 {got} ok")


if __name__ == "__main__":
    main()
