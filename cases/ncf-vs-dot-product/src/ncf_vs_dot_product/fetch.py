"""Download the four data files into data/ and check each sha256 and the manifest hash of the write-up.

The manifest is one line per file, `<sha256>  <file name>\\n`, sorted by file name in byte order; its sha256 is the
`sha256:` field of the README front matter. GroupLens' TLS chain needs the certifi CA bundle.
"""

import hashlib
import re
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"
NCF = ("https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/"
       "4aab159e81c44b062c091bdaed0ab54ac632371f/Data/")
FILES = {
    "ml-1m.test.negative": (NCF + "ml-1m.test.negative",
                            "127853228a76b7d21c0481e8ef8d00dd009cd5c88670dbdd9e9debfdb9f93de4"),
    "ml-1m.test.rating": (NCF + "ml-1m.test.rating",
                          "231ae11eb060b643a8c58c063cd17ffc743b54f569afb073d1abb6cf126b88b5"),
    "ml-1m.train.rating": (NCF + "ml-1m.train.rating",
                           "7fb2920a6977c7e6f16517e76ffabebca7b5558a8189436e2c37bbb824532cd7"),
    "ml-1m.zip": ("https://files.grouplens.org/datasets/movielens/ml-1m.zip",
                  "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_sha256() -> str:
    lines = "".join(f"{FILES[name][1]}  {name}\n" for name in sorted(FILES, key=lambda s: s.encode()))
    return hashlib.sha256(lines.encode()).hexdigest()


def front_matter_sha256() -> str:
    text = (CASE / "README.md").read_text(encoding="utf-8")
    return re.search(r"^\s*sha256:\s*([0-9a-f]{64})\b", text, re.M).group(1)


def main() -> None:
    if manifest_sha256() != front_matter_sha256():
        sys.exit("the file hashes in fetch.py do not match the manifest hash of the README front matter")
    DATA.mkdir(exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())
    for name, (url, want) in FILES.items():
        path = DATA / name
        if not path.exists():
            print(f"downloading {url}")
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, context=context) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(path)
        got = sha256(path)
        print(f"{name}: {path.stat().st_size} bytes, sha256 {got}")
        if got != want:
            sys.exit(f"sha256 mismatch for {name}: expected {want}; delete {path} to download again")
    print(f"all four files match; manifest sha256 {manifest_sha256()} (README front matter)")


if __name__ == "__main__":
    main()
