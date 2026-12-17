"""Download every input file into data/ and check its sha256; a mismatch stops the run.

Run: uv run python -m temperature_scaling_calibration.fetch
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parents[2]
DATA = CASE_DIR / "data"

LOGITS_URL = (
    "https://media.githubusercontent.com/media/markus93/NN_calibration/"
    "e123739b05575c1807aa1967c5a39581a097d578/logits/probs_{name}_logits.p"
)
ZOO_URL = "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/{file}"
CIFAR101_URL = (
    "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/"
    "d9982abb0bfc4846b8d13a11e66b887d946205d0/datasets/{file}"
)

# Arm G: (name, bytes, sha256); the front-matter hash is the sha256 of their manifest.
LOGITS = [
    ("densenet40_c100", 6_120_341, "1af41c11e73417d4c9d30209863cbf025ea94057b520c45056e645ba2c27cd91"),
    ("densenet40_c10", 720_341, "4d23b6ba266f62fc3dddb702dc74b7d629f7a6615b9e304904cee93a6992c1d5"),
    ("lenet5_c100", 6_120_341, "56092c244c07fc1277f0cfaa5119014f26f198e5ded2629d88afb86243a428a9"),
    ("lenet5_c10", 720_341, "02fafb7c9f39bd0a67088397fc3ebe9a8dab1c55c68c332cbdec366f1a2ea999"),
    ("resnet110_SD_c100", 6_120_341, "d5180c857c34a13a9bc313e57c1e25ddbc9e94e07c198720df7b6ba9984c057e"),
    ("resnet110_SD_c10", 720_341, "fcf918831f14e717d15ea9b6734e942568eb1b3ad018f3781feb8c4d785a8d86"),
    ("resnet110_c100", 6_100_384, "e71843159b034e659ed6fb77ae852dce3fd3cc3ac63d3a6c9e25a400e25f8673"),
    ("resnet110_c10", 685_390, "507807023684f463ceea252f8760ece30643b64e5da89152f9950f7e98e9ea3e"),
    ("resnet152_SD_SVHN", 1_537_877, "07885c00646efcc1bc9b6f486806d8c50c3213a70f3cf7b58d658fc1b2c0ed35"),
    ("resnet_wide32_c100", 6_120_341, "dfbc5525227cf89ab2f0c34d6b52f16a6f7a89bf1403b4a25078796d1ab8621c"),
    ("resnet_wide32_c10", 720_341, "1d3732dbd8480ee8dc1e5ce7e1ae9a3d47afa26e96071c286ae4e26818bd330a"),
]
MANIFEST_SHA256 = "12cea18e37d6f6ade39e503f1e4955a96332ff285e774a457fe3245ec78c7cda"

# Arm Z weights (chenyaofo, BSD-3-Clause): (file, bytes, sha256).
ZOO = [
    ("cifar10_resnet20-4118986f.pt", 1_139_055, "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8"),
    ("cifar10_resnet32-ef93fc4d.pt", 1_944_567, "ef93fc4d3ea83c08d75bfd6fc31af56047cfa241608c9ba3a1f6dc11cca20dd9"),
    ("cifar10_resnet44-2a3cabcb.pt", 2_750_015, "2a3cabcbd9a591071cab99c0bcb6aa4f9baf3f73a43e6c2f67aa3ac18342388d"),
    ("cifar10_resnet56-187c023a.pt", 3_555_463, "187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b"),
    ("cifar100_resnet20-23dac2f1.pt", 1_162_479, "23dac2f1bc53fd65b9fd0bd30a46f91ab39fa16505430cc7999662237598209d"),
    ("cifar100_resnet32-84213ce6.pt", 1_967_991, "84213ce69c556d1e3b983dc13d154a92d4132113592eae55215a656f62bfb896"),
    ("cifar100_resnet44-ffe32858.pt", 2_773_439, "ffe32858c8e3c3b92ab8cb7b928dc7145f904991734f25f3718c9e080f06f2dc"),
    ("cifar100_resnet56-f2eff4c8.pt", 3_578_887, "f2eff4c8461ca1e0d39af83a65f7243bf7d29ec421efee3064bcee93a3caaa73"),
]

# Images: (subdir, file, url, bytes, sha256).
IMAGES = [
    ("cifar", "cifar-10-python.tar.gz", "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
     170_498_071, "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"),
    ("cifar", "cifar-100-python.tar.gz", "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
     169_001_437, "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7"),
    ("cifar10_1", "cifar10.1_v6_data.npy", CIFAR101_URL.format(file="cifar10.1_v6_data.npy"),
     6_144_128, "2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6"),
    ("cifar10_1", "cifar10.1_v6_labels.npy", CIFAR101_URL.format(file="cifar10.1_v6_labels.npy"),
     8_128, "ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448"),
]


def logit_file(name: str) -> str:
    return f"probs_{name}_logits.p"


def all_files() -> list[tuple[Path, str, int, str]]:
    """Every input as (path, url, bytes, sha256)."""
    out = [(DATA / "logits" / logit_file(n), LOGITS_URL.format(name=n), b, h) for n, b, h in LOGITS]
    out += [(DATA / "zoo" / f, ZOO_URL.format(file=f), b, h) for f, b, h in ZOO]
    out += [(DATA / d / f, u, b, h) for d, f, u, b, h in IMAGES]
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, sha256: str) -> None:
    got = sha256_of(path)
    if got != sha256:
        raise ValueError(f"sha256 mismatch for {path.name}: expected {sha256}, got {got}")


def manifest_sha256() -> str:
    rows = sorted((logit_file(n).encode(), h) for n, _, h in LOGITS)
    return hashlib.sha256("".join(f"{h}  {f.decode()}\n" for f, h in rows).encode()).hexdigest()


def download(url: str, dest: Path, sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "elegant-ml-case/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    try:
        verify(tmp, sha256)
    except ValueError:
        tmp.unlink()
        raise
    os.replace(tmp, dest)


def main() -> int:
    if manifest_sha256() != MANIFEST_SHA256:
        raise ValueError("the logit table does not reproduce the front-matter manifest hash")
    missing = [(p, u, h) for p, u, _, h in all_files() if not p.exists()]

    def get(item):
        path, url, sha = item
        download(url, path, sha)
        return path

    # The CIFAR server sends about 100 KB/s per connection, so the downloads run side by side.
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path in pool.map(get, missing):
            print(f"downloaded {path.relative_to(CASE_DIR)}", flush=True)
    for path, url, nbytes, sha in all_files():
        if path.stat().st_size != nbytes:
            raise ValueError(f"size mismatch for {path.name}: expected {nbytes}, got {path.stat().st_size}")
        verify(path, sha)
        print(f"ok  {sha}  {path.relative_to(CASE_DIR).as_posix()}")
    print(f"manifest sha256 of the 11 logit files: {MANIFEST_SHA256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
