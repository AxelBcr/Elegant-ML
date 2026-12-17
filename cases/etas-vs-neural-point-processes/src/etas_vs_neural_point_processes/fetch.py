"""Download the 15 EarthquakeNPP files into data/ and check their sha256 (the table in the write-up's Data section)."""

import hashlib
import time
import urllib.request
from pathlib import Path

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"
COMMIT = "26d18048e1ca8ff2b02c7016b993de48ed0760f5"
RAW = f"https://raw.githubusercontent.com/ss15859/EarthquakeNPP/{COMMIT}/"

# (file in data/, path in the repository, sha256)
FILES = [
    ("SanJac_catalog.csv", "Datasets/QTM/SanJac_catalog.csv",
     "611c18758e2e3b5f7dd703d86ccbbd8b49eff06fe1a2fede2943c807475c877f"),
    ("SanJac_shape.npy", "Datasets/QTM/SanJac_shape.npy",
     "49aadf8446ec49e3a79551212959bda3f208e3b7ffd5a648cd09bbcf3b637a17"),
    ("SCEDC_catalog.csv", "Datasets/SCEDC/SCEDC_catalog.csv",
     "6893ee79594672caf5a0629e59804b01e29177cd0f369a0aeb007a44962bb2b8"),
    ("SCEDC_shape.npy", "Datasets/SCEDC/SCEDC_shape.npy",
     "cef0c4dc75c897f6c3f134dab2c22e0928614b94f9ec157feaddbc357e29ffc2"),
    ("out_metrics.csv", "Experiments/out_metrics.csv",
     "f53a72b106017be272fe14d89d9c26c3f14cbee8630865ed9317b3e91befb1dd"),
    ("source_etas/SanJac_10/parameters_0.json", "Experiments/ETAS/output_data_SanJac_10/parameters_0.json",
     "c02fb77f62e471eebc5c818d46f915657bdcb719b835a5ac5ffbdb6ef032ffe6"),
    ("source_etas/SanJac_10/ll_scores.json", "Experiments/ETAS/output_data_SanJac_10/ll_scores.json",
     "be808794ab7c2b064e6953e3d0ef6ff9bb41e59f284cbcebacbdc3452b070ebe"),
    ("source_etas/SanJac_10/augmented_catalog.csv", "Experiments/ETAS/output_data_SanJac_10/augmented_catalog.csv",
     "69695fbafe4e05ad3eeabb47a3141e30898ce1dad82bd45c587c07a12c026fdd"),
    ("source_etas/SCEDC_30/parameters_0.json", "Experiments/ETAS/output_data_SCEDC_30/parameters_0.json",
     "5b34c0d9db80682e6852aae2646d824c1554c650facd7c4a7cdc2ffbf647fdd9"),
    ("source_etas/SCEDC_30/ll_scores.json", "Experiments/ETAS/output_data_SCEDC_30/ll_scores.json",
     "0d1dce5bdab230e37a48375e4a4e9f247ff7f2ee27539dea1773e96af1b8b77c"),
    ("source_etas/SCEDC_30/augmented_catalog.csv", "Experiments/ETAS/output_data_SCEDC_30/augmented_catalog.csv",
     "3dc277520cd1d1453c1a5ba99ca1bc2ab5b16472859c45f8987cdecd4589132c"),
    ("source_etas/config/SanJac_10.json", "Experiments/ETAS/config/SanJac_10.json",
     "1a5108b210ac486c521d1453fd7e1a7ef147d3679ba8c8974c4404f46e24dc69"),
    ("source_etas/config/SCEDC_30.json", "Experiments/ETAS/config/SCEDC_30.json",
     "80f24a551bd1ce78fdff7441f8492b71fa09ab2ce1c413e2d67aa37167b15dde"),
    ("WHITE_catalog.csv", "Datasets/WHITE/WHITE_catalog.csv",
     "b5cbd405e9678f0b9cfd3091923460a23633d1b2888f3f297227f0ddaa86666c"),
    ("WHITE_shape.npy", "Datasets/WHITE/WHITE_shape.npy",
     "d52ebad7d658a5d76402fe3ea8428df01d04111df279a5417fa86c72b9623fef"),
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _download(url, dest, tries=3):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "elegant-ml reproduction"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                dest.write_bytes(r.read())
            return
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def fetch(verbose=True):
    """Download missing files; refuse any hash mismatch."""
    for name, repo_path, expected in FILES:
        dest = DATA / name
        if not dest.exists():
            _download(RAW + repo_path, dest)
        h = sha256(dest)
        if h != expected:
            raise RuntimeError(f"sha256 mismatch for data/{name}: {h}, expected {expected}")
        if verbose:
            print(f"data/{name:46s} {dest.stat().st_size:>11,d} B  {h}  ok")


if __name__ == "__main__":
    fetch()
