"""Download the source's four evaluation files into data/ and check their sha256 (the run works without them)."""

import hashlib
import sys
import urllib.request

from .problems import DATA

BASE = ("https://raw.githubusercontent.com/TamaraGrossmann/FEM-vs-PINNs/"
        "f295ec6bb4b746e0029bff5b5f512fb949603256/Eval_Points/")
FILES = {  # local name: (path in the repository, sha256), as in the write-up's Data table
    "1D_Poisson_eval-points.json": (
        "1D_Poisson_eval-points.json", "2c294aa563f820ba8efaf171285fb53fa02c92c636b8cfab9cb1a86cba21749d"),
    "2D_Poisson_eval-points.json": (
        "2D_Poisson_eval-points.json", "beba44ffe9431dd4f75ab4b35d67d7afcca2df63841e6b1cdd9a70ed01779083"),
    "1D_Allen-Cahn__eval_coordinates.json": (
        "1D_Allen-Cahn/eval_coordinates.json", "ff9e6155223a85968ddc5d584849e02250b3d446593b71596f90c1dbc72a6e6a"),
    "1D_Allen-Cahn__eval_solution_mat.json": (
        "1D_Allen-Cahn/eval_solution_mat.json", "a1716df61794fbb0d8244d921bab57a6e366013975cc0dbae0cad720a6405c74"),
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    DATA.mkdir(exist_ok=True)
    bad = []
    for name, (remote, want) in FILES.items():
        path = DATA / name
        if not path.exists():
            print(f"downloading {remote}")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(BASE + remote, tmp)
            tmp.replace(path)
        got = sha256(path)
        print(f"{name}: {path.stat().st_size} bytes, sha256 {got}")
        if got != want:
            bad.append(name)
    if bad:
        sys.exit(f"sha256 mismatch for {bad}; delete them from data/ to download again")
    print("all four sha256 match the write-up")


if __name__ == "__main__":
    main()
