"""Download the PMLB Feynman metadata and tables and the SRBench ground-truth runs into data/, and check their sha256.

The 16 table hashes and sizes come from the README's file table, the SRBench hash and the manifest hash from its front
matter; each table hash must also equal the git LFS object id in PMLB's pointer file. A mismatch stops the run.
"""

import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"
META = DATA / "pmlb_meta"
TABLES = DATA / "pmlb"
SRBENCH = DATA / "srbench_ground-truth_results.feather"
PMLB_COMMIT = "7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68"
SRBENCH_COMMIT = "2aabbb60dad41d6e5d52779ce134191a874b756c"
RAW = f"https://raw.githubusercontent.com/EpistasisLab/pmlb/{PMLB_COMMIT}/datasets"
MEDIA = f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/{PMLB_COMMIT}/datasets"
TREE = f"https://api.github.com/repos/EpistasisLab/pmlb/git/trees/{PMLB_COMMIT}?recursive=1"
SRBENCH_URL = (f"https://media.githubusercontent.com/media/cavalab/srbench/{SRBENCH_COMMIT}"
               "/results/ground-truth_results.feather")


def readme_hashes():
    """(table name -> (bytes, sha256), SRBench sha256, manifest sha256) as written in the README."""
    text = (CASE / "README.md").read_text(encoding="utf-8")
    tables = {m[0]: (int(m[1].replace(",", "")), m[2])
              for m in re.findall(r"^\| `(feynman_\w+)\.tsv\.gz` \| ([\d,]+) \| `([0-9a-f]{64})` \|$", text, re.M)}
    front = text.split("\n---", 1)[0]
    srb = re.search(r"ground-truth_results\.feather\n\s+licence: .*\n\s+sha256: ([0-9a-f]{64})", front).group(1)
    manifest = re.search(r"sha256: ([0-9a-f]{64})  # manifest", front).group(1)
    return tables, srb, manifest


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _get(url, tries=4):
    req = urllib.request.Request(url, headers={"User-Agent": "elegant-ml reproduction"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def _save(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(_get(url))
        tmp.replace(dest)


def feynman_names():
    """The 119 PMLB Feynman dataset names: from the local metadata if complete, else one GitHub tree call."""
    local = sorted(p.name.removesuffix(".metadata.yaml") for p in META.glob("feynman_*.metadata.yaml"))
    if len(local) == 119:
        return local
    tree = json.loads(_get(TREE))["tree"]
    names = sorted({m.group(1) for t in tree if (m := re.fullmatch(r"datasets/(feynman_\w+)/metadata\.yaml", t["path"]))})
    assert len(names) == 119, len(names)
    return names


def fetch(verbose=True):
    tables, srb_hash, manifest_hash = readme_hashes()
    assert len(tables) == 16, len(tables)
    for name in feynman_names():
        _save(f"{RAW}/{name}/metadata.yaml", META / f"{name}.metadata.yaml")
    lines = []
    for name, (size, want) in sorted(tables.items()):
        pointer = META / f"{name}.pointer"
        _save(f"{RAW}/{name}/{name}.tsv.gz", pointer)
        oid = re.search(r"oid sha256:([0-9a-f]{64})", pointer.read_text()).group(1)
        dest = TABLES / f"{name}.tsv.gz"
        _save(f"{MEDIA}/{name}/{name}.tsv.gz", dest)
        got = sha256(dest)
        if got != want or got != oid or dest.stat().st_size != size:
            raise RuntimeError(f"{dest.name}: sha256 {got}, README {want}, LFS {oid}, {dest.stat().st_size} B")
        lines.append(f"{got}  {dest.name}\n")
        if verbose:
            print(f"{dest.name:28s} {size:>10,d} B  {got}  ok")
    _save(SRBENCH_URL, SRBENCH)
    got = sha256(SRBENCH)
    if got != srb_hash:
        raise RuntimeError(f"{SRBENCH.name}: sha256 {got}, front matter {srb_hash}")
    lines.append(f"{got}  {SRBENCH.name}\n")
    if verbose:
        print(f"{SRBENCH.name:28s} {SRBENCH.stat().st_size:>10,d} B  {got}  ok")
    manifest = "".join(sorted(lines, key=lambda s: s.split("  ", 1)[1].encode()))
    got = hashlib.sha256(manifest.encode()).hexdigest()
    if got != manifest_hash:
        raise RuntimeError(f"manifest sha256 {got}, front matter {manifest_hash}")
    if verbose:
        print(f"manifest of {len(lines)} files: {got}  ok")


if __name__ == "__main__":
    fetch()
