"""Download DeepMind's bin packing notebook, check its sha256 and write its 25 public instances to data/instances.json."""

import ast
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/google-deepmind/funsearch/main/bin_packing/bin_packing.ipynb"
SHA256 = "eec45846a8661722addbb856179327cf2ede0bc502e32be4ad58a6ac54e0aca6"
CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"


def public_instances(notebook: bytes) -> dict[str, list[dict]]:
    """The dictionaries assigned to datasets[...] in the notebook, read as literals: nothing from the file is executed."""
    sets = {}
    for cell in json.loads(notebook)["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or "datasets['OR3'] = " not in source:
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
                name = ast.literal_eval(node.targets[0].slice)
                if isinstance(node.value, ast.Dict):
                    sets[name] = list(ast.literal_eval(node.value).values())
    return sets


def main() -> None:
    DATA.mkdir(exist_ok=True)
    path = DATA / "bin_packing.ipynb"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as r:
            path.write_bytes(r.read())
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != SHA256:
        sys.exit(f"{path.name}: sha256 {got}, expected {SHA256}. Delete the file to download it again.")
    sets = public_instances(raw)
    (DATA / "instances.json").write_text(json.dumps(sets), encoding="utf-8")
    print({k: (len(v), v[0]["num_items"], v[0]["capacity"]) for k, v in sets.items()}, "sha256 ok")


if __name__ == "__main__":
    main()
