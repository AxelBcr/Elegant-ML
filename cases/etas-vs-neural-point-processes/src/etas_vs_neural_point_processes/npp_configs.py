"""Write the pod's configs (npp/configs/) from the source configs of the AutoSTPP fork, by line substitution.

    uv run python -m etas_vs_neural_point_processes.npp_configs

Each new file differs from its source config only in the keys the write-up's RunPod section names: the three names
that set output locations, ``catalog.path``, ``model.init_args.learning_rate`` and ``trainer.max_epochs``.
"""

import re

from .clean import write_scedc_clean
from .fetch import CASE, DATA, _download

AUTOSTPP_COMMIT = "e3526bd0a875f7c3be24592817a7b648766c424f"
RAW = f"https://raw.githubusercontent.com/ss15859/AutoSTPP/{AUTOSTPP_COMMIT}/configs/"
SOURCE_DIR = DATA / "npp_source_configs"
OUT_DIR = CASE / "npp" / "configs"
SEEDS = (1553, 1554, 1555)
CHANGEABLE = ("experiment", "name", "path", "learning_rate", "max_epochs")


def _plan():
    """(new config, source config, substitutions)."""
    jobs = []
    for model in ("deep", "autoint"):
        for seed in SEEDS:
            jobs.append((f"SCEDC_30c_{model}_stpp_seed_{seed}", f"SCEDC_30_{model}_stpp_seed_{seed}",
                         {"path": "../../Datasets/SCEDC/SCEDC_30_clean.csv"}))
    for lr, tag in ((0.001, "0p001"), (0.004, "0p004"), (0.01, "0p01")):
        jobs.append((f"SanJac_10_lr{tag}_autoint_stpp_seed_1553", "SanJac_10_autoint_stpp_seed_1553",
                     {"learning_rate": lr}))
    for lr, tag in ((0.001, "0p001"), (0.01, "0p01")):
        for seed in (1554, 1555):
            jobs.append((f"SanJac_10_lr{tag}_autoint_stpp_seed_{seed}", f"SanJac_10_autoint_stpp_seed_{seed}",
                         {"learning_rate": lr}))
    for model in ("deep", "autoint"):
        jobs.append((f"SanJac_10_smoke_{model}_stpp_seed_1553", f"SanJac_10_{model}_stpp_seed_1553",
                     {"max_epochs": 1}))
    return jobs


def source_text(name):
    path = SOURCE_DIR / f"{name}.yaml"
    if not path.exists():
        _download(RAW + f"{name}.yaml", path)
    return path.read_text(encoding="utf-8")


def rewrite(text, stem, subs):
    out = []
    for line in text.splitlines():
        m = re.match(r"^(\s*)(experiment|name|path|learning_rate|max_epochs):\s*(.*)$", line)
        if m:
            indent, key, _ = m.groups()
            if key in ("experiment", "name"):
                line = f"{indent}{key}: {stem}"
            elif key in subs:
                line = f"{indent}{key}: {subs[key]}"
        out.append(line)
    return "\n".join(out) + "\n"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stem, src, subs in _plan():
        (OUT_DIR / f"{stem}.yaml").write_text(rewrite(source_text(src), stem, subs), encoding="utf-8", newline="\n")
    p = write_scedc_clean()
    print(f"{len(_plan())} configs in {OUT_DIR}; {p}")


if __name__ == "__main__":
    main()
