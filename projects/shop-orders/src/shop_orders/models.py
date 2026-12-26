"""Versions of the rule: training, gate, birth record, way back."""

import hashlib
import json
import subprocess
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import data, rule, store, watch
from .data import Refused

GATE = 40  # evenings that judge a candidate, about seven weeks


def current(state: Path) -> dict:
    folder = state / "models"
    try:
        return json.loads((folder / f"{(folder / 'current').read_text()}.json").read_text())
    except (OSError, ValueError) as why:
        raise Refused(f"no usable model in {folder}: run `uv run shop train`") from why


def candidate(sales: pd.DataFrame) -> tuple[dict, int]:
    """A rule tuned on everything before the last GATE evenings of known cost, and the row of the first of these."""
    first = len(sales) - rule.LEAD - GATE
    return rule.tune(sales.to_numpy()[:first + 1]), first


def train(state: Path) -> str:
    """Contract, training, gate. Returns the message of a new version; raises Refused when the one in use stays."""
    data.check_raw()
    with closing(store.connect(state)) as db:
        sales = store.history(db)
    try:
        in_use = current(state)
    except Refused:
        in_use = None
    new = len(sales) if in_use is None else int((sales.index > in_use["seen_to"]).sum())
    if new < GATE + rule.LEAD:
        raise Refused(f"too few rows to tell: {new} evenings since version {in_use['version']}, "
                      f"{GATE + rule.LEAD} needed; it stays in use")

    tuned, first = candidate(sales)
    values = sales.to_numpy()
    training = values[:first + 1]
    rank = watch.ranking(rule.levels(training[:-rule.LEAD], **tuned), rule.need(training[tuned["window"] - 1:]))
    if not rank >= watch.RANKING:
        raise Refused(f"gate: training sales do not follow their own past (ranking {rank:.2f}, at least "
                      f"{watch.RANKING} needed); the model in use stays")

    rivals = {"candidate": tuned, "rule of thumb": rule.THUMB}
    if in_use:
        rivals["in use"] = {name: in_use[name] for name in rule.THUMB}
    cost = {name: int(rule.costs(rule.levels(values[first + 1 - r["window"]:-rule.LEAD], **r), values[first:]).sum())
            for name, r in rivals.items()}
    scores = ", ".join(f"{name} {total:,}" for name, total in cost.items())
    if cost["candidate"] >= cost["rule of thumb"] or cost["candidate"] > cost.get("in use", cost["candidate"]):
        raise Refused(f"gate: cost over the last {GATE} evenings: {scores}; the model in use stays")

    folder = state / "models"
    folder.mkdir(exist_ok=True)
    version = 1 + max((int(file.stem) for file in folder.glob("*.json")), default=0)
    record = {"version": version, **tuned, "made": datetime.now().isoformat(timespec="seconds"), "commit": commit(),
              "data_sha256": hashlib.sha256(sales.iloc[:first + 1].to_csv(lineterminator="\n").encode()).hexdigest(),
              "trained_on": [sales.index[0], sales.index[first]], "seen_to": sales.index[-1],
              "gate_cost": cost, "replaces": in_use and in_use["version"],
              "average": sales.iloc[:first + 1].mean().round(3).to_dict()}
    (folder / f"{version}.json").write_text(json.dumps(record, indent=1))
    (folder / "current").write_text(str(version))
    return (f"version {version} in use: keep {tuned['cover']:g} average days, measured over {tuned['window']} days "
            f"(gate cost: {scores})")


def back(state: Path) -> str:
    """Return to the version that the one in use replaced."""
    in_use = current(state)
    if not in_use["replaces"]:
        raise Refused(f"version {in_use['version']} replaced nothing: there is no way further back")
    (state / "models" / "current").write_text(str(in_use["replaces"]))
    return f"version {in_use['replaces']} in use again"


def commit() -> str:
    """The code commit, marked when files of this project differ from it."""
    here = Path(__file__).resolve().parents[2]
    try:
        head, changed = (subprocess.run(["git", *command], cwd=here, capture_output=True, text=True, check=True).stdout
                         for command in (["rev-parse", "HEAD"], ["status", "--porcelain", "."]))
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head.strip() + (" with local changes" if changed else "")
