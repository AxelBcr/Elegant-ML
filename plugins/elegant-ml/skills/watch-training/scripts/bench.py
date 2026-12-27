# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scikit-learn"]
# ///
"""Does watch.py name what is wrong with a training? Healthy and sabotaged runs of a small network and of boosted trees.

    uv run bench.py dev     development seeds, prints the table
    uv run bench.py test    fresh seeds, prints the table and writes bench.csv

The rule, written before the first run:
- The network reads scikit-learn's digits; the trees say whether homes of a Californian block cost more than the median.
  Width, rate, batch, schedule and length are drawn for each run, and so is the moment of a fault that starts midway.
- A sabotaged run is such a draw with one fault planted. Caught: one of the alarms named beside the fault fires, at the
  step where the fault starts or later. For a run limited by its size, its length or its data: the next trial is right.
- False alarm: any alarm on a healthy run, and any alarm that fires before its fault has started.
- The thresholds of watch.py are tuned on the dev seeds alone. The test seeds serve once, after the last change to them.
  A first test, seeds 1000 and up, gave a false "a group is missed" on 7 of 40 healthy networks: the alarm now needs two
  evaluations in a row, and the published test uses seeds 2000 and up.
"""

import os
import sys

os.environ |= {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}  # read by numpy at import

import csv
import tempfile
import time
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.datasets import fetch_california_housing, load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import watch

NETWORK = {
    "rate 100 times too high": {"loss_grew", "not_finite", "no_progress"},
    "rate 1000 times too low": {"no_progress"},
    "shuffled labels": {"no_progress", "overfitting"},
    "NaN in a batch": {"not_finite"},
    "40 training examples": {"overfitting", "data"},
    "rate collapses early": {"rate_collapsed"},
    "steps 3 to 5 times slower": {"slower"},
    "one batch 100 times too bright": {"gradient_jump"},
    "last layer starts 30 times too large": {"odd_start"},
    "one class nearly absent": {"missed_group"},
    "answer copied in a column, rival too": {"telling_column"},
    "copies on both sides of the split": {"copied"},
    "3 hidden units": {"fit"},
    "stopped at a tenth of the run": {"fit"},
}
TREES = {
    "a region nearly absent": {"missed_group"},
    "answer copied in a column, rival too": {"telling_column"},
    "copies on both sides of the split": {"copied"},
    "trees without limits": {"overfitting", "overconfident"},
    "stopped at 10 trees": {"fit"},
}
MIDWAY = {"NaN in a batch", "rate collapses early", "steps 3 to 5 times slower", "one batch 100 times too bright"}


def digits(rng, fault):
    x, y = load_digits(return_X_y=True)
    order = rng.permutation(len(y))
    x, y = x[order] / 16, y[order]
    if fault == "copies on both sides of the split":
        x[:180], y[:180] = np.clip(x[-180:] + rng.normal(0, 0.03, (180, 64)), 0, 1), y[-180:]
    if fault == "shuffled labels":
        y = rng.permutation(y)
    if fault == "answer copied in a column, rival too":
        x = np.hstack([x, (rng.permutation(10)[y] + rng.normal(0, 0.1, len(y)))[:, None] / 3])
    data = {"x": x[:-360], "y": y[:-360], "x_val": x[-360:], "y_val": y[-360:]}
    keep = np.arange(len(data["y"]))
    if fault == "40 training examples":
        keep = keep[:40]
    if fault == "one class nearly absent":
        keep = np.delete(keep, np.flatnonzero(data["y"] == rng.integers(10))[4:])
    return data | {"x": data["x"][keep], "y": data["y"][keep]}


def homes(rng, fault):
    table = fetch_california_housing()
    rows = rng.choice(len(table.target), 4000, replace=False)
    x, y = table.data[rows], (table.target[rows] > np.median(table.target)).astype(int)
    if fault == "copies on both sides of the split":
        x[:300], y[:300] = x[-300:], y[-300:]
    region = np.where(x[:, 6] > 36, "north ", "south ").astype(object) + np.where(x[:, 7] > -119.5, "inland", "coast")
    if fault == "answer copied in a column, rival too":
        x = np.hstack([x, (y + rng.normal(0, 0.1, len(y)))[:, None]])
    keep = np.arange(3000)
    if fault == "a region nearly absent":  # and prices follow another rule there
        y = np.where(region == "north coast", 1 - y, y)
        keep = np.delete(keep, np.flatnonzero(region[:3000] == "north coast")[5:])
    return {"x": x[keep], "y": y[keep], "x_val": x[3000:], "y_val": y[3000:], "groups": region[3000:]}


def train_network(path, data, rng, fault=None):
    """One run, logged to `path`; returns the share of the run where the fault starts."""
    x, y, x_val, y_val = (data[key] for key in ("x", "y", "x_val", "y_val"))
    width = 3 if fault == "3 hidden units" else int(rng.choice([16, 32, 64, 128]))
    peak = 10 ** rng.uniform(-2, -1)
    batch = int(rng.choice([16, 32, 64, 128]))
    schedule = rng.choice(["constant", "cosine", "warmup then linear"])
    steps = int(rng.integers(10, 26)) * 1437 // batch
    if fault == "stopped at a tenth of the run":
        steps = max(40, steps // 10)
    start = rng.uniform(0.2, 0.6) if fault in MIDWAY else 0.0
    slowdown = rng.uniform(3, 5)
    peak *= {"rate 100 times too high": 100, "rate 1000 times too low": 0.001}.get(fault, 1)

    rival = ("nearest neighbour", KNeighborsClassifier(1).fit(x, y).predict(x_val))
    run = watch.Run(path, y_val, steps=steps, classes=range(10), rival=rival, groups=data.get("groups"))
    run.check(x, y, x_val)
    weights = [rng.normal(0, (2 / x.shape[1]) ** 0.5, (x.shape[1], width)), np.zeros(width)]
    weights += [rng.normal(0, width**-0.5, (width, 10)), np.zeros(10)]
    if fault == "last layer starts 30 times too large":
        weights[2] *= 30
    speeds = [np.zeros_like(w) for w in weights]
    durations = []
    for step in range(1, steps + 1):
        began, share = time.perf_counter(), step / steps
        lr = peak * {"constant": 1, "cosine": (1 + np.cos(np.pi * share)) / 2}.get(schedule, min(10 * share, 1 - share))
        started = share >= start
        if fault == "rate collapses early" and started:
            lr = peak * 1e-4
        rows = rng.integers(0, len(y), batch)
        inputs = x[rows]
        if started and (step - 1) / steps < start:
            if fault == "NaN in a batch":
                inputs[0, 0] = np.nan
            if fault == "one batch 100 times too bright":
                inputs = 100 * inputs
        loss, gradients = slopes(weights, inputs, y[rows])
        for w, speed, gradient in zip(weights, speeds, gradients):
            speed *= 0.9
            speed -= lr * gradient
            w += speed
        if fault == "steps 3 to 5 times slower" and started:
            while time.perf_counter() < began + slowdown * median(durations):
                pass
        elif len(durations) < 100:
            durations.append(time.perf_counter() - began)
        norm = sum((g**2).sum() for g in gradients) ** 0.5
        run.step(loss=loss, grad_norm=norm, lr=lr, examples=step * batch)
        if step % (steps // 20) == 0:
            run.eval(predict(weights, x_val), train=(predict(weights, x), y))
    run.end()
    return start


def train_trees(path, data, rng, fault=None):
    x, y, x_val, y_val = (data[key] for key in ("x", "y", "x_val", "y_val"))
    trees = 10 if fault == "stopped at 10 trees" else int(rng.integers(120, 260))
    shape = {"learning_rate": rng.uniform(0.04, 0.1), "max_leaf_nodes": int(rng.choice([7, 15])), "min_samples_leaf": 30}
    if fault == "trees without limits":
        shape = {"learning_rate": 0.4, "max_leaf_nodes": 127, "min_samples_leaf": 2}
    linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(x, y)
    run = watch.Run(
        path, y_val, steps=trees, unit="tree", classes=["cheaper", "dearer"], groups=data.get("groups"),
        rival=("linear model", linear.predict(x_val)),
    )
    run.check(x, y, x_val)
    model = HistGradientBoostingClassifier(max_iter=trees, early_stopping=False, **shape).fit(x, y)
    stages = zip(model.staged_predict_proba(x), model.staged_predict_proba(x_val))
    for tree, (scores, scores_val) in enumerate(stages, 1):
        run.step(loss=watch.losses(y, scores).mean())
        if tree % max(1, trees // 20) == 0:
            run.eval(scores_val, train=(scores, y))
    run.end()
    return 0.0


def predict(weights, x):
    scores = np.maximum(x @ weights[0] + weights[1], 0) @ weights[2] + weights[3]
    scores = np.exp(scores - scores.max(1, keepdims=True))
    return scores / scores.sum(1, keepdims=True)


def slopes(weights, x, y):
    hidden = np.maximum(x @ weights[0] + weights[1], 0)
    error = predict(weights, x)
    loss = -np.log(np.maximum(error[np.arange(len(y)), y], 1e-300)).mean()
    error[np.arange(len(y)), y] -= 1
    error /= len(y)
    back = (error @ weights[2].T) * (hidden > 0)
    return loss, [x.T @ back, back.sum(0), hidden.T @ error, error.sum(0)]


FAMILIES = {"network": (NETWORK, digits, train_network), "trees": (TREES, homes, train_trees)}


def judge(path, start, right):
    log = watch.read(path)
    fired = {alarm["rule"]: alarm["step"] / watch.total(log) for alarm in watch.alarms(log)}
    trial = watch.next_trial(log["evals"][-1])
    caught = [share for rule, share in fired.items() if rule in right and share >= start]
    if trial in right:
        caught.append(1.0)
    return {
        "start": start,
        "caught": min(caught, default=None),
        "false": [rule for rule, share in fired.items() if not right or share < start],
        "fired": list(fired),
        "trial": trial,
        "close": abs(log["evals"][-1]["gap"][0]) <= log["evals"][-1]["gap"][1] if "gap" in log["evals"][-1] else None,
        "error": log["evals"][-1]["val_error"],
    }


def main(part):
    test = part == "test"
    np.seterr(all="ignore")
    table = []
    for family, (faults, load, train) in FAMILIES.items():
        for number, (fault, right) in enumerate({None: set(), **faults}.items()):
            count = (40 if fault is None else 10) if test else (20 if fault is None else 5)
            runs = []
            for i in range(count):
                rng = np.random.default_rng((2000 if test else 0) + 50 * number + i)
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "run.jsonl"
                    runs.append(judge(path, train(path, load(rng, fault), rng, fault), right))
            caught = [r for r in runs if r["caught"] is not None]
            table.append(
                {
                    "family": family,
                    "runs planted with": fault or "nothing (healthy)",
                    "runs": count,
                    "caught": len(caught) if fault else "",
                    "caught at": f"{median(r['caught'] for r in caught):.0%}" if caught else "",
                    "runs with a false alarm": sum(bool(r["false"]) for r in runs),
                    "alarms fired": ", ".join(f"{k} {n}" for k, n in Counter(a for r in runs for a in r["fired"]).most_common()),
                    "next trial": ", ".join(f"{k} {n}" for k, n in Counter(r["trial"] for r in runs).most_common()),
                    "gap to the rival within the noise": sum(bool(r["close"]) for r in runs),
                }
            )
            print(*table[-1].values(), sep="  |  ", flush=True)
    if test:
        with Path(__file__).with_name("bench.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main(sys.argv[1])
