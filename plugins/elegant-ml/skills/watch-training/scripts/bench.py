# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scikit-learn"]
# ///
"""Does watch.py catch a training that goes wrong? Healthy and sabotaged runs of a small network on the digits.

    uv run bench.py dev     development seeds, prints the table
    uv run bench.py test    fresh seeds, prints the table and writes bench.csv

The rule, written before the first run:
- A healthy run draws its width, learning rate, batch size, schedule and length from the ranges in `train`.
- A sabotaged run is such a draw with one fault of FAULTS planted, at a drawn moment for the faults that start midway.
- Caught: one of the alarms named beside the fault fires, at the step where the fault starts or later.
- False alarm: any alarm on a healthy run, and any alarm that fires before its fault has started.
- The thresholds of watch.py are tuned on the dev seeds alone (below 1000). The test seeds (1000 to 1039: 20 healthy
  runs, then 20 sabotaged ones) serve once, after the last change to the thresholds.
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
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier

import watch

FAULTS = {
    "rate 100 times too high": {"loss_grew", "not_finite", "no_progress"},
    "rate 1000 times too low": {"no_progress"},
    "shuffled labels": {"no_progress", "overfitting"},
    "label leaked into the inputs": {"too_good"},
    "NaN in a batch": {"not_finite"},
    "40 training examples": {"overfitting"},
    "rate collapses early": {"rate_collapsed"},
    "steps 3 to 5 times slower": {"slower"},
    "one batch 100 times too bright": {"gradient_jump"},
    "last layer starts 30 times too large": {"odd_start"},
}
MIDWAY = {
    "NaN in a batch",
    "rate collapses early",
    "steps 3 to 5 times slower",
    "one batch 100 times too bright",
}


def train(seed, fault, path):
    """One run, logged to `path`; returns the share of the run where the fault starts."""
    rng = np.random.default_rng(seed)
    images, labels = load_digits(return_X_y=True)
    images = images / 16
    order = rng.permutation(len(labels))
    images, labels = images[order], labels[order]
    if fault == "shuffled labels":
        labels = rng.permutation(labels)
    pictures = images[-360:]
    if fault == "label leaked into the inputs":
        images = np.hstack([images, np.eye(10)[labels]])
    x, y, x_val, y_val = images[:-360], labels[:-360], images[-360:], labels[-360:]
    if fault == "40 training examples":
        x, y = x[:40], y[:40]

    width = int(rng.choice([16, 32, 64, 128]))
    peak = 10 ** rng.uniform(-2, -1)
    batch = int(rng.choice([16, 32, 64, 128]))
    schedule = rng.choice(["constant", "cosine", "warmup then linear"])
    steps = int(rng.integers(10, 26)) * 1437 // batch
    start = rng.uniform(0.2, 0.6) if fault in MIDWAY else 0.0
    slowdown = rng.uniform(3, 5)
    peak *= {"rate 100 times too high": 100, "rate 1000 times too low": 0.001}.get(fault, 1)

    nearest = KNeighborsClassifier(1).fit(x, y)
    run = watch.Run(
        path, steps=steps, classes=10, rival={"name": "nearest neighbour", "val_error": 1 - nearest.score(x_val, y_val)}
    )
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
            losses, scores = per_example(weights, x_val, y_val)
            train_loss = per_example(weights, x, y)[0].mean()
            said = scores.argmax(1)
            worst = [
                {
                    "id": f"validation {i}",
                    "image": watch.png(255 * (1 - pictures[i].reshape(8, 8))),
                    "truth": str(y_val[i]),
                    "said": str(said[i]),
                    "sure": float(scores[i, said[i]]),
                }
                for i in np.argsort(-losses)[:6]
            ]
            run.eval(train_loss=train_loss, val_loss=losses.mean(), val_error=(said != y_val).mean(), worst=worst)
    run.end()
    return start


def per_example(weights, x, y):
    """The loss of each example and the probabilities of the ten classes."""
    scores = np.maximum(x @ weights[0] + weights[1], 0) @ weights[2] + weights[3]
    logs = scores - scores.max(1, keepdims=True)
    logs -= np.log(np.exp(logs).sum(1, keepdims=True))
    return -logs[np.arange(len(y)), y], np.exp(logs)


def slopes(weights, x, y):
    hidden = np.maximum(x @ weights[0] + weights[1], 0)
    losses, error = per_example(weights, x, y)
    error[np.arange(len(y)), y] -= 1
    error /= len(y)
    back = (error @ weights[2].T) * (hidden > 0)
    return losses.mean(), [x.T @ back, back.sum(0), hidden.T @ error, error.sum(0)]


def judge(seed, fault, folder):
    path = Path(folder) / f"{seed}.jsonl"
    start = train(seed, fault, path)
    log = watch.read(path)
    fired = {alarm["rule"]: alarm["step"] / watch.total(log) for alarm in watch.alarms(log)}
    right = [share for rule, share in fired.items() if rule in FAULTS.get(fault, ()) and share >= start]
    early = [rule for rule, share in fired.items() if share < start]
    return {
        "start": start,
        "caught": min(right, default=None),
        "false": list(fired) if fault is None else early,
        "fired": list(fired),
        "error": log["evals"][-1]["val_error"],
    }


def main(part):
    faults = list(FAULTS)
    if part == "test":
        plan = [(1000 + i, None) for i in range(20)] + [(1020 + i, faults[i % len(faults)]) for i in range(20)]
    else:
        plan = [(i, None) for i in range(40)] + [(100 + i, faults[i % len(faults)]) for i in range(40)]
    np.seterr(all="ignore")
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        for seed, fault in plan:
            results.setdefault(fault, []).append(judge(seed, fault, folder))

    table = []
    for fault, runs in results.items():
        caught = [r for r in runs if r["caught"] is not None]
        table.append(
            {
                "runs planted with": fault or "nothing (healthy)",
                "runs": len(runs),
                "caught": len(caught) if fault else "",
                "fault starts at": f"{median(r['start'] for r in caught):.0%}" if caught else "",
                "caught at": f"{median(r['caught'] for r in caught):.0%}" if caught else "",
                "runs with a false alarm": sum(bool(r["false"]) for r in runs),
                "alarms fired": ", ".join(f"{k} {n}" for k, n in Counter(a for r in runs for a in r["fired"]).most_common()),
            }
        )
        print(*table[-1].values(), "| final errors", *(f"{r['error']:.3f}" for r in runs), sep="  ")
    if part == "test":
        with Path(__file__).with_name("bench.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main(sys.argv[1])
