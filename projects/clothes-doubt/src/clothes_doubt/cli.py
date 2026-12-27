"""uv run clothes: fetch, train, evaluate. One word after it runs one of the three."""

import sys

from . import data, evaluate, train


def main():
    asked = sys.argv[1:] or ["fetch", "train", "evaluate"]
    steps = {
        "fetch": data.fetch,
        "train": lambda: [train.train(seed) for seed in train.SEEDS],
        "evaluate": evaluate.evaluate,
    }
    for step in asked:
        steps[step]()
