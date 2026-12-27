"""uv run clothes: fetch, train, evaluate. With one of these words after it: that step alone."""

import sys

from . import data, evaluate, train


def main():
    steps = {
        "fetch": data.fetch,
        "train": lambda: [train.train(seed) for seed in train.SEEDS],
        "evaluate": evaluate.evaluate,
    }
    for step in sys.argv[1:] or steps:
        steps[step]()
