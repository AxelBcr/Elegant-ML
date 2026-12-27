"""Packing rules as priority functions: priority(item, rooms) gives one number per bin that has room, the first highest wins.

`c12`, `c14` and `best_fit` come from the FunSearch notebook, Copyright 2023 DeepMind Technologies Limited, Apache-2.0
(https://github.com/google-deepmind/funsearch), renamed, c14 split in two functions. `eoh` and `two_thresholds` come from arXiv 2510.27353v2
(CC BY 4.0), Algorithms 3 to 6.
"""

import numpy as np


def best_fit(item, rooms):
    return -(rooms - item)


def worst_fit(item, rooms, capacity):
    return np.where(rooms == capacity, -1.0, (rooms - item).astype(float))


def first_fit(item, rooms):
    return np.zeros(len(rooms))


def c12(item, bins):
    def s(bin, item):
        if bin - item <= 2:
            return 4
        elif (bin - item) <= 3:
            return 3
        elif (bin - item) <= 5:
            return 2
        elif (bin - item) <= 7:
            return 1
        elif (bin - item) <= 9:
            return 0.9
        elif (bin - item) <= 12:
            return 0.95
        elif (bin - item) <= 15:
            return 0.97
        elif (bin - item) <= 18:
            return 0.98
        elif (bin - item) <= 20:
            return 0.98
        elif (bin - item) <= 21:
            return 0.98
        else:
            return 0.99

    return np.array([s(b, item) for b in bins])


def c14_own(item, bins, max_bin_cap):
    """The score c14 gives a bin before its last line, which subtracts the score of the bin before it."""
    score = (bins - max_bin_cap) ** 2 / item + bins**2 / (item**2)
    score += bins**2 / item**3
    score[bins > item] = -score[bins > item]
    return score


def c14(item, bins):
    score = c14_own(item, bins, max(bins))
    score[1:] -= score[:-1]
    return score


def eoh(item, bins):
    diff = bins - item
    exp = np.exp(diff.astype(float))
    ulti = 1 - diff / bins
    comb = ulti * np.sqrt(diff)
    adjust = np.where(diff > (item * 3), comb + 0.8, comb + 0.3)
    return bins / ((exp + 0.7) * exp) + adjust


def two_thresholds(item, rooms, capacity, a, b, then):
    """Fullest bin that keeps at most a; none that would keep a hole up to b; past b, `then` picks: first, best, worst."""
    left = rooms - item
    if then == "worst":
        far = np.where(rooms == capacity, -1.0, -1 / np.maximum(left, 1))
        banned = left <= b
    else:
        far = np.ones(len(rooms)) if then == "first" else 1 / np.maximum(left, 1)
        banned = left < b
    return np.where(left <= a, capacity - rooms + 1, np.where(banned, -2.0, far))


def open_new_when_all_banned(priority, capacity):
    """The prose of the source: with every bin in the banned band, the item opens a new bin."""
    return lambda item, rooms: np.where((rooms == capacity) & (priority(item, rooms) == -2), -1.5, priority(item, rooms))


def table(priority, capacity):
    """priority as a table [item, room]; valid for the rules that look at one bin at a time."""
    out = np.full((capacity + 1, capacity + 1), -np.inf)
    for item in range(1, capacity + 1):
        out[item, item:] = priority(item, np.arange(item, capacity + 1))
    return out
