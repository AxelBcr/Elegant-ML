"""Simulators: how many bins a rule uses on each instance."""

import numpy as np
from numba import njit, prange


def skeleton(items, capacity, priority):
    """DeepMind's own loop (FunSearch notebook, Apache-2.0): the reference the fast versions are checked against."""
    bins = np.array([capacity for _ in items])
    for item in items:
        valid = np.nonzero((bins - item) >= 0)[0]
        bins[valid[np.argmax(priority(item, bins[valid]))]] -= item
    return bins


@njit(cache=True)
def _scan(items, capacity, score, minus_previous):
    """Bins in opening order, highest score wins, the first one on a tie. Full bins are dropped: no item fits them.

    With minus_previous, a bin's score loses the score of the bin with room just before it (c14). Two empty bins are
    then looked at, since the second one has another neighbour than the first.
    """
    rooms = np.full(len(items) + 2, capacity, dtype=np.int64)
    top = full = 0
    for item in items:
        best, chosen, before = -np.inf, -1, 0.0
        for k in range(top + (2 if minus_previous else 1)):
            room = rooms[k]
            if room < item:
                continue
            own = score[item, room]
            value = own - before if minus_previous else own
            before = own
            if value > best or chosen < 0:
                best, chosen = value, k
        rooms[chosen] -= item
        top = max(top, chosen + 1)
        if rooms[chosen] == 0:
            full += 1
            for k in range(chosen, top):
                rooms[k] = rooms[k + 1]
            top -= 1
            rooms[top] = capacity
    used = full
    for k in range(top):
        used += rooms[k] != capacity
    return used


@njit(cache=True)
def _squares(items, capacity, weight, penalty):
    """Sum-of-Squares (Csirik et al., arXiv cs/0210013v2, section 1.1): keep the sum of N(level)^2 smallest.

    The general form keeps the sum of weight[level] * (N^2 + penalty * N) smallest: weights 1 and penalty 0 give the 1999
    rule, a huge weight on the levels no items can complete gives SS'. Ties go to the highest level.
    """
    count = np.zeros(capacity + 1, dtype=np.int64)
    used = 0
    for item in items:
        best, chosen = 0.0, -1
        for level in range(capacity - item, -1, -1):
            if level > 0 and count[level] == 0:
                continue
            change = 0.0
            if level > 0:
                change += weight[level] * (1 - 2 * count[level] - penalty)
            if level + item < capacity:
                change += weight[level + item] * (1 + 2 * count[level + item] + penalty)
            if chosen < 0 or change < best:
                best, chosen = change, level
        if chosen > 0:
            count[chosen] -= 1
        else:
            used += 1
        if chosen + item < capacity:
            count[chosen + item] += 1
    return used


@njit(parallel=True, cache=True)
def scan(instances, capacity, score, minus_previous=False):
    out = np.zeros(len(instances), dtype=np.int64)
    for i in prange(len(instances)):
        out[i] = _scan(instances[i], capacity, score, minus_previous)
    return out


@njit(parallel=True, cache=True)
def squares(instances, capacity, weight, penalty=0.0):
    out = np.zeros(len(instances), dtype=np.int64)
    for i in prange(len(instances)):
        out[i] = _squares(instances[i], capacity, weight, penalty)
    return out
