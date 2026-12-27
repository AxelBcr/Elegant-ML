"""The item laws of the case, drawn in whole sizes."""

import numpy as np

SEED = 20261227
# name: (law number, bin capacity, items per instance)
LAWS = {"weibull": (0, 100, 5000), "uniform": (1, 150, 500), "uniform_40_120": (2, 250, 500), "weibull_5_60": (3, 300, 5000),
        "uniform_1_100": (4, 150, 500)}
UNIFORM = {"uniform": (20, 100), "uniform_40_120": (40, 120), "uniform_1_100": (1, 100)}
WEIBULL = {"weibull": (3, 45), "weibull_5_60": (5, 60)}
SPLITS = {"test": 0, "development": 1}


def draw(law, count, items=None, split="test", nearest=False):
    """`count` instances as rows. Every (law, split, instance) has its own seed, so a longer instance extends a shorter one."""
    number, capacity, usual = LAWS[law]
    items = items or usual
    out = np.empty((count, items), dtype=np.int64)
    for i in range(count):
        rng = np.random.default_rng([SEED, number, SPLITS[split], i])
        if law in UNIFORM:
            low, high = UNIFORM[law]
            out[i] = rng.integers(low, high + 1, items)
        else:
            shape, scale = WEIBULL[law]
            sizes = scale * rng.weibull(shape, items)
            out[i] = np.clip(np.rint(sizes) if nearest else np.trunc(sizes), 1, capacity)
    return out


def share_up_to(law):
    """F(g), the share of items of size at most g, for g = 0..capacity, under the known law."""
    capacity = LAWS[law][1]
    g = np.arange(capacity + 1)
    if law in UNIFORM:
        low, high = UNIFORM[law]
        return np.clip((g - low + 1) / (high - low + 1), 0, 1)
    shape, scale = WEIBULL[law]
    share = 1 - np.exp(-(((g + 1) / scale) ** shape))
    share[0], share[-1] = 0, 1
    return share


def dead_ends(law):
    """Levels some items reach and no items complete (Csirik et al., definition 3.1)."""
    capacity = LAWS[law][1]
    sizes = np.flatnonzero(np.diff(share_up_to(law))) + 1
    reached = np.zeros(capacity + 1, dtype=bool)
    reached[0] = True
    for level in range(1, capacity + 1):
        reached[level] = reached[level - sizes[sizes <= level]].any()
    return [h for h in range(1, capacity) if reached[h] and not reached[capacity - h]]
