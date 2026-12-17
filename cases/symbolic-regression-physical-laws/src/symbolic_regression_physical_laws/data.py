"""Tables, cleaning checks, row splits, target noise and extrapolation sets (README, Protocol)."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .fetch import TABLES
from .laws import SEED

N_TRAIN, N_TEST, N_EXT, N_ROWS = 1_000, 10_000, 10_000, 100_000
NOISES = (0.0, 0.01, 0.1)


def stream(e, s, k):
    return np.random.default_rng(np.random.SeedSequence([SEED, e, s, k]))


@lru_cache(maxsize=16)
def table(law):
    """The published table, checked: columns, rows, no missing values, inputs in range, formula reproduces target."""
    df = pd.read_csv(TABLES / f"{law.name}.tsv.gz", sep="\t")
    if set(df.columns) != {*law.features, "target"}:
        raise ValueError(f"{law.name}: columns {list(df.columns)}")
    if len(df) != N_ROWS or df.isna().any().any():
        raise ValueError(f"{law.name}: {len(df)} rows, {int(df.isna().sum().sum())} missing")
    X = df[list(law.features)].to_numpy(float)
    y = df["target"].to_numpy(float)
    if np.any(X < np.array(law.lo)) or np.any(X > np.array(law.hi)):
        raise ValueError(f"{law.name}: inputs outside the published ranges")
    err = np.max(np.abs(law.f(X) - y)) / rms(y)
    if not err < 1e-10:
        raise ValueError(f"{law.name}: formula misses the target by {err:.2e} RMS")
    return X, y, err


def rms(y):
    return float(np.sqrt(np.mean(np.square(y))))


@dataclass
class Cell:
    """One law and seed: rows and the standard-normal draw shared by the three noise levels."""
    law: object
    e: int
    s: int
    X: np.ndarray  # training inputs (1,000)
    y: np.ndarray  # noise-free training targets
    z: np.ndarray  # N(0, 1) draw, stream 1
    Xte: np.ndarray  # in-range test inputs (10,000), noise-free targets yte
    yte: np.ndarray
    Xext: np.ndarray  # extrapolation inputs (10,000), noise-free targets yext
    yext: np.ndarray

    def y_noisy(self, gamma):
        return self.y + gamma * rms(self.y) * self.z


def cell(law, e, s):
    X, y, _ = table(law)
    idx = stream(e, s, 0).choice(N_ROWS, N_TRAIN + N_TEST, replace=False)
    tr, te = idx[:N_TRAIN], idx[N_TRAIN:]
    z = stream(e, s, 1).standard_normal(N_TRAIN)
    a, b = law.ext_box()
    Xext = stream(e, s, 2).uniform(a, b, size=(N_EXT, law.d))
    return Cell(law, e, s, X[tr], y[tr], z, X[te], y[te], Xext, law.f(Xext))


def big_train(c, n=10_000):
    """A3: n training rows drawn from the rows outside the 1,000 training and 10,000 test rows (stream 3), with
    their own N(0, 1) draw from the same stream."""
    X, y, _ = table(c.law)
    used = stream(c.e, c.s, 0).choice(N_ROWS, N_TRAIN + N_TEST, replace=False)
    rest = np.setdiff1d(np.arange(N_ROWS), used)
    g = stream(c.e, c.s, 3)
    pick = g.choice(rest, n, replace=False)
    return X[pick], y[pick], g.standard_normal(n)
