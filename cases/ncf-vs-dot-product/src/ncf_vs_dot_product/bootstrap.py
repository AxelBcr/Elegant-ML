"""Two-way bootstrap over users and seeds (Davison and Hinkley 1997, Sec. 3.8): one user draw per replicate shared by
every arm (comparisons stay paired), seeds drawn independently per arm, percentile 95 % intervals."""

import numpy as np


class TwoWayBootstrap:
    def __init__(self, n_users: int, B: int = 2000, rng: np.random.Generator | None = None):
        self.rng = rng if rng is not None else np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026, 777])))
        self.B, self.n_users = B, n_users
        self.W = self.rng.multinomial(n_users, np.full(n_users, 1.0 / n_users), size=B).astype(np.float64)
        self._seed_counts: dict[str, np.ndarray] = {}

    def replicates(self, name: str, values: np.ndarray) -> np.ndarray:
        """Replicate means of an arm whose per-seed, per-user values are `values` (S x U). Seed draws are made once
        per arm name, in the order the arms are first requested."""
        values = np.atleast_2d(values)
        S = values.shape[0]
        if name not in self._seed_counts:
            self._seed_counts[name] = self.rng.multinomial(S, np.full(S, 1.0 / S), size=self.B).astype(np.float64)
        C = self._seed_counts[name]
        return ((self.W @ values.T) * C).sum(1) / (self.n_users * S)

    def compare(self, a: str, va: np.ndarray, b: str, vb: np.ndarray) -> dict:
        delta = float(np.atleast_2d(va).mean() - np.atleast_2d(vb).mean())
        r = self.replicates(a, va) - self.replicates(b, vb)
        lo, hi = np.percentile(r, [2.5, 97.5])
        reading = "superior" if lo > 0 else "contradicted" if hi < 0 else "inconclusive"
        return {"delta": delta, "lo": float(lo), "hi": float(hi), "reading": reading}
