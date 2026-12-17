"""PMLB Feynman metadata: formulas, variables and ranges; the subset rule; boxes."""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import sympy as sp
import yaml

from .fetch import META

SEED = 20261216
UNIVERSE = re.compile(r"feynman_(I|II|III)_\w+")
OUTSIDE_SET = ("arcsin", "tanh")
FUNCS = {"ln": sp.log, "arcsin": sp.asin, "tanh": sp.tanh, "exp": sp.exp, "sqrt": sp.sqrt,
         "sin": sp.sin, "cos": sp.cos, "pi": sp.pi}


@dataclass(frozen=True)
class Law:
    name: str
    formula: str  # right-hand side as written in the metadata
    features: tuple  # variable names in metadata order; column j is x_j
    lo: tuple
    hi: tuple

    @property
    def d(self):
        return len(self.features)

    @property
    def xs(self):
        return sp.symbols([f"x{j}" for j in range(self.d)], real=False)

    def expr(self):
        """The true formula in the symbols x0..x_{d-1}, with sympy's pi."""
        local = dict(FUNCS)
        local.update({f: sp.Symbol(f"x{j}") for j, f in enumerate(self.features)})
        return sp.parse_expr(self.formula, local_dict=local)

    def func(self):
        return sp.lambdify(sp.symbols([f"x{j}" for j in range(self.d)]), self.expr(), "numpy")

    def f(self, X):
        """Noise-free target on rows X (n, d)."""
        with np.errstate(all="ignore"):
            y = self.func()(*X.T)
        return np.broadcast_to(np.asarray(y, dtype=float), (X.shape[0],)).copy()

    def ext_box(self):
        lo, hi = np.array(self.lo), np.array(self.hi)
        return hi, hi + (hi - lo) / 2


def parse_metadata(name):
    meta = yaml.safe_load((META / f"{name}.metadata.yaml").read_text(encoding="utf-8"))
    lines = meta["description"].split("\n")
    formula = [ln for ln in lines if "=" in ln][0].split("=")[-1].strip()  # SRBench's get_sym_model rule
    ranges = {m[1]: (float(m[2]), float(m[3]))
              for ln in lines if (m := re.match(r"\s*(\S+) in \[([-\d.e]+),\s*([-\d.e]+)\]", ln))}
    features = tuple(f["name"] for f in meta["features"])
    assert set(features) == set(ranges), (name, features, ranges)
    return Law(name, formula, features, tuple(ranges[f][0] for f in features), tuple(ranges[f][1] for f in features))


@lru_cache(maxsize=1)
def all_laws():
    return {p.name.removesuffix(".metadata.yaml"): parse_metadata(p.name.removesuffix(".metadata.yaml"))
            for p in sorted(META.glob("feynman_*.metadata.yaml"))}


def finite_on_boxes(law, n=100_000, seed=SEED):
    rng = np.random.default_rng(seed)
    lo, hi = np.array(law.lo), np.array(law.hi)
    elo, ehi = law.ext_box()
    for a, b in ((lo, hi), (elo, ehi)):
        y = law.f(rng.uniform(a, b, size=(n, law.d)))
        if not np.all(np.isfinite(y)):
            return False
    return True


def subset_rule():
    """Steps 1 to 5 of the README's subset rule; returns (counts per step, eligible names, the 16 names sorted)."""
    laws = all_laws()
    basic = sorted(n for n in laws if UNIVERSE.fullmatch(n))
    in_set = [n for n in basic if not any(op in laws[n].formula for op in OUTSIDE_SET)]
    small = [n for n in in_set if laws[n].d <= 4]
    eligible = [n for n in small if finite_on_boxes(laws[n])]
    drawn = np.random.default_rng(SEED).choice(sorted(eligible), 16, replace=False)
    counts = {"feynman": len(laws), "basic": len(basic), "in_operator_set": len(in_set), "d_le_4": len(small),
              "eligible": len(eligible)}
    return counts, eligible, sorted(str(n) for n in drawn)


SUBSET = (  # the 16 laws of the README, in sorted() order; index e is the position here
    "feynman_III_15_12", "feynman_III_21_20", "feynman_III_8_54", "feynman_II_11_28", "feynman_II_27_16",
    "feynman_II_27_18", "feynman_II_34_29a", "feynman_II_6_11", "feynman_II_6_15b", "feynman_I_12_4",
    "feynman_I_15_3x", "feynman_I_34_8", "feynman_I_39_11", "feynman_I_39_22", "feynman_I_6_2a", "feynman_I_6_2b",
)
MONOMIAL = {"feynman_I_12_4", "feynman_I_34_8", "feynman_I_39_22", "feynman_II_27_16", "feynman_II_27_18",
            "feynman_II_34_29a", "feynman_III_21_20"}


def subset():
    laws = all_laws()
    return [laws[n] for n in SUBSET]


def short(name):
    """feynman_I_39_11 -> I.39.11"""
    return name.removeprefix("feynman_").replace("_", ".", 2).replace("_", ".")
