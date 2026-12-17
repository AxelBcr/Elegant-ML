"""R0 and R1: SRBench's published ground-truth runs rescored (mean of per-problem exact-solution rates)."""

import pandas as pd

from .fetch import SRBENCH
from .laws import SUBSET

METHODS = ["AIFeynman", "GP-GOMEA", "AFP_FE", "AFP", "DSR", "gplearn", "Operon"]
NOISES = [0.0, 0.001, 0.01, 0.1]


def runs():
    cols = ["dataset", "algorithm", "target_noise", "symbolic_solution", "r2_test"]
    return pd.read_feather(SRBENCH, columns=cols)


def per_problem(df, method, noise):
    sub = df[(df.algorithm == method) & (df.target_noise == noise)]
    return sub.groupby("dataset").symbolic_solution.mean()


def r0(df):
    problems = df.dataset.nunique()
    out = {"problems": int(problems)}
    for m in ("AIFeynman", "GP-GOMEA"):
        rates = per_problem(df, m, 0.0)
        out[m] = {"rate": float(rates.mean()), "with_runs": int(len(rates)),
                  "missing_as_failures": float(rates.sum() / problems)}
    return out


def r1(df):
    """Per method and noise level on the 16 laws: mean per-law rate over laws with runs, laws with runs, the rate with
    missing laws counted as failures, and the share of runs with test R2 above 0.999."""
    sub = df[df.dataset.isin(SUBSET)]
    out = {}
    for m in METHODS:
        for g in NOISES:
            rates = per_problem(sub, m, g)
            runs_ = sub[(sub.algorithm == m) & (sub.target_noise == g)]
            out[f"{m}|{g}"] = {"rate": float(rates.mean()), "laws": int(len(rates)),
                               "missing_as_failures": float(rates.sum() / len(SUBSET)),
                               "r2_above_0.999": float((runs_.r2_test > 0.999).mean()),
                               "per_law": {k: float(v) for k, v in rates.items()}}
    return out


def paired_drop(df, method="AIFeynman", a=0.0, b=0.1):
    sub = df[df.dataset.isin(SUBSET)]
    ra, rb = per_problem(sub, method, a), per_problem(sub, method, b)
    common = ra.index.intersection(rb.index)
    return {"laws": int(len(common)), "drop": float((ra[common] - rb[common]).mean())}
