"""A6: gplearn 0.4.3 with SRBench's settings (experiment/methods/gplearn/regressor.py, branch srbench_2025) plus
sin and cos, 8 jobs, generations set so that one fit takes about 60 s on this machine."""

import time

import sympy as sp
from gplearn.genetic import SymbolicRegressor

from .exact import PLOG, PSQRT

FUNCS = ("add", "sub", "mul", "div", "log", "sqrt", "sin", "cos")


def regressor(generations, seed):
    return SymbolicRegressor(
        population_size=1000, generations=generations, tournament_size=20, init_depth=(2, 6),
        init_method="half and half", metric="mean absolute error", parsimony_coefficient=0.001, p_crossover=0.9,
        p_subtree_mutation=0.01, p_hoist_mutation=0.01, p_point_mutation=0.01, p_point_replace=0.05,
        max_samples=1.0, function_set=FUNCS, n_jobs=8, random_state=seed,
    )


def calibrate(X, y, seconds=60.0, probe=10):
    t0 = time.perf_counter()
    regressor(probe, seed=0).fit(X, y)
    return max(probe, int(seconds / ((time.perf_counter() - t0) / probe)))


def to_sympy(program, d):
    """gplearn's program string (add(X0, ...)) as a sympy string in x0..x{d-1}."""
    local = {f"X{j}": sp.Symbol(f"x{j}") for j in range(d)}
    local.update(add=sp.Add, mul=sp.Mul, sub=lambda a, b: a - b, div=lambda a, b: a / b, log=PLOG, sqrt=PSQRT,
                 sin=sp.sin, cos=sp.cos)
    return str(sp.parse_expr(str(program), local_dict=local))


def fit(X, y, generations, seed):
    t0 = time.perf_counter()
    m = regressor(generations, seed).fit(X, y)
    return {"formula": to_sympy(m._program, X.shape[1]), "program": str(m._program),
            "wall": time.perf_counter() - t0, "generations": generations}
