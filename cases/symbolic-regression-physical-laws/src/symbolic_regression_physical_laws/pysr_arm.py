"""PySR 2.7.3 with the README's configuration. Import this module only in the process that runs the searches."""

import os
import shutil
import time

import numpy as np

os.environ.setdefault("PYTHON_JULIACALL_THREADS", "8")  # must precede the first juliacall import
os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")

from pysr import PySRRegressor  # noqa: E402
from pysr.sr import idx_model_selection  # noqa: E402

from .fetch import DATA  # noqa: E402

OUT = DATA / "pysr_out"
UNARY = ["sin", "cos", "exp", "log", "sqrt"]
NESTED = {"sin": {"sin": 0, "cos": 0}, "cos": {"sin": 0, "cos": 0}, "exp": {"exp": 0, "log": 0},
          "log": {"exp": 0, "log": 0}, "sqrt": {"sqrt": 0}}


def regressor(y, seed, timeout=25.0, **extra):
    kw = dict(
        binary_operators=["+", "-", "*", "/"], unary_operators=UNARY, nested_constraints=NESTED,
        maxsize=30, populations=24, niterations=100_000, timeout_in_seconds=timeout, batching=False,
        early_stop_condition=1e-10 * float(np.mean(y ** 2)), model_selection="best",
        parallelism="multithreading", procs=8, random_state=seed, deterministic=False,
        verbosity=0, progress=False, output_directory=str(OUT), run_id=f"run_{seed}_{os.getpid()}",
    )
    return PySRRegressor(**(kw | extra))


def fit(X, y, seed, timeout=25.0, **extra):
    """One search. Returns the hall of fame (complexity, loss, equation as a sympy string), the index of the member
    "best" selects, the wall time, the CPU seconds the process received (the search effort on a shared machine) and
    whether the early stop ended the search."""
    model = regressor(y, seed, timeout=timeout, **extra)
    t0, c0 = time.perf_counter(), time.process_time()
    model.fit(X, y)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    eq = model.equations_
    front = [{"complexity": int(r.complexity), "loss": float(r.loss), "score": float(r.score),
              "equation": str(r.sympy_format)} for r in eq.itertuples()]
    chosen = int(eq.index.get_loc(idx_model_selection(eq, "best")))
    early = bool(eq["loss"].min() <= 1e-10 * float(np.mean(y ** 2)))
    shutil.rmtree(OUT / model.run_id_, ignore_errors=True)
    return {"front": front, "chosen": chosen, "wall": wall, "cpu": cpu, "early_stop": early}
