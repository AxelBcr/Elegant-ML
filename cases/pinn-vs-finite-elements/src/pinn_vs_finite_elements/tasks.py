"""Work units run in the worker pool: FEM solves and PINN trainings, each timed inside its worker."""

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def init_worker(threads: int):
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    fem_task({"problem": "p1d", "element": "P1", "n": 8}, repeats=False)  # untimed warm-up of both code paths
    from . import pinn, train

    train.run(pinn.Config("toy", widths=(5,), n_adam=2, qn="none", N_f=8), 0, measure_eval=False)


def pool(workers: int, threads: int = 1) -> ProcessPoolExecutor:
    """Spawned workers with BLAS and torch threads fixed; the environment is set before any child imports numpy."""
    for k in THREAD_VARS:
        os.environ[k] = str(threads)
    return ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init_worker, initargs=(threads,))


def fem_task(job: dict, repeats=True) -> dict:
    """job: problem (p1d, p2d, p3d, ac, ac_eps), element (P1, P2, IE, BDF2), n, optional dt, solver, eval_calls."""
    from . import fem_ac, fem_poisson, problems as pb
    from .score import rel_norm
    from .timing import median_call_time, repeat_time

    p, el, n = job["problem"], job["element"], job["n"]
    out = dict(job)
    if p in ("ac", "ac_eps"):
        eps = pb.EPS if p == "ac" else 0.001
        dt = job["dt"]
        nodal, out["t"], out["times"] = repeat_time(
            lambda: fem_ac.solve(n, dt, "ie" if el == "IE" else "bdf2", eps=eps))
        vals, out["t_eval"] = median_call_time(fem_ac.evaluate, nodal, calls=1)
        out["e"] = pb.ac_error(vals, pb.ac_reference(eps))
        src = pb.source_ac_reference() if p == "ac" else None
        out["e_src"] = None if src is None else pb.ac_error(vals, src)
        out["values"], out["unknowns"] = vals, n
        return out
    spec = fem_poisson.SPECS[p]
    deg = int(el[1:])
    fn = lambda: fem_poisson.discretise_and_solve(spec, n, deg, job.get("solver", "auto"))  # noqa: E731
    if not repeats:
        fn()
        return out
    fem_poisson.FALLBACKS.clear()
    (basis, a), out["t"], out["times"] = repeat_time(fn)
    out["solver_fallbacks"] = len(fem_poisson.FALLBACKS)
    X = pb.eval_points(p)
    vals, out["t_eval"] = median_call_time(fem_poisson.evaluate, basis, a, X, calls=job.get("eval_calls", 1))
    out["e"] = rel_norm(vals, pb.truth(p))
    out["l2"] = fem_poisson.l2_error(spec, basis, a)
    out["values"] = vals
    out["unknowns"] = int(basis.N)
    return out


def pinn_task(job: dict) -> dict:
    """job: config (dict of pinn.Config fields), seed, optional n_adam_ini, plus labels kept in the output."""
    from . import pinn, train

    cfg = dict(job["config"])
    cfg["widths"] = tuple(cfg["widths"])
    info = train.run(pinn.Config(**cfg), job["seed"], n_adam_ini=job.get("n_adam_ini", 0))
    info.update({k: v for k, v in job.items() if k not in ("config", "seed")})
    return info
