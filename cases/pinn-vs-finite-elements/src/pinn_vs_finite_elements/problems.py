"""The three benchmark problems: equations, exact solutions, evaluation points and the judged error."""

import json
import os
from functools import cache
from pathlib import Path

import numpy as np
from scipy.stats import qmc

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"
CACHE = DATA / "cache"  # generated intermediates (the spectral reference, raw runs); ignored by git like data/

E1 = np.exp(-1.0)
EPS, T_END = 0.01, 0.05


# P-1D: u'' = f on (0, 1), u(0) = 0, u(1) = e^{-1}
def f_1d(x):
    return (4 * x**3 - 6 * x) * np.exp(-(x**2))


def u_1d(x):
    return x * np.exp(-(x**2))


# P-2D: Delta u = f on (0, 1)^2, u(x, 0) = 0, zero normal derivative on the other three sides
def f_2d(x, y):
    return 2 * (x**4 * (3 * y - 2) + x**3 * (4 - 6 * y) + x**2 * (6 * y**3 - 12 * y**2 + 9 * y - 2)
                - 6 * x * (y - 1) ** 2 * y + (y - 1) ** 2 * y)


def u_2d(x, y):
    return x**2 * (x - 1) ** 2 * y * (y - 1) ** 2


# AC: u_t = eps u_xx - (2 / eps) g(u), periodic on [0, 1), t in [0, 0.05]
def g_ac(u):
    return u * (1 - u) * (1 - 2 * u)


def dg_ac(u):
    return 1 - 6 * u + 6 * u**2


def u0_ac(x):
    return 0.5 + 0.25 * np.sin(2 * np.pi * x) + 0.25 * np.sin(16 * np.pi * x)


def du0_ac(x):
    return 0.5 * np.pi * np.cos(2 * np.pi * x) + 4 * np.pi * np.cos(16 * np.pi * x)


def d2u0_ac(x):
    return -(np.pi**2) * np.sin(2 * np.pi * x) - 64 * np.pi**2 * np.sin(16 * np.pi * x)


AC_X = np.arange(7994) / 7993  # the source's evaluation grid in x
AC_TSTEPS = np.floor(np.linspace(1, 1500, 100)).astype(int)  # output times t_k = AC_TSTEPS[k] / 30000
AC_T = AC_TSTEPS / 30000


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def ac_error(u, ref):
    """Mean over the 100 output times of the relative l2 error at the 7994 points; u, ref are (100, 7994)."""
    return float(np.mean(np.linalg.norm(u - ref, axis=1) / np.linalg.norm(ref, axis=1)))


def _source(name):
    path = DATA / name
    return json.loads(path.read_text()) if path.exists() else None


def lhs(n, d, seed):
    return qmc.LatinHypercube(d=d, seed=np.random.default_rng(seed)).random(n)


@cache
def eval_points(problem: str) -> np.ndarray:
    """The source's evaluation points when data/ holds them, else a seeded Latin hypercube of the same size."""
    if problem == "p1d":
        src = _source("1D_Poisson_eval-points.json")
        return np.array(src)[:, 0] if src else lhs(512, 1, 512)[:, 0]
    if problem == "p2d":
        src = _source("2D_Poisson_eval-points.json")
        return np.array(src) if src else lhs(1000, 2, 1000)
    if problem == "p3d":
        return lhs(1000, 3, 3000)  # A8: the source's 3D points are outside the four fetched files
    raise ValueError(problem)


@cache
def truth(problem: str) -> np.ndarray:
    X = eval_points(problem)
    if problem == "p1d":
        return u_1d(X)
    if problem == "p2d":
        return u_2d(X[:, 0], X[:, 1])
    if problem == "p3d":
        return np.prod(np.sin(np.pi * X), axis=1)
    raise ValueError(problem)


@cache
def source_ac_reference():
    src = _source("1D_Allen-Cahn__eval_solution_mat.json")
    return np.array(src) if src else None


def ac_reference_path(eps=EPS):
    """Under data/cache/, or data/cache/smoke/ for smoke runs (PINN_SMOKE set), so a smoke run keeps the real one."""
    folder = CACHE / "smoke" if os.environ.get("PINN_SMOKE") else CACHE
    return folder / ("ac_reference.npy" if eps == EPS else f"ac_reference_eps{eps:g}.npy")


@cache
def ac_reference(eps=EPS) -> np.ndarray:
    """The spectral reference at (AC_T, AC_X), computed by run.py part `ref` and cached in data/cache/."""
    path = ac_reference_path(eps)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m pinn_vs_finite_elements.run --part ref` first")
    return np.load(path)


def error(problem: str, values: np.ndarray, eps=EPS) -> float:
    if problem in ("ac", "ac_eps"):
        return ac_error(values, ac_reference(eps))
    return rel_l2(values, truth(problem))
