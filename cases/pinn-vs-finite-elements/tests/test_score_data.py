import math
import time

import numpy as np
import pytest
import sympy as sp

from pinn_vs_finite_elements import fetch, problems as pb
from pinn_vs_finite_elements.score import dominance, log_ratio, richardson
from pinn_vs_finite_elements.timing import repeat_time


def test_dominance_ratio():
    fem_e, fem_t = [1e-2, 1e-4], [1e-3, 1e-2]
    assert math.isclose(log_ratio(10.0, 5e-3, fem_e, fem_t), 3.0)
    assert dominance([{"t": 10.0, "e": 5e-3}, {"t": 1.0, "e": 1e-5}], fem_e, fem_t)[0] == -math.inf


def test_richardson_effectivity_one_on_c_h2():
    rng = np.random.default_rng(0)
    u, w = 1 + rng.random(200), rng.random(200)
    for h in (0.1, 0.05):
        uh, uh2 = u + 1e-3 * h**2 * w, u + 1e-3 * (h / 2) ** 2 * w
        e = np.linalg.norm(uh - u) / np.linalg.norm(u)
        assert abs(richardson(uh, uh2, 2) / e - 1) < 1e-6


def test_timing_harness():
    _, t, times = repeat_time(lambda: time.sleep(0.05))
    assert abs(t - 0.05) < 0.005 and len(times) >= 5


def test_manufactured_solutions():
    x, y = sp.symbols("x y")
    u1 = x * sp.exp(-(x**2))
    assert sp.simplify(sp.diff(u1, x, 2) - (4 * x**3 - 6 * x) * sp.exp(-(x**2))) == 0
    assert u1.subs(x, 0) == 0 and u1.subs(x, 1) == sp.exp(-1)
    u2 = x**2 * (x - 1) ** 2 * y * (y - 1) ** 2
    f2 = 2 * (x**4 * (3 * y - 2) + x**3 * (4 - 6 * y) + x**2 * (6 * y**3 - 12 * y**2 + 9 * y - 2)
              - 6 * x * (y - 1) ** 2 * y + (y - 1) ** 2 * y)
    assert sp.expand(sp.diff(u2, x, 2) + sp.diff(u2, y, 2) - f2) == 0
    assert u2.subs(y, 0) == 0
    assert sp.diff(u2, x).subs(x, 0) == 0 and sp.diff(u2, x).subs(x, 1) == 0 and sp.diff(u2, y).subs(y, 1) == 0
    xs = np.linspace(0, 1, 7)
    assert np.allclose(pb.f_2d(xs, xs[::-1]), sp.lambdify((x, y), f2)(xs, xs[::-1]))


needs_data = pytest.mark.skipif(not (pb.DATA / "1D_Allen-Cahn__eval_solution_mat.json").exists(), reason="data/ absent")


@needs_data
def test_source_files():
    for name, (_, want) in fetch.FILES.items():
        assert fetch.sha256(pb.DATA / name) == want
    for problem, n in (("p1d", 512), ("p2d", 1000)):
        X = pb.eval_points(problem).reshape(n, -1)
        for d in range(X.shape[1]):
            assert sorted(np.floor(X[:, d] * n).astype(int)) == list(range(n))
    import json

    coords = json.loads((pb.DATA / "1D_Allen-Cahn__eval_coordinates.json").read_text())
    assert np.allclose(np.array(coords["mesh_coord"]["0"])[:, 0], pb.AC_X, atol=1e-15)
    assert np.allclose(np.array(coords["dt_coord"]["0"]), pb.AC_T, atol=1e-15)
    assert np.abs(pb.source_ac_reference()[0] - pb.u0_ac(pb.AC_X)).max() < 1e-3
