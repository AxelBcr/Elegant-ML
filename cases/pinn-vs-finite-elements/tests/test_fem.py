import numpy as np
import pytest

from pinn_vs_finite_elements import fem_ac, fem_poisson as fp, problems as pb, spectral
from pinn_vs_finite_elements.score import slope


def l2_orders(spec, ns, degree):
    errs = [fp.l2_error(spec, *fp.discretise_and_solve(spec, n, degree)) for n in ns]
    return slope([1 / n for n in ns], errs)[0]


SIN1D = fp.Spec(1, lambda x: -np.pi**2 * np.sin(np.pi * x[0]), lambda x: 0 * x[0], lambda x: np.sin(np.pi * x[0]))


def test_patch_1d():
    spec = fp.Spec(1, lambda x: 0 * x[0], lambda x: 1 + 2 * x[0])
    basis, a = fp.discretise_and_solve(spec, 7, 1)
    assert np.abs(a - (1 + 2 * basis.doflocs[0])).max() < 1e-12


def test_order_1d_p1_and_p2():
    assert 1.95 <= l2_orders(SIN1D, [16, 32, 64, 128, 256], 1) <= 2.05
    assert 2.9 <= l2_orders(SIN1D, [16, 32, 64, 128, 256], 2) <= 3.1


def test_p1d_p2_quadrature_is_the_main_runs():
    # the P-1D P2 floor in fem_runs.csv (5.4e-11 at n = 2048) moves tenfold with the quadrature order (floor.py)
    from skfem import Basis, ElementLineP2

    basis, _ = fp.discretise_and_solve(fp.SPECS["p1d"], 4, 2)
    assert basis.W.size == Basis(fp.mesh(1, 4), ElementLineP2(), intorder=6).W.size


def test_3d_evaluation_exact_and_bounded():
    import tracemalloc

    from skfem import Basis, ElementTetP1

    basis = Basis(fp.mesh(3, 16), ElementTetP1())
    X = pb.eval_points("p3d")
    lin = lambda x: 1 + 2 * x[0] - 3 * x[1] + 0.5 * x[2]  # noqa: E731
    tracemalloc.start()
    vals = fp.evaluate(basis, lin(basis.doflocs), X)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.abs(vals - lin(X.T)).max() < 1e-12
    assert peak < 100 * 2**20  # the all-cells fallback over all points took 1.35 GB at this size (A8 on the pod)


def test_patch_2d():
    spec = fp.Spec(2, lambda x: 0 * x[0], lambda x: 1 + 2 * x[0] + 3 * x[1])
    basis, a = fp.discretise_and_solve(spec, 5, 1)
    assert np.abs(a - (1 + 2 * basis.doflocs[0] + 3 * basis.doflocs[1])).max() < 1e-12


def test_order_2d_with_the_benchmark_boundary_conditions():
    u = lambda x: np.cos(np.pi * x[0]) * np.sin(np.pi * x[1] / 2)  # noqa: E731
    spec = fp.Spec(2, lambda x: -1.25 * np.pi**2 * u(x), lambda x: 0 * x[0], u, lambda x: np.isclose(x[1], 0.0))
    assert 1.9 <= l2_orders(spec, [8, 16, 32, 64], 1) <= 2.1


def test_amg_matches_direct():
    spec = fp.SPECS["p2d"]
    _, a = fp.discretise_and_solve(spec, 40, 1, "direct")
    _, b = fp.discretise_and_solve(spec, 40, 1, "cg_amg")
    assert np.abs(a - b).max() < 1e-12 * np.abs(a).max() * 1e3


def heat(t, x, eps=pb.EPS):
    return np.exp(-4 * np.pi**2 * eps * t)[:, None] * np.sin(2 * np.pi * x)[None, :]


def heat_error(n, dt, scheme):
    out_t = np.array([pb.T_END])
    nodal = fem_ac.solve(n, dt, scheme, out_t=out_t, u0=lambda x: np.sin(2 * np.pi * x), reaction_on=False)
    x = np.arange(n) / n
    return np.abs(nodal - heat(out_t, x)).max()


def test_ac_implicit_euler_order_1_in_time():
    dts = [pb.T_END / k for k in (5, 10, 20, 40)]
    errs = [heat_error(1024, dt, "ie") for dt in dts]
    assert 0.9 <= slope(dts, errs)[0] <= 1.1


def test_ac_bdf2_order_2_in_space_with_dt_proportional_to_h():
    ns = [16, 32, 64, 128]
    errs = [heat_error(n, 1e-3 * 32 / n, "bdf2") for n in ns]
    assert 1.9 <= slope([1 / n for n in ns], errs)[0] <= 2.1


def fronts(x, eps=pb.EPS):
    s = lambda z: 1 / (1 + np.exp(-np.sqrt(2) * z / eps))  # noqa: E731
    return s(x - 0.25) - s(x - 0.75)


def test_ac_stationary_fronts():
    n = 1024
    nodal = fem_ac.solve(n, 1e-3 * 32 / n, "bdf2", out_t=np.array([pb.T_END]), u0=fronts)
    assert np.abs(nodal[0] - fronts(np.arange(n) / n)).max() < 1e-3


def test_newton_residuals_fall_quadratically():
    log = []
    fem_ac.solve(256, 1e-3, "ie", out_t=np.array([1e-3]), T=1e-3, residual_log=log)
    r = np.array(log) / log[0]
    assert len(r) >= 4 and r[-1] < 1e-12
    assert all(b <= 10 * a**2 for a, b in zip(r[1:], r[2:]))


def test_spectral_heat_and_fronts():
    # 1500 steps: the linear part is exact for any dt, and 60,000 products of exp(dt L) alone round off near 1e-12
    c = spectral.etdrk4(256, 30_000, u0=lambda x: np.sin(2 * np.pi * x), reaction_on=False)
    v = spectral.to_grid(c, 256)
    assert np.abs(v - heat(pb.AC_T, pb.AC_X)).max() < 1e-12
    c = spectral.etdrk4(2048, 1_200_000, u0=fronts)
    v = spectral.to_grid(c[-1:], 2048)
    assert np.abs(v - fronts(pb.AC_X)).max() < 1e-8


@pytest.mark.parametrize("Ns,M", [(64, 101), (100, 101), (101, 101), (150, 101), (257, 101), (8192, 7993)])
def test_to_grid_any_ns(Ns, M):
    # A8 asks for Ns = 8192 on the 7993-point grid; Ns > M once broke the zero padding
    u = lambda x: 0.3 + np.sin(2 * np.pi * x) + 0.5 * np.cos(14 * np.pi * x) - 0.2 * np.sin(62 * np.pi * x)  # noqa: E731
    coeffs = np.fft.rfft(u(np.arange(Ns) / Ns))[None, :]
    assert np.abs(spectral.to_grid(coeffs, Ns, M)[0] - u(np.arange(M + 1) / M)).max() < 1e-12


@pytest.mark.slow
def test_spectral_self_convergence():
    ref = spectral.reference(2048)
    assert pb.ac_error(spectral.reference(1024), ref) < 1e-9
    assert pb.ac_error(spectral.reference(2048, 600_000), ref) < 1e-9
