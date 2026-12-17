"""Lagrange finite elements (P1, P2) for the Poisson problems with scikit-fem, on uniform meshes of size h = 1/n."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pyamg
from scipy.sparse.linalg import LinearOperator, cg, spsolve
from skfem import (Basis, ElementLineP1, ElementLineP2, ElementLinePp, ElementTetP1, ElementTetP2, ElementTriP1, ElementTriP2,
                   Functional, LinearForm, MeshLine, MeshTet, MeshTri, asm, condense, solve)
from skfem.models.poisson import laplace, mass

from . import problems as pb

DIRECT_MAX = 250_000  # unknowns; above this, CG with algebraic multigrid (plan, E1)
FALLBACKS: list[str] = []  # AMG solves that stopped short of 1e-12 and were finished by the direct solver


@dataclass(frozen=True)
class Spec:
    """Delta u = f in (0, 1)^dim, u = g on the Dirichlet part (marker on facet midpoints; None = whole boundary)."""
    dim: int
    f: Callable
    g: Callable
    exact: Callable | None = None
    dirichlet: Callable | None = None


def _sin3(x):
    return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]) * np.sin(np.pi * x[2])


SPECS = {
    "p1d": Spec(1, lambda x: pb.f_1d(x[0]), lambda x: pb.u_1d(x[0]), lambda x: pb.u_1d(x[0])),
    "p2d": Spec(2, lambda x: pb.f_2d(x[0], x[1]), lambda x: 0 * x[0], lambda x: pb.u_2d(x[0], x[1]),
                lambda x: np.isclose(x[1], 0.0)),
    "p3d": Spec(3, lambda x: -3 * np.pi**2 * _sin3(x), lambda x: 0 * x[0], _sin3),
}

ELEMENTS = {(1, 1): ElementLineP1, (1, 2): ElementLineP2, (2, 1): ElementTriP1, (2, 2): ElementTriP2,
            (3, 1): ElementTetP1, (3, 2): ElementTetP2}


def mesh(dim, n):
    x = np.linspace(0.0, 1.0, n + 1)
    return {1: lambda: MeshLine(x), 2: lambda: MeshTri.init_tensor(x, x), 3: lambda: MeshTet.init_tensor(x, x, x)}[dim]()


def _solve_linear(kind, A, b):
    """'auto' (direct up to DIRECT_MAX unknowns, else CG + classical AMG), 'direct', 'cg_jacobi', 'cg_amg' (classical,
    Ruge-Stuben) or 'cg_sa' (smoothed aggregation); relative residual 1e-12, checked."""
    if kind == "auto":
        kind = "direct" if A.shape[0] <= DIRECT_MAX else "cg_amg"
    if kind == "direct":
        return spsolve(A.tocsc(), b)
    if kind in ("cg_amg", "cg_sa"):
        # smoothed aggregation stagnated near 1e-8 at n = 900 (P1) and n = 512 (P2) in 2D; Ruge-Stuben converges on P1
        make = pyamg.ruge_stuben_solver if kind == "cg_amg" else pyamg.smoothed_aggregation_solver
        res = []
        x = make(A.tocsr()).solve(b, tol=1e-12, accel="cg", maxiter=200, residuals=res)
        if res[-1] > 1e-12 * res[0]:  # stalled (P2 in 2D): the direct solve, its failed attempt kept in the time
            FALLBACKS.append(f"{kind}: relative residual {res[-1] / res[0]:.1e} after {len(res) - 1} iterations")
            return spsolve(A.tocsc(), b)
        return x
    if kind == "cg_jacobi":  # A7: SciPy has no symmetric ILU(0); its ILUTP preconditioner made CG fail
        d = 1.0 / A.diagonal()
        x, info = cg(A, b, rtol=1e-12, maxiter=200_000, M=LinearOperator(A.shape, lambda r: d * r))
        if info:
            raise RuntimeError(f"CG + Jacobi stopped with info={info}")
        return x
    raise ValueError(kind)


def discretise_and_solve(spec: Spec, n: int, degree: int, solver="auto", intorder=None):
    """The timed part: mesh, basis, assembly, boundary conditions and the linear solve. `solver`: a name for
    `_solve_linear` or a callable (A, rhs) -> x on the condensed system; `intorder` overrides the quadrature order."""
    m = mesh(spec.dim, n)
    elem = ElementLinePp(degree) if (spec.dim, degree) not in ELEMENTS else ELEMENTS[spec.dim, degree]()
    # P1 and P2 as in the main run: at the P-1D P2 floor the error moves with the quadrature's round-off (floor.py)
    basis = Basis(m, elem, intorder=intorder or {1: 2, 2: 6}.get(degree, 2 * degree + 4))
    K = asm(laplace, basis)
    if degree == 1:  # load of the nodal interpolant f_h, as the source's Expression(..., degree=1)
        b = -(asm(mass, basis) @ spec.f(basis.doflocs))
    else:
        b = asm(LinearForm(lambda v, w: -spec.f(w.x) * v), basis)
    D = (basis.get_dofs(spec.dirichlet) if spec.dirichlet else basis.get_dofs()).all()
    x = np.zeros(basis.N)
    x[D] = spec.g(basis.doflocs[:, D])
    lin = solver if callable(solver) else lambda A, rhs: _solve_linear(solver, A, rhs)
    a = solve(*condense(K, b, x=x, D=D), solver=lin)
    return basis, a


def evaluate(basis, a, X):
    """Values of u_h at points X (n,) or (n, dim), element search included (scikit-fem probes)."""
    X = np.atleast_2d(np.asarray(X).T)
    if X.shape[0] < 3:
        return basis.probes(X) @ a
    # scikit-fem's tetrahedron finder tries each point's 10 nearest centroids; when any point misses (about 1 % of the
    # 3D points here) it tests every point against every cell at once, about 48 bytes per pair: 75 GB at n = 64. One
    # point per call bounds that fallback to one point.
    return np.array([(basis.probes(X[:, i:i + 1]) @ a)[0] for i in range(X.shape[1])])


def l2_error(spec: Spec, basis, a) -> float:
    """Relative continuous L2 error by quadrature (proxy metric)."""
    uh = basis.interpolate(a)
    err = Functional(lambda w: (w["uh"] - spec.exact(w.x)) ** 2).assemble(basis, uh=uh)
    ref = Functional(lambda w: spec.exact(w.x) ** 2).assemble(basis)
    return float(np.sqrt(err / ref))
