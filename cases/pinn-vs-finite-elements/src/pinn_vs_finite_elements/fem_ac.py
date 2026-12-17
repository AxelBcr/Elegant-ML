"""Periodic P1 finite elements for Allen-Cahn in 1D: consistent mass, exact 3-point Gauss reaction, implicit Euler
or BDF2 in time, Newton with a sparse LU of the periodic tridiagonal Jacobian at every iteration."""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import problems as pb

_XI = 0.5 + 0.5 * np.array([-np.sqrt(3 / 5), 0.0, np.sqrt(3 / 5)])  # Gauss-Legendre points on [0, 1]
_W = np.array([5, 8, 5]) / 18
_PHI = np.stack([1 - _XI, _XI])  # (2, 3): left and right hat functions at the Gauss points
_LL, _LR, _RR = (_W * _PHI[0] ** 2), (_W * _PHI[0] * _PHI[1]), (_W * _PHI[1] ** 2)


def periodic_tridiag(diag, lower, n):
    """Cyclic tridiagonal matrix with diagonal `diag` and symmetric off-diagonal `lower[i]` between i and i+1."""
    i = np.arange(n)
    j = (i + 1) % n
    return sp.csc_matrix((np.concatenate([diag, lower, lower]), (np.concatenate([i, i, j]), np.concatenate([i, j, i]))),
                         shape=(n, n))


def matrices(n):
    h = 1.0 / n
    M = periodic_tridiag(np.full(n, 2 * h / 3), np.full(n, h / 6), n)
    K = periodic_tridiag(np.full(n, 2 / h), np.full(n, -1 / h), n)
    return M, K


def reaction(U, h):
    """G(U)_i = int g(u_h) phi_i and its Jacobian (diagonal, off-diagonal i to i+1), exact for the cubic g."""
    Ur = np.roll(U, -1)
    uq = U[:, None] * _PHI[0] + Ur[:, None] * _PHI[1]  # (n, 3)
    gq, dq = pb.g_ac(uq), pb.dg_ac(uq)
    left, right = h * (gq @ (_W * _PHI[0])), h * (gq @ (_W * _PHI[1]))
    G = left + np.roll(right, 1)
    diag = h * (dq @ _LL) + np.roll(h * (dq @ _RR), 1)
    off = h * (dq @ _LR)
    return G, diag, off


def solve(n, dt, scheme="bdf2", eps=pb.EPS, T=pb.T_END, out_t=pb.AC_T, u0=pb.u0_ac, reaction_on=True,
          newton_tol=1e-10, newton_max=20, residual_log=None):
    """Nodal values (len(out_t), n) at the output times, by linear interpolation between time levels."""
    h = 1.0 / n
    x = np.arange(n) * h
    M, K = matrices(n)
    Md, Mo = np.full(n, 2 * h / 3), np.full(n, h / 6)
    Kd, Ko = np.full(n, 2 / h), np.full(n, -1 / h)
    steps = int(round(T / dt))
    U = u0(x)
    Uprev = None
    out = np.empty((len(out_t), n))
    k = 0
    while k < len(out_t) and out_t[k] <= 0:
        out[k] = U
        k += 1
    for m in range(steps):
        bdf2 = scheme == "bdf2" and Uprev is not None
        c = 1.5 / dt if bdf2 else 1.0 / dt
        rhs_hist = M @ ((2 * U - 0.5 * Uprev) / dt if bdf2 else U / dt)
        Unew = U.copy()
        scale = np.abs(rhs_hist).max()
        r0 = None
        for _ in range(newton_max):
            F = c * (M @ Unew) - rhs_hist + eps * (K @ Unew)
            if reaction_on:
                G, gd, go = reaction(Unew, h)
                F += (2 / eps) * G
            else:
                gd = go = 0.0
            r = np.abs(F).max()
            if residual_log is not None and m == 0:
                residual_log.append(r)
            r0 = r if r0 is None else r0
            if r <= newton_tol * r0 or r <= 1e-15 * scale:
                break
            J = periodic_tridiag(c * Md + eps * Kd + (2 / eps) * gd, c * Mo + eps * Ko + (2 / eps) * go, n)
            Unew -= splu(J).solve(F)
        Uprev, U = U, Unew
        t0, t1 = m * dt, (m + 1) * dt
        while k < len(out_t) and out_t[k] <= t1 + 1e-14:
            w = (out_t[k] - t0) / dt
            out[k] = (1 - w) * Uprev + w * U
            k += 1
    return out


def evaluate(nodal, X=pb.AC_X):
    """P1 interpolation at X with periodic wrap; nodal is (times, n)."""
    n = nodal.shape[1]
    xn = np.arange(n + 1) / n
    return np.stack([np.interp(X, xn, np.append(u, u[0])) for u in nodal])
