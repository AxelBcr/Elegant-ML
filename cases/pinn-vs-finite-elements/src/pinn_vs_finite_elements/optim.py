"""Dense quasi-Newton updates of the inverse Hessian, in place in O(d^2) (Urban et al.'s modified_optimize.py)."""

import math

import numpy as np
from scipy.linalg.blas import dger


def new_inverse_hessian(d):
    """Identity in Fortran order, so that BLAS dger updates it in place."""
    return np.asfortranarray(np.eye(d))


def bfgs_update(H, s, y):
    """H <- H - rho (H y s^T + s y^T H) + rho (1 + rho y^T H y) s s^T, rho = 1 / (y^T s)."""
    sy = float(y @ s)
    rho = 1000.0 if sy == 0.0 else 1.0 / sy  # as Urban et al. and SciPy
    Hy = H @ y
    c = rho * (1.0 + rho * float(y @ Hy))
    dger(-rho, Hy, s, a=H, overwrite_a=True)
    dger(-rho, s, Hy, a=H, overwrite_a=True)
    dger(c, s, s, a=H, overwrite_a=True)


def ssbroyden2_update(H, s, y, alpha, g_old):
    """Self-scaled Broyden update 2 of Urban et al. (Eq. 13 to 23; method_bfgs="SSBroyden2" in their code)."""
    d = len(s)
    sy = float(y @ s)
    rho = 1000.0 if sy == 0.0 else 1.0 / sy
    Hy = H @ y
    yHy = float(y @ Hy)
    h = yHy * rho
    b = -alpha * rho * float(s @ g_old)
    a = b * h - 1
    with np.errstate(all="ignore"):
        rhom = min(1.0, h * (1 - math.sqrt(abs(a) / (1 + a))))
        thm = (rhom - 1) / a
        thp = 1 / rhom
        th = max(thm, min(thp, (1 - b) / b))
        rhokk = min(1.0, 1 / b)
        sig = 1 + th * a
        signm1 = abs(sig) ** (1.0 / (1 - d))
        tau = min(rhokk * signm1, sig) if th <= 0 else rhokk * min(signm1, 1 / th)
        phi = (1 - th) / (1 + a * th)
    if not all(map(math.isfinite, (tau, phi))) or tau <= 0:
        return bfgs_update(H, s, y)  # degenerate scalars: fall back to the plain BFGS step
    v = s * rho - Hy / yHy
    H *= 1.0 / tau
    dger(-1.0 / (tau * yHy), Hy, Hy, a=H, overwrite_a=True)
    dger(phi * yHy / tau, v, v, a=H, overwrite_a=True)
    dger(rho, s, s, a=H, overwrite_a=True)
