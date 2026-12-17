"""Pipeline B: a seasonal Ornstein-Uhlenbeck process X_t = mu(t) + Y_t, dY = -Theta Y dt + Sigma dW.

mu(t): annual Fourier harmonics plus trading-weekday effects, fitted by least squares.  Y: the exact one-day
discretisation is a VAR(1) Y_{t+1} = A Y_t + eta, eta ~ N(0, Q), A = exp(-Theta), fitted by Gaussian maximum
likelihood (least squares given the first value).  Theta = -log A, and Sigma Sigma^T solves
P - A P A^T = Theta Q + Q Theta^T.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg

EPOCH = pd.Timestamp("2009-01-01")


def seasonal_design(calendar: pd.DatetimeIndex, n_harm: int, weekday: bool) -> np.ndarray:
    """Columns: intercept, cos/sin of k = 1..n_harm annual harmonics, then weekday dummies (Friday is the base)."""
    years = np.asarray((calendar - EPOCH).days, float) / 365.25
    cols = [np.ones(len(calendar))]
    for k in range(1, n_harm + 1):
        cols += [np.cos(2 * np.pi * k * years), np.sin(2 * np.pi * k * years)]
    if weekday:
        dow = calendar.day_of_week.to_numpy()
        dow = np.where(dow == 5, 6, dow)  # the one trading Saturday (2009-12-05) joins Sunday
        cols += [(dow == wd).astype(float) for wd in (0, 1, 2, 3, 6)]
    return np.column_stack(cols)


def fit_var1(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian ML of Y_{t+1} = A Y_t + eta given Y_0.  Y: (n, c)."""
    Y0, Y1 = Y[:-1], Y[1:]
    A = np.linalg.solve(Y0.T @ Y0, Y0.T @ Y1).T
    E = Y1 - Y0 @ A.T
    return A, E.T @ E / len(E)


def var_to_ou(A: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(Theta, Sigma Sigma^T) from the exact discretisation, or (None, None) when A has no real logarithm."""
    ev = np.linalg.eigvals(A)
    if np.any((np.abs(ev.imag) < 1e-12) & (ev.real <= 0)):
        return None, None
    with warnings.catch_warnings():  # scipy reports its 1e-13 error estimate as a warning
        warnings.filterwarnings("ignore", message="logm result may be inaccurate")
        theta = -np.real(linalg.logm(A))
    P = linalg.solve_discrete_lyapunov(A, theta @ Q + Q @ theta.T)
    return theta, (P + P.T) / 2


def ou_to_var(theta: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact one-day transition: A = exp(-Theta), Q = V - A V A^T with Theta V + V Theta^T = P."""
    A = linalg.expm(-theta)
    V = linalg.solve_continuous_lyapunov(theta, P)
    return A, V - A @ V @ A.T


def euler_maruyama(theta: np.ndarray, P: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """One trading day of Euler-Maruyama with m = 1/step sub-steps, in closed form: the sub-step recursion
    Y <- (I - Theta step) Y + sqrt(step) Sigma Z is linear and Gaussian, so the day-end value is exactly
    N(M^m Y, step sum_i M^i P M^iT) with M = I - Theta step."""
    m = int(round(1 / step))
    M = np.eye(len(theta)) - theta * step
    A, Q = np.eye(len(theta)), np.zeros_like(P)
    for _ in range(m):
        Q = M @ Q @ M.T + step * P
        A = M @ A
    return A, Q


def em_step(theta: np.ndarray) -> float:
    """h_EM = min(1/20, 0.1 / lambda_max(Theta)), rounded down to 1/integer so a day holds whole sub-steps."""
    lam = np.max(np.abs(np.linalg.eigvals(theta)))
    return 1.0 / np.ceil(1.0 / min(1 / 20, 0.1 / lam))


@dataclass
class OUFit:
    coef: np.ndarray  # (p, c) seasonal coefficients
    A: np.ndarray
    Q: np.ndarray
    theta: np.ndarray | None  # None when A has no real logarithm (the SKU then forecasts with the VAR(1))
    P: np.ndarray | None  # Sigma Sigma^T, None when theta is None or P is not positive definite
    n_harm: int
    weekday: bool

    def transition(self, scheme: str = "em") -> tuple[np.ndarray, np.ndarray]:
        """(A_eff, Q_eff) of one trading day: 'em' with h_EM, 'em1' with h = 1, 'exact' the fitted VAR(1)."""
        if self.P is None or scheme == "exact":
            return self.A, self.Q
        return euler_maruyama(self.theta, self.P, 1.0 if scheme == "em1" else em_step(self.theta))


def fit_ou(X: np.ndarray, design: np.ndarray, n_harm: int, weekday: bool, diagonal: bool = False) -> OUFit:
    """X: (n, c) observations, design: (n, p).  diagonal=True fits each component alone (no coupling)."""
    coef = np.linalg.lstsq(design, X, rcond=None)[0]
    Y = X - design @ coef
    if diagonal:
        parts = [fit_var1(Y[:, [i]]) for i in range(Y.shape[1])]
        A, Q = np.diag([p[0][0, 0] for p in parts]), np.diag([p[1][0, 0] for p in parts])
    else:
        A, Q = fit_var1(Y)
    theta, P = var_to_ou(A, Q)
    if P is not None and np.any(np.linalg.eigvalsh(P) <= 0):
        P = None
    return OUFit(coef, A, Q, theta, P, n_harm, weekday)


def simulate_paths(y0: np.ndarray, A: np.ndarray, Q: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Y paths from y0 (P, c) with per-pair transitions A, Q (P, c, c) and normals Z (P, S, n, c) -> (P, S, n, c)."""
    chol = np.linalg.cholesky(Q + 1e-12 * np.eye(Q.shape[-1]))
    out = np.empty(Z.shape)
    y = np.broadcast_to(y0[:, None, :], Z[:, :, 0].shape)
    for j in range(Z.shape[2]):
        y = np.einsum("pij,psj->psi", A, y) + np.einsum("pij,psj->psi", chol, Z[:, :, j])
        y = np.clip(y, -30, 30)  # h = 1 diverges when theta > 2; the cap keeps exp() finite
        out[:, :, j] = y
    return out


def harmonic_amplitude(coef: np.ndarray, component: int = 0) -> float:
    return float(np.hypot(coef[1, component], coef[2, component]))


def sorted_eigs(A: np.ndarray) -> np.ndarray:
    """Eigenvalues of A sorted descending by real part; a complex pair is reported by its modulus."""
    ev = np.linalg.eigvals(A)
    out = np.where(np.abs(ev.imag) > 1e-12, np.abs(ev), ev.real)
    return np.sort(out)[::-1]


def parametric_bootstrap(fit: OUFit, design: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict:
    """Refit on n_boot series simulated from the fitted model (exact VAR(1) transition, same calendar)."""
    n, c = design.shape[0], fit.A.shape[0]
    mu = design @ fit.coef
    V = linalg.solve_discrete_lyapunov(fit.A, fit.Q) if np.max(np.abs(np.linalg.eigvals(fit.A))) < 1 else fit.Q
    chol, cv = np.linalg.cholesky(fit.Q), np.linalg.cholesky(V + 1e-12 * np.eye(c))
    Z = rng.standard_normal((n, n_boot, c))
    Y = np.empty((n, n_boot, c))
    Y[0] = Z[0] @ cv.T
    for t in range(1, n):
        Y[t] = Y[t - 1] @ fit.A.T + Z[t] @ chol.T
    coefs, eigs, thetas = [], [], []
    for r in range(n_boot):
        f = fit_ou(mu + Y[:, r], design, fit.n_harm, fit.weekday)
        coefs.append(f.coef)
        eigs.append(sorted_eigs(f.A))
        thetas.append(f.theta if f.theta is not None else np.full((c, c), np.nan))
    return {"coef": np.array(coefs), "eigs": np.array(eigs), "theta": np.array(thetas)}


def amplitude_interval(est: np.ndarray, cov: np.ndarray, chi2: float) -> tuple[float, float]:
    """Projection interval of |(a, b)| over the confidence ellipse (z - est)^T cov^-1 (z - est) <= chi2."""
    phi = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
    ring = est[:, None] + np.linalg.cholesky(chi2 * cov) @ np.vstack([np.cos(phi), np.sin(phi)])
    norms = np.hypot(*ring)
    origin_inside = est @ np.linalg.solve(cov, est) <= chi2
    return (0.0 if origin_inside else float(norms.min())), float(norms.max())
