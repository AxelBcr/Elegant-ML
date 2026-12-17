"""B-hurdle, an arm added after the results: demand from a hurdle model driven by a seasonal OU state.

Per SKU, on the trading-day clock, with the seasonal design of B:
  sale_t = 1{m_1(t) + Y1_t > 0}, Y1 an OU with unit stationary variance (a probit link on a latent propensity);
  d_t = sale_t exp(m_2(t) + Y2_t), Y2 an OU with stationary variance v_2, observed on sale days only;
  logit rho_t = m_3(t) + Y3_t, the yield, one more OU.
The components are uncoupled (ablation 5 found B's coupling inert).  Exact transitions:
Y_{t+k} | Y_t ~ N(phi^k Y_t, v (1 - phi^{2k})), phi = exp(-theta) in (0, 1).

Estimation: m_1 by probit maximum likelihood; phi_1 by the pairwise likelihood of consecutive sale indicators (the
latent pair is bivariate normal with correlation phi_1); m_2 by least squares on sale days; phi_2 and v_2 by Gaussian
maximum likelihood over consecutive sale days with their gaps; Y3 as B's VAR(1) in one dimension.  Y1 at the origin
is filtered from the sale history by a fully adapted particle filter.
"""

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

from .sde import fit_var1

PHI_BOUNDS = (1e-3, 0.99)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(40)


def bvn_cdf(h, k, r: float) -> np.ndarray:
    """P(X <= h, Y <= k) for a standard bivariate normal with correlation r: Phi(h) Phi(k) plus the integral of the
    density over the correlation from 0 to r (Plackett 1954), by 40-point Gauss-Legendre."""
    h, k = np.broadcast_arrays(np.asarray(h, float), np.asarray(k, float))
    s = (0.5 * r * (_GL_X + 1))[:, None]
    one = 1 - s ** 2
    hf, kf = h.ravel()[None], k.ravel()[None]
    dens = np.exp(-(hf ** 2 - 2 * s * hf * kf + kf ** 2) / (2 * one)) / (2 * np.pi * np.sqrt(one))
    out = special.ndtr(hf[0]) * special.ndtr(kf[0]) + 0.5 * r * (_GL_W[:, None] * dens).sum(0)
    return out.reshape(h.shape)


def fit_probit(s: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Coefficients g of P(s = 1) = Phi(X g) by maximum likelihood."""
    q = 2 * s - 1

    def nll(g):
        a = q * (X @ g)
        lp = special.log_ndtr(a)
        mills = np.exp(-0.5 * a ** 2 - 0.5 * np.log(2 * np.pi) - lp)
        return -lp.sum(), -X.T @ (q * mills)

    return optimize.minimize(nll, np.zeros(X.shape[1]), jac=True, method="BFGS").x


def fit_latent_phi(s: np.ndarray, m: np.ndarray) -> float:
    """phi_1 by the pairwise likelihood of (s_t, s_{t+1}); P(s_t = 1) = Phi(m_t)."""
    m0, m1 = m[:-1], m[1:]
    p0, p1 = special.ndtr(m0), special.ndtr(m1)
    a, b = s[:-1] > 0, s[1:] > 0

    def nll(phi):
        p11 = bvn_cdf(m0, m1, phi)
        p = np.where(a & b, p11, np.where(a, p0 - p11, np.where(b, p1 - p11, 1 - p0 - p1 + p11)))
        return -np.log(np.maximum(p, 1e-300)).sum()

    return float(optimize.minimize_scalar(nll, bounds=PHI_BOUNDS, method="bounded").x)


def fit_gapped_ou(z: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """(phi, v) of a zero-mean OU observed as z at increasing days t, by Gaussian maximum likelihood with the first
    value from the stationary law; v is profiled out."""
    gaps = np.diff(t)

    def v_hat(phi):
        w = 1 - phi ** (2 * gaps)
        return (z[0] ** 2 + ((z[1:] - phi ** gaps * z[:-1]) ** 2 / w).sum()) / len(z), w

    def nll(phi):
        v, w = v_hat(phi)
        return len(z) * np.log(v) + np.log(w).sum()

    phi = float(optimize.minimize_scalar(nll, bounds=PHI_BOUNDS, method="bounded").x)
    return phi, float(v_hat(phi)[0])


@dataclass
class HurdleFit:
    occ: np.ndarray  # (p,) probit coefficients of the seasonal sale propensity m_1
    phi_occ: float
    size: np.ndarray  # (p,) least-squares coefficients of the seasonal log size m_2
    phi_size: float
    v_size: float


def fit_hurdle(d: np.ndarray, design: np.ndarray) -> HurdleFit:
    """d: (n,) daily demand, design: (n, p)."""
    s = (d > 0).astype(float)
    g1 = fit_probit(s, design)
    idx = np.flatnonzero(s)
    z = np.log(d[idx])
    g2 = np.linalg.lstsq(design[idx], z, rcond=None)[0]
    phi2, v2 = fit_gapped_ou(z - design[idx] @ g2, idx)
    return HurdleFit(g1, fit_latent_phi(s, design @ g1), g2, phi2, v2)


def filter_step(y: np.ndarray, sale: np.ndarray, m: np.ndarray, phi: np.ndarray, rng: np.random.Generator):
    """Particles of Y1 on day t - 1 (J, S) to day t, given day t's sale indicator (J,) and propensity m (J,):
    resample by P(sale_t | Y1_{t-1}) (systematic), then draw Y1_t from its law truncated to agree with sale_t."""
    J, S = y.shape
    sd = np.sqrt(1 - phi ** 2)[:, None]
    pm = phi[:, None] * y
    sign = np.where(sale > 0, 1.0, -1.0)[:, None]
    a = np.clip(sign * (m[:, None] + pm) / sd, -37, None)  # P(observed sale state | particle) = Phi(a)
    la = special.log_ndtr(a)
    w = np.exp(la - la.max(1, keepdims=True))
    cw = np.cumsum(w, 1)
    cw /= cw[:, -1:]
    rows = np.arange(J)[:, None]
    pos = (rng.random((J, 1)) + np.arange(S)) / S
    k = np.searchsorted((cw + rows).ravel(), (pos + rows).ravel()).reshape(J, S) - rows * S
    k = np.clip(k, 0, S - 1)
    a, pm = np.take_along_axis(a, k, 1), np.take_along_axis(pm, k, 1)
    u = np.clip(rng.random((J, S)), 1e-12, 1 - 1e-12)
    return pm - sign * sd * special.ndtri(np.maximum(u * special.ndtr(a), 1e-300))


class HurdleModel:
    """Monthly refits for every SKU on the history before the month origin; paths and analytic demand quantiles."""

    def __init__(self, demand: np.ndarray, rho: np.ndarray | None, design: np.ndarray, starts: list[int], S: int,
                 key: int):
        self.d, self.design, self.starts, self.S, self.key = demand, design, starts, S, key
        self.lr = None if rho is None else special.logit(np.clip(rho, 1e-6, 1 - 1e-6))
        self.month = None
        self.log = []

    def refit(self, T: int):
        J = self.d.shape[1]
        fits = [fit_hurdle(self.d[:T, j], self.design[:T]) for j in range(J)]
        self.m1 = self.design @ np.array([f.occ for f in fits]).T  # (days, J)
        self.m2 = self.design @ np.array([f.size for f in fits]).T
        self.phi1 = np.array([f.phi_occ for f in fits])
        self.phi2 = np.array([f.phi_size for f in fits])
        self.v2 = np.array([f.v_size for f in fits])
        if self.lr is not None:
            coef = np.linalg.lstsq(self.design[:T], self.lr[:T], rcond=None)[0]
            self.mu3 = self.design @ coef
            a3, q3 = fit_var1((self.lr[:T] - self.mu3[:T])[:, None])
            self.a3, self.q3 = float(a3[0, 0]), float(q3[0, 0])
        rng = np.random.default_rng([self.key, T])
        self.y1 = rng.standard_normal((J, self.S))
        for t in range(T):
            self.y1 = filter_step(self.y1, self.d[t], self.m1[t], self.phi1, rng)
        self.filtered = T
        self.log.append(dict(origin=T, phi_occ=self.phi1.round(4).tolist(), phi_size=self.phi2.round(4).tolist(),
                             v_size=self.v2.round(4).tolist(), yield_ar=None if self.lr is None else self.a3))

    def update(self, t: int):
        T = max(s for s in self.starts if s <= t)
        if T != self.month:
            self.refit(T)
            self.month = T
        while self.filtered < t:
            rng = np.random.default_rng([self.key, self.filtered, 1])
            self.y1 = filter_step(self.y1, self.d[self.filtered], self.m1[self.filtered], self.phi1, rng)
            self.filtered += 1

    def _size_state(self, t):
        """Last sale day before t and its log-size deviation, per SKU (a SKU with no sale yet starts at 0)."""
        sold = self.d[:t] > 0
        last = t - 1 - np.argmax(sold[::-1], axis=0)
        e = np.where(sold.any(0), np.log(np.maximum(self.d[last, np.arange(len(last))], 1e-12))
                     - self.m2[last, np.arange(len(last))], 0.0)
        return last, e

    def paths(self, t: int, Z: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Demand (J, S, n) and yield (J, S, n) paths for days t .. t + n - 1; Z (J, S, n, 3): Z[..., 0] drives Y1,
        Z[..., 1] the yield, Z[..., 2] the log size."""
        last, e = self._size_state(t)
        g = (t - last)[:, None]
        y1 = self.y1
        y2 = self.phi2[:, None] ** g * e[:, None] + np.sqrt(self.v2[:, None] * (1 - self.phi2[:, None] ** (2 * g))) * Z[:, :, 0, 2]
        s1, s2 = np.sqrt(1 - self.phi1 ** 2)[:, None], np.sqrt(self.v2 * (1 - self.phi2 ** 2))[:, None]
        D = np.empty(Z.shape[:3])
        for k in range(n):
            y1 = self.phi1[:, None] * y1 + s1 * Z[:, :, k, 0]
            if k:
                y2 = self.phi2[:, None] * y2 + s2 * Z[:, :, k, 2]
            D[:, :, k] = (self.m1[t + k][:, None] + y1 > 0) * np.exp(np.clip(self.m2[t + k][:, None] + y2, -30, 30))
        if self.lr is None:
            return D, None
        y3 = np.full(Z.shape[:2], self.lr[t - 1] - self.mu3[t - 1])
        R = np.empty(Z.shape[:3])
        for k in range(n):
            y3 = self.a3 * y3 + np.sqrt(self.q3) * Z[:, :, k, 1]
            R[:, :, k] = special.expit(self.mu3[t + k] + y3)
        return D, R

    def demand_quantiles(self, t: int, levels: np.ndarray, n: int) -> np.ndarray:
        """(J, n, n_levels) quantiles of demand on days t .. t + n - 1: a point mass at 0 and a log-normal size."""
        k = np.arange(1, n + 1)
        r = self.phi1[:, None] ** k  # (J, n)
        arg = (self.m1[t:t + n].T[:, None] + r[:, None] * self.y1[:, :, None]) / np.sqrt(1 - r ** 2)[:, None]
        p1 = special.ndtr(arg).mean(1)  # (J, n)
        last, e = self._size_state(t)
        g = t + k[None] - 1 - last[:, None]
        mean = self.m2[t:t + n].T + self.phi2[:, None] ** g * e[:, None]
        sd = np.sqrt(self.v2[:, None] * (1 - self.phi2[:, None] ** (2 * g)))
        p0 = (1 - p1)[..., None]
        u = np.clip((levels - p0) / np.maximum(p1[..., None], 1e-12), 1e-12, 1 - 1e-12)
        q = np.exp(np.clip(mean[..., None] + sd[..., None] * special.ndtri(u), -30, 30))
        return np.where(levels > p0, q, 0.0)
