"""Post-hoc calibrators. Each has fit(z, y) on calibration logits and predict(z) -> Out(q, conf, pred).

Scaling maps (TS, VS, MS, MS-ODIR) act on logits; binning maps (HB, Iso, BBQ, conf-HB and the ablation-4
variants) act on the softmax probabilities s = softmax(z). Everything is float64.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

from .metrics import log_softmax, nll, softmax, width_bins

ODIR_GRID = [10.0 ** e for e in range(-4, 7)]


@dataclass
class Out:
    q: np.ndarray
    conf: np.ndarray
    pred: np.ndarray


def out_from_q(q: np.ndarray) -> Out:
    return Out(q, q.max(axis=1), q.argmax(axis=1))


def renormalise(q: np.ndarray) -> np.ndarray:
    """Rows divided by their sum; a row summing to 0 becomes uniform."""
    s = q.sum(axis=1, keepdims=True)
    return np.where(s > 0, q / np.where(s > 0, s, 1.0), 1.0 / q.shape[1])


class Uncal:
    def fit(self, z, y):
        return self

    def predict(self, z):
        return out_from_q(softmax(z))


def ts_objective(beta: float, z, y) -> float:
    """f(beta) = sum_i [logsumexp(beta z_i) - beta z_{i y_i}]."""
    a = beta * z
    m = a.max(axis=1)
    return float((m + np.log(np.exp(a - m[:, None]).sum(axis=1))).sum() - a[np.arange(len(y)), y].sum())


def ts_derivatives(beta: float, z, y):
    q = softmax(beta * z)
    ez = (q * z).sum(axis=1)
    return float((ez - z[np.arange(len(y)), y]).sum()), float(((q * z * z).sum(axis=1) - ez ** 2).sum())


class TS:
    def fit(self, z, y):
        res = minimize_scalar(ts_objective, bounds=(0.01, 10.0), method="bounded", args=(z, y),
                              options={"xatol": 1e-10})
        self.beta = float(res.x)
        f1, f2 = ts_derivatives(self.beta, z, y)
        self.grad_ok = abs(f1) < 1e-6 * len(y)
        self.T = 1.0 / self.beta
        self.se_beta = f2 ** -0.5
        self.se_T = self.se_beta / self.beta ** 2
        return self

    def predict(self, z):
        return out_from_q(softmax(self.beta * z))

    def moment_residual(self, z, y) -> float:
        """(1/n) sum_i (z_{i y_i} - sum_k q_ik z_ik) with q = softmax(beta z)."""
        q = softmax(self.beta * z)
        return float((z[np.arange(len(y)), y] - (q * z).sum(axis=1)).mean())


def affine_loss(theta, z, y, mode: str, lam: float = 0.0, mu: float = 0.0):
    """Mean NLL of softmax(w*z + b) (mode "vs") or softmax(z W^T + b) (mode "ms"), plus the ODIR penalty
    lam/(K(K-1)) sum_{j!=k} W_jk^2 + mu/K sum_k b_k^2; returns (loss, gradient)."""
    n, K = z.shape
    if mode == "vs":
        w, b = theta[:K], theta[K:]
        a = z * w + b
    else:
        W, b = theta[:K * K].reshape(K, K), theta[K * K:]
        a = z @ W.T + b
    ls = log_softmax(a)
    rows = np.arange(n)
    loss = -ls[rows, y].mean()
    g = np.exp(ls)
    g[rows, y] -= 1.0
    g /= n
    gb = g.sum(axis=0)
    if mode == "vs":
        return loss, np.concatenate([(g * z).sum(axis=0), gb])
    gW = g.T @ z
    if lam:
        off = W.copy()
        np.fill_diagonal(off, 0.0)
        loss += lam / (K * (K - 1)) * (off ** 2).sum()
        gW += 2.0 * lam / (K * (K - 1)) * off
    if mu:
        loss += mu / K * (b ** 2).sum()
        gb = gb + 2.0 * mu / K * b
    return loss, np.concatenate([gW.ravel(), gb])


class VS:
    def fit(self, z, y, beta=None):
        K = z.shape[1]
        beta = TS().fit(z, y).beta if beta is None else beta
        x0 = np.concatenate([np.full(K, beta), np.zeros(K)])
        r = minimize(affine_loss, x0, args=(z, y, "vs"), jac=True, method="L-BFGS-B",
                     options={"gtol": 1e-8, "maxiter": 5000})
        self.w, self.b, self.nit = r.x[:K], r.x[K:], int(r.nit)
        return self

    def predict(self, z):
        return out_from_q(softmax(z * self.w + self.b))


class MS:
    """Matrix scaling: Guo's unregularised arm (odir=False) or Kull's MS-ODIR with its own stopping rule."""

    def __init__(self, lam: float = 0.0, mu: float = 0.0, odir: bool = False):
        self.lam, self.mu, self.odir = lam, mu, odir

    def fit(self, z, y, beta=None, start=None):
        K = z.shape[1]
        if start is None:
            beta = TS().fit(z, y).beta if beta is None else beta
            start = np.concatenate([(beta * np.eye(K)).ravel(), np.zeros(K)])
        opts = {"gtol": 1e-7, "maxiter": 2000} if self.odir else {"gtol": 1e-6, "maxiter": 500}
        r = minimize(affine_loss, start, args=(z, y, "ms", self.lam, self.mu), jac=True, method="L-BFGS-B",
                     options=opts)
        self.theta, self.nit, self.cal_loss = r.x, int(r.nit), float(r.fun)
        self.W, self.b = r.x[:K * K].reshape(K, K), r.x[K * K:]
        return self

    def predict(self, z):
        return out_from_q(softmax(z @ self.W.T + self.b))

    def zero_offdiag(self) -> "MSZero":
        return MSZero(np.diag(self.W).copy(), self.b.copy())

    def offdiag_norm(self) -> float:
        off = self.W - np.diag(np.diag(self.W))
        return float(np.sqrt((off ** 2).sum()))


@dataclass
class MSZero:
    """MS-ODIR with its off-diagonal weights set to 0 (Kull Table 21, MS-ODIR-zero)."""

    w: np.ndarray
    b: np.ndarray

    def predict(self, z):
        return out_from_q(softmax(z * self.w + self.b))


def odir_cv_loss(z, y, lam: float, mu: float, fold: int) -> float:
    """Validation NLL of one KFold(5, shuffle, random_state=0) fold for MS-ODIR(lam, mu) started at beta I."""
    tr, va = list(KFold(5, shuffle=True, random_state=0).split(z))[fold]
    m = MS(lam, mu, odir=True).fit(z[tr], y[tr])
    return nll(m.predict(z[va]).q, y[va])


class HB:
    """Guo's one-vs-all histogram binning: 15 equal-width bins per class, empty bin -> its midpoint."""

    def __init__(self, n_bins: int = 15):
        self.nb = n_bins

    def fit(self, z, y):
        s = softmax(z)
        n, K = s.shape
        idx = width_bins(s, self.nb) + self.nb * np.arange(K)
        cnt = np.bincount(idx.ravel(), minlength=K * self.nb).reshape(K, self.nb)
        pos = np.bincount(idx[np.arange(n), y], minlength=K * self.nb).reshape(K, self.nb)
        mid = (np.arange(self.nb) + 0.5) / self.nb
        self.theta = np.where(cnt > 0, pos / np.maximum(cnt, 1), mid)
        return self

    def probs(self, z):
        idx = width_bins(softmax(z), self.nb)
        return renormalise(np.take_along_axis(self.theta.T, idx, axis=0))

    def predict(self, z):
        return out_from_q(self.probs(z))


class HBMass:
    """Ablation 4: one-vs-all histogram binning with 15 equal-mass bins per class (inverted_cdf quantile edges)."""

    def __init__(self, n_bins: int = 15):
        self.nb = n_bins

    def fit(self, z, y):
        s = softmax(z)
        self.models = [fit_bins(s[:, k], (y == k).astype(np.float64), self.nb) for k in range(s.shape[1])]
        return self

    def probs(self, z):
        s = softmax(z)
        return renormalise(np.column_stack([apply_bins(m, s[:, k]) for k, m in enumerate(self.models)]))

    def predict(self, z):
        return out_from_q(self.probs(z))


class Iso:
    def fit(self, z, y):
        s = softmax(z)
        self.models = [IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds="clip")
                       .fit(s[:, k], (y == k).astype(np.float64)) for k in range(s.shape[1])]
        return self

    def probs(self, z):
        s = softmax(z)
        return renormalise(np.column_stack([m.predict(s[:, k]) for k, m in enumerate(self.models)]))

    def predict(self, z):
        return out_from_q(self.probs(z))


def bbq_models(xs: np.ndarray, ts: np.ndarray, B: int):
    """One BBQ binning model with B equal-frequency bins on sorted scores xs with sorted 0/1 targets ts.
    Returns (inner edges, bin predictions, log marginal likelihood). Coinciding edges (ties) and edges at 0 or 1
    would make zero-width bins; they drop out, and the prior strength N'/B uses the bins that remain."""
    n = len(xs)
    cut = (np.arange(1, B) * n) // B
    inner = (xs[cut - 1] + xs[cut]) / 2.0
    inner = np.unique(inner[(inner > 0.0) & (inner < 1.0)])
    B = len(inner) + 1
    edges = np.concatenate([[0.0], inner, [1.0]])
    upto = np.searchsorted(xs, inner, side="right")
    lo, hi = np.concatenate([[0], upto]), np.concatenate([upto, [n]])
    cpos = np.concatenate([[0.0], np.cumsum(ts)])
    Nb = (hi - lo).astype(np.float64)
    mb = cpos[hi] - cpos[lo]
    nb = Nb - mb
    # Softmax scores reach 1e-300 and 1 - 1e-17; the floor keeps alpha_b, beta_b > 0 after rounding.
    p = np.clip((edges[:-1] + edges[1:]) / 2.0, 1e-12, 1 - 1e-12)
    a0 = 2.0 / B
    al, be = a0 * p, a0 * (1.0 - p)
    ll = np.sum(gammaln(a0) - gammaln(Nb + a0) + gammaln(mb + al) - gammaln(al) + gammaln(nb + be) - gammaln(be))
    return inner, (mb + al) / (Nb + al + be), float(ll)


class BBQ:
    """Naeini et al. (2015) Bayesian binning into quantiles, one-vs-all as in Guo, N' = 2, C = 10."""

    def fit(self, z, y):
        s = softmax(z)
        n, K = s.shape
        B_lo, B_hi = int(np.ceil(n ** (1 / 3) / 10)), int(np.floor(10 * n ** (1 / 3)))
        self.B_range = (max(B_lo, 1), B_hi)
        self.models = []
        for k in range(K):
            o = np.argsort(s[:, k], kind="stable")
            xs, ts = s[o, k], (y[o] == k).astype(np.float64)
            fits = [bbq_models(xs, ts, B) for B in range(self.B_range[0], self.B_range[1] + 1)]
            ll = np.array([f[2] for f in fits])
            if not np.all(np.isfinite(ll)):
                raise FloatingPointError(f"BBQ log marginal likelihood not finite for class {k}")
            w = np.exp(ll - ll.max())
            keep = np.flatnonzero(w >= 1e-8)
            w = w[keep] / w[keep].sum()
            self.models.append([(fits[i][0], fits[i][1], wi) for i, wi in zip(keep, w)])
        return self

    def probs(self, z):
        s = softmax(z)
        q = np.zeros_like(s)
        for k, ms in enumerate(self.models):
            for inner, theta, w in ms:
                q[:, k] += w * theta[np.searchsorted(inner, s[:, k], side="left")]
        return renormalise(q)

    def predict(self, z):
        return out_from_q(self.probs(z))


def fit_bins(x: np.ndarray, t: np.ndarray, n_bins: int):
    """Equal-mass bins on x with inverted_cdf quantile edges, right-closed (first closed at 0); calibration counts
    use the same intervals as test points. Zero-width bins hold no point and drop out; an empty bin of positive
    width (possible only at the top, under ties) takes the value of the nearest non-empty bin below."""
    inner = np.quantile(x, np.arange(1, n_bins) / n_bins, method="inverted_cdf")
    idx = np.searchsorted(inner, x, side="left")
    cnt = np.bincount(idx, minlength=n_bins)
    pos = np.bincount(idx, weights=t, minlength=n_bins)
    theta = np.full(n_bins, np.nan)
    theta[cnt > 0] = pos[cnt > 0] / cnt[cnt > 0]
    for j in range(n_bins):
        if np.isnan(theta[j]):
            below = np.flatnonzero(~np.isnan(theta[:j]))
            theta[j] = theta[below[-1]] if len(below) else theta[np.flatnonzero(~np.isnan(theta))[0]]
    return inner, theta


def apply_bins(model, x):
    inner, theta = model
    return theta[np.searchsorted(inner, x, side="left")]


def complete(z: np.ndarray, pred: np.ndarray, h: np.ndarray) -> np.ndarray:
    """q_pred = h, q_k = (1 - h) exp(z_k - z_pred) / sum_{j != pred} exp(z_j - z_pred), computed stably."""
    n = len(pred)
    rows = np.arange(n)
    a = z - z[rows, pred][:, None]
    a[rows, pred] = -np.inf
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    q = (1.0 - h)[:, None] * e / e.sum(axis=1, keepdims=True)
    q[rows, pred] = h
    return q


class ConfHB:
    """Gupta and Ramdas (2022) Alg. 1: histogram binning of the confidence against correctness, prediction kept."""

    def __init__(self, n_bins: int = 15):
        self.nb = n_bins

    def fit(self, z, y):
        s = softmax(z)
        pred = s.argmax(axis=1)
        self.model = fit_bins(s.max(axis=1), (pred == y).astype(np.float64), self.nb)
        return self

    def confidence(self, c):
        return apply_bins(self.model, c)

    def predict(self, z):
        s = softmax(z)
        pred = s.argmax(axis=1)
        h = self.confidence(s.max(axis=1))
        return Out(complete(z, pred, h), h, pred)


class ConfIso(ConfHB):
    """Ablation 4: isotonic regression of correctness on the confidence, prediction kept."""

    def fit(self, z, y):
        s = softmax(z)
        pred = s.argmax(axis=1)
        self.iso = IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds="clip").fit(
            s.max(axis=1), (pred == y).astype(np.float64))
        return self

    def confidence(self, c):
        return self.iso.predict(c)


class TopLabelHB:
    """Gupta and Ramdas (2022) Alg. 2: for each predicted class, 15 equal-mass bins of the confidence against
    correctness. A class never predicted on the calibration set keeps its uncalibrated confidence."""

    def __init__(self, n_bins: int = 15):
        self.nb = n_bins

    def fit(self, z, y):
        s = softmax(z)
        pred, c = s.argmax(axis=1), s.max(axis=1)
        self.models = {}
        for k in np.unique(pred):
            m = pred == k
            self.models[int(k)] = fit_bins(c[m], (y[m] == k).astype(np.float64), self.nb)
        return self

    def predict(self, z):
        s = softmax(z)
        pred, c = s.argmax(axis=1), s.max(axis=1)
        h = c.copy()
        for k, model in self.models.items():
            m = pred == k
            if m.any():
                h[m] = apply_bins(model, c[m])
        return Out(complete(z, pred, h), h, pred)


class KeepPred:
    """Ablation 4: a one-vs-all binning method read with the original prediction kept; the confidence is the
    predicted class's renormalised probability."""

    def __init__(self, base):
        self.base = base

    def fit(self, z, y):
        self.base.fit(z, y)
        return self

    def predict(self, z):
        q = self.base.probs(z)
        pred = softmax(z).argmax(axis=1)
        return Out(q, q[np.arange(len(pred)), pred], pred)
