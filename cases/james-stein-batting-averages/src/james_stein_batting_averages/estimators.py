"""Brown's predictors (Section 4) and the ablation rules, all on the arcsine scale.

Every rule takes the first-half values X (radians) and their known variances s2 = 1 / (4 N1) of one fitting set.
"""

import numpy as np
from scipy import optimize


def wmean(X, s2):
    w = 1.0 / s2
    return float(w @ X / w.sum())


def js_reg(X, s2, Z):
    """Positive-part James-Stein toward the weighted least-squares fit on Z (weights 1 / s2), constant P - q - 2.

    With Z a column of ones this is eq. 4.17 (constant P - 3, centre the weighted mean); with two group indicators it
    shrinks toward the two group means (constant P - 4). Returns (delta, beta, B).
    """
    P, q = Z.shape
    w = 1.0 / s2
    beta = np.linalg.solve((Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ X)
    fit = Z @ beta
    B = (P - q - 2) / float(w @ (X - fit) ** 2)
    return fit + max(0.0, 1.0 - B) * (X - fit), beta, B


def js(X, s2):
    d, beta, B = js_reg(X, s2, np.ones((len(X), 1)))
    return d, float(beta[0]), B


def sure_js(X, s2, Z=None):
    """Stein's unbiased estimate of the unweighted risk sum (delta_i - theta_i)^2 of `js_reg` (derivatives of the
    centre and of B included)."""
    Z = np.ones((len(X), 1)) if Z is None else Z
    P, q = Z.shape
    c = P - q - 2
    w = 1.0 / s2
    A = np.linalg.inv((Z * w[:, None]).T @ Z)
    hat = w * np.einsum("ij,jk,ik->i", Z, A, Z)  # diagonal of Z A Z^T W
    d, beta, B = js_reg(X, s2, Z)
    r = X - Z @ beta
    S = float(w @ r ** 2)
    if B < 1:
        dd = hat + (1 - B) * (1 - hat) + 2 * c * w * r ** 2 / S ** 2
    else:
        dd = hat
    return float(np.sum(s2 + (d - X) ** 2 + 2 * s2 * (dd - 1)))


def eb_mm(X, s2, one_step: bool = False):
    """EB(MM): eq. 4.6 solved by fixed-point iteration from mu = mean(X) (eq. 4.7). Returns (delta, mu, tau2)."""
    P = len(X)
    S = (P - 1) / P * s2.sum()
    mu = X.mean()
    for _ in range(100_000):
        t2 = max(0.0, (float(np.sum((X - mu) ** 2)) - S) / (P - 1))
        w = 1.0 / (t2 + s2)
        mu_new = float(w @ X / w.sum())
        done = one_step or abs(mu_new - mu) < 1e-15
        mu = mu_new
        if done:
            break
    return mu + t2 / (t2 + s2) * (X - mu), mu, t2


def _ml_parts(X, s2, t):
    w = 1.0 / (t + s2)
    mu = float(w @ X / w.sum())
    r = X - mu
    return w, mu, r


def ml_score(X, s2, t):
    """Second equation of eq. 4.8: sum r^2 / (t + s2)^2 - sum 1 / (t + s2)."""
    w, _, r = _ml_parts(X, s2, t)
    return float(np.sum(r * r * w * w) - w.sum())


def eb_ml(X, s2):
    """EB(ML): maximum likelihood (mu, tau2) under X ~ N(mu, tau2 + s2) (eqs. 4.8 and 4.9), boundary tau2 = 0 allowed.

    Returns (delta, mu, tau2)."""

    def loglik(t):
        w, _, r = _ml_parts(X, s2, t)
        return 0.5 * np.sum(np.log(w)) - 0.5 * float(w @ r ** 2)

    hi = 2 * float(np.sum((X - X.mean()) ** 2)) / len(X) + s2.max()
    grid = np.concatenate([[0.0], np.geomspace(1e-12, hi, 600)])
    f = np.array([ml_score(X, s2, t) for t in grid])
    cands = [0.0] if f[0] <= 0 else []
    for a, b, fa, fb in zip(grid[:-1], grid[1:], f[:-1], f[1:]):
        if fa > 0 >= fb:
            cands.append(optimize.brentq(lambda t: ml_score(X, s2, t), a, b, xtol=1e-20, rtol=1e-15, maxiter=500))
    t2 = max(cands, key=loglik)
    _, mu, _ = _ml_parts(X, s2, t2)
    return mu + t2 / (t2 + s2) * (X - mu), mu, t2


def hb(X, s2, M: int = 512, tol: float = 1e-6):
    """Harmonic-prior Bayes (eq. 4.16 and p. 20): flat priors on mu and gamma = tau^2, mu integrated in closed form,
    gamma integrated over omega = s0 / (gamma + s0) by the midpoint rule, M doubled until every delta moves by less
    than `tol`. Returns (delta, M)."""
    s0 = s2.min()
    prev = None
    while True:
        om = (np.arange(M) + 0.5) / M
        g = s0 * (1 - om) / om
        W = 1.0 / (g[:, None] + s2[None, :])
        sw = W.sum(axis=1)
        mu = (W @ X) / sw
        r = X[None, :] - mu[:, None]
        lp = 0.5 * np.log(W).sum(axis=1) - 0.5 * np.log(sw) - 0.5 * (W * r * r).sum(axis=1) + np.log(s0 / om ** 2)
        p = np.exp(lp - lp.max())
        p /= p.sum()
        delta = mu @ p + (p[:, None] * g[:, None] * W * r).sum(axis=0)
        if prev is not None and np.max(np.abs(delta - prev)) < tol:
            return delta, M
        prev, M = delta, 2 * M


def h_for(P: int) -> float:
    """Brown's bandwidths (p. 19): 0.25 for more than 200 batters, 0.30 otherwise."""
    return 0.25 if P > 200 else 0.30


def npeb(X, s2, h: float | None = None):
    """Brown and Greenshtein's kernel rule (eqs. 4.13 and 4.14): delta_i = X_i + s2_i g'(X_i) / g(X_i), batter k in the
    sum for i when s2_k < (1 + h) s2_i, with kernel variance (1 + h) max(s2_k, s2_i) - s2_k."""
    h = h_for(len(X)) if h is None else h
    d = np.empty_like(X, dtype=float)
    for lo in range(0, len(X), 1000):
        b = slice(lo, lo + 1000)
        si, sk = s2[b, None], s2[None, :]
        v = (1 + h) * np.maximum(sk, si) - sk
        diff = X[b, None] - X[None, :]
        K = np.where((1 + h) * si > sk, np.exp(-0.5 * diff ** 2 / v) / np.sqrt(v), 0.0)
        d[b] = X[b] + s2[b] * (-(K * diff / v).sum(axis=1)) / K.sum(axis=1)
    return d


def npmle(X, s2, m: int = 300, tol: float = 1e-10, maxit: int = 10_000):
    """Kiefer-Wolfowitz NPMLE of the prior on m grid points over [min X, max X], EM from uniform weights, stopped when
    the log-likelihood gains less than `tol`; returns (posterior means, EM steps)."""
    t = np.linspace(X.min(), X.max(), m)
    s = np.sqrt(s2)
    L = np.exp(-0.5 * ((X[:, None] - t[None, :]) / s[:, None]) ** 2) / s[:, None]
    w = np.full(m, 1.0 / m)
    f = L @ w
    ll = np.log(f).sum()
    for it in range(1, maxit + 1):
        w = w * (L.T @ (1.0 / f)) / len(X)
        f = L @ w
        ll_new = np.log(f).sum()
        gain, ll = ll_new - ll, ll_new
        if gain < tol:
            break
    return (L @ (w * t)) / f, it


def fay_herriot(X, s2, Z):
    """Fay and Herriot (1979): shrinkage toward the regression on Z, tau2 from sum r^2 / (tau2 + s2) = P - q."""
    P, q = Z.shape

    def fit(t):
        w = 1.0 / (t + s2)
        beta = np.linalg.solve((Z * w[:, None]).T @ Z, (Z * w[:, None]).T @ X)
        return Z @ beta, w

    def F(t):
        f, w = fit(t)
        return float(w @ (X - f) ** 2) - (P - q)

    if F(0.0) <= 0:
        t2 = 0.0
    else:
        hi = float(np.var(X)) + s2.max()
        while F(hi) > 0:
            hi *= 2
        t2 = optimize.brentq(F, 0.0, hi, xtol=1e-16)
    f, _ = fit(t2)
    return f + t2 / (t2 + s2) * (X - f), t2


def grouped(fn, X, s2, g, **kw):
    """Apply a rule returning delta (or (delta, ...)) separately within each value of g."""
    d = np.empty_like(X, dtype=float)
    for v in np.unique(g):
        m = g == v
        out = fn(X[m], s2[m], **kw)
        d[m] = out[0] if isinstance(out, tuple) else out
    return d
