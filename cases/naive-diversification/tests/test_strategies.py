import numpy as np

from naive_diversification.metrics import drift, turnover_and_net
from naive_diversification.strategies import bayes_stein, ew_min_cd, min_c, moments, mv_c, weights


def random_cov(n, rng, vol=0.05):
    A = rng.standard_normal((n, n))
    C = A @ A.T / n + np.eye(n)
    d = 1 / np.sqrt(np.diag(C))
    return vol**2 * C * np.outer(d, d)


def test_bayes_stein_shrinks_toward_minimum_variance():
    rng = np.random.default_rng(4)
    n, m = 8, 120
    sigma = random_cov(n, rng)
    mu = np.full(n, 0.005)
    L = np.linalg.cholesky(sigma)
    phis, closer = [], []
    for _ in range(300):
        X = rng.standard_normal((m, n)) @ L.T + mu
        mh, S = moments(X)
        w = weights(mh, S, m, ["mv", "bs", "min"])
        mu_bs, _ = bayes_stein(mh, S, m)
        one = np.ones(n)
        mu_min = mh @ np.linalg.solve(S, one) / (one @ np.linalg.solve(S, one))
        phis.append(((mu_bs - mh) / (mu_min - mh)).mean())
        closer.append(np.abs(w["bs"] - w["min"]).sum() < np.abs(w["mv"] - w["min"]).sum())
    assert np.mean(phis) > 0.5
    assert np.mean(closer) > 0.5


def test_bayes_stein_hand_worked_n3():
    X = np.array([[0.02, 0.01, -0.01], [0.00, 0.03, 0.02], [-0.01, 0.00, 0.01], [0.03, -0.02, 0.00],
                  [0.01, 0.02, 0.03], [0.02, 0.01, -0.02], [-0.02, 0.01, 0.01], [0.01, -0.01, 0.02]])
    m, n = X.shape
    mh = X.mean(0)
    dev = X - mh
    St = dev.T @ dev / (m - n - 2)
    Sti = np.linalg.inv(St)
    one = np.ones(n)
    mu_min = (one @ Sti @ mh) / (one @ Sti @ one)
    e = mh - mu_min
    phi = (n + 2) / ((n + 2) + m * e @ Sti @ e)
    tau = m * phi / (1 - phi)
    mu_ref = (1 - phi) * mh + phi * mu_min
    S_ref = St * (1 + 1 / (m + tau)) + tau / (m * (m + 1 + tau)) * np.ones((n, n)) / (one @ Sti @ one)
    mu_bs, S_bs = bayes_stein(*moments(X), m)
    assert np.allclose(mu_bs, mu_ref, rtol=1e-12)
    assert np.allclose(S_bs, S_ref, rtol=1e-12)


def kkt_min_c(S, w, floor=0.0):
    g = S @ w
    free = w > floor + 1e-9
    lam = g[free].mean()
    assert np.allclose(g[free], lam, atol=1e-8 * np.abs(g).max() + 1e-12)
    assert (g[~free] >= lam - 1e-8 * np.abs(g).max()).all()
    assert np.isclose(w.sum(), 1, atol=1e-8) and (w >= floor - 1e-10).all()


def test_quadratic_programmes():
    rng = np.random.default_rng(5)
    n = 6
    v = rng.uniform(0.001, 0.004, n)
    S = np.diag(v)
    iv = (1 / v) / (1 / v).sum()
    assert np.allclose(min_c(S), iv, atol=1e-10)
    assert np.allclose(mv_c(np.full(n, 0.004), S), iv, atol=1e-10)
    assert np.allclose(min_c(S, 1 / n), np.full(n, 1 / n), atol=1e-10)
    for _ in range(20):
        S = random_cov(n, rng)
        kkt_min_c(S, min_c(S))
        kkt_min_c(S, min_c(S, 1 / (2 * n)), 1 / (2 * n))
        mu = rng.normal(0.003, 0.005, n)
        w = mv_c(mu, S)
        if w is not None:
            # mv_c returns x/1'x; the optimum satisfies x'mu = x'Sx, which recovers the scale of x
            x = (mu @ w) / (w @ S @ w) * w
            g = mu - S @ x
            assert np.allclose(g[x > 1e-10], 0, atol=1e-8) and (g[x <= 1e-10] <= 1e-8).all()


def test_ew_min_identity_and_expected_variance():
    n, m = 10, 120
    S = 0.002 * np.eye(n)
    w = weights(np.full(n, 0.005), S, m, ["ew-min"])["ew-min"]
    assert np.allclose(w, 1 / n)
    rng = np.random.default_rng(6)
    sigma = random_cov(n, rng)
    one = np.ones(n)
    b = one @ np.linalg.solve(sigma, one)
    _, d_star = ew_min_cd(sigma, np.linalg.solve(sigma, one), m)
    L = np.linalg.cholesky(sigma)
    q = []
    for _ in range(20_000):
        X = rng.standard_normal((m, n)) @ L.T
        Si1 = np.linalg.solve(moments(X)[1], one)
        q.append(Si1)
    q = np.array(q)
    grid = d_star + np.linspace(-0.5, 0.5, 21) * abs(d_star)
    ev = []
    for d in grid:
        W = (1 - d * b) / n + d * q
        ev.append(np.einsum("ri,ij,rj->r", W, sigma, W).mean())
    assert abs(grid[int(np.argmin(ev))] - d_star) <= 0.05 * abs(d_star) + 1e-12


def test_lw_min_identity():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((120, 10)) * 0.05
    w = weights(*moments(X), 120, ["lw-min"], X=X)["lw-min"]
    assert np.abs(w - 0.1).max() < 0.02


def test_turnover():
    rng = np.random.default_rng(8)
    R = rng.normal(0.005, 0.04, (12, 2))
    rf = np.full(12, 0.003)
    W = [np.array([0.3, 0.7])]
    for s in range(11):
        W.append(drift(W[-1], R[s], rf[s]))
    assert np.isclose(turnover_and_net(np.array(W), R, rf)[0], 0, atol=1e-14)
    R2 = np.array([[0.10, -0.10], [0.0, 0.0]])
    rf2 = np.zeros(2)
    # 1/N after (+10 %, -10 %): drifted (0.55, 0.45); back to (0.5, 0.5) trades 0.10, over 2 months
    assert np.isclose(turnover_and_net(np.full((2, 2), 0.5), R2, rf2)[0], 0.10 / 2)
