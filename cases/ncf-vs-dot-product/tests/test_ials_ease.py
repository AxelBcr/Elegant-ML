import numpy as np
from scipy.optimize import minimize

from ncf_vs_dot_product import ease, ials


def _data(seed=0, n_u=60, n_i=40, p=0.15):
    rng = np.random.default_rng(seed)
    return np.argwhere(rng.random((n_u, n_i)) < p), n_u, n_i


def test_user_solve_is_the_minimiser_of_its_quadratic():
    train, n_u, n_i = _data()
    model = ials.IALS(n_u, n_i, 6, np.random.default_rng(1), reg=0.05, alpha0=0.3)
    model.H = np.random.default_rng(2).normal(0, 0.3, model.H.shape)
    by_user, _ = ials.csr_pair(train, n_u, n_i)
    model.solve_side(*by_user, model.H, model.W)
    u = 3
    items = by_user[1][by_user[0][u]:by_user[0][u + 1]]
    lam = model.reg * (len(items) + model.alpha0 * n_i)
    H = model.H

    def f(w):
        return ((H[items] @ w - 1) ** 2).sum() + model.alpha0 * ((H @ w) ** 2).sum() + lam * w @ w

    def grad(w):
        return 2 * (H[items].T @ (H[items] @ w - 1) + model.alpha0 * H.T @ (H @ w) + lam * w)

    hess = 2 * (H[items].T @ H[items] + model.alpha0 * H.T @ H + lam * np.eye(6))
    opt = minimize(f, np.zeros(6), jac=grad, hess=lambda w: hess, method="trust-exact", options={"gtol": 1e-13})
    assert np.abs(opt.x - model.W[u]).max() < 1e-8


def test_loss_never_rises():
    train, n_u, n_i = _data(3)
    model = ials.IALS(n_u, n_i, 8, np.random.default_rng(4), reg=0.007, alpha0=0.3)
    by_user, by_item = ials.csr_pair(train, n_u, n_i)
    losses = [model.loss(by_user, by_item)]
    for _ in range(5):
        model.solve_side(*by_user, model.H, model.W)
        losses.append(model.loss(by_user, by_item))
        model.solve_side(*by_item, model.W, model.H)
        losses.append(model.loss(by_user, by_item))
    assert all(b <= a * (1 + 1e-12) for a, b in zip(losses, losses[1:])), losses


def test_ease_closed_form_solves_the_constrained_problem():
    train, n_u, n_i = _data(5)
    X = ease.interaction_matrix(train, n_u, n_i)
    lam = 7.0
    B = ease.fit_ease(X, lam)
    assert np.all(np.diag(B) == 0)
    Xd = X.toarray()
    G = Xd.T @ Xd
    for j in range(n_i):  # min ||x_j - X b||^2 + lam ||b||^2 s.t. b_j = 0, via its KKT system
        e = np.zeros(n_i)
        e[j] = 1
        K = np.block([[2 * (G + lam * np.eye(n_i)), e[:, None]], [e[None, :], np.zeros((1, 1))]])
        sol = np.linalg.solve(K, np.r_[2 * G[:, j], 0.0])
        assert np.abs(sol[:n_i] - B[:, j]).max() < 1e-8
    P = np.linalg.inv(G + lam * np.eye(n_i))
    off = ~np.eye(n_i, dtype=bool)
    assert np.allclose(B[off], (-P / np.diag(P)[None, :])[off], atol=1e-12)
