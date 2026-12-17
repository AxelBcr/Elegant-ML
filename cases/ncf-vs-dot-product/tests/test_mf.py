import numpy as np
from scipy.stats import spearmanr

from ncf_vs_dot_product import mf


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _state(rng):
    return rng.normal(0, 0.5, (3, 2)), rng.normal(0, 0.5, (4, 2)), rng.normal(0, 0.1, 3), rng.normal(0, 0.1, 4), \
        np.array([0.05])


def test_one_sgd_step_matches_the_script_order():
    lr, reg = 0.1, 0.01
    for y, order in ((1.0, 0), (0.0, 1)):
        P, Q, bu, bi, b = _state(np.random.default_rng(1))
        u, i = (1, 2) if y else (1, 3)  # example 1 is the negative of positive pair 0: user 1, item neg_i[0] = 3
        P0, Q0, bu0, bi0, b0 = P.copy(), Q.copy(), bu.copy(), bi.copy(), b.copy()
        mf.sgd_epoch(np.array([order], np.int32), np.array([1], np.int32), np.array([2], np.int32),
                     np.array([3], np.int32), 1, P, Q, bu, bi, b, lr, reg, True)
        z = b0[0] + bu0[u] + bi0[i] + P0[u] @ Q0[i]
        e = y - _sig(z)
        p_new = P0[u] + lr * (e * Q0[i] - reg * P0[u])
        q_new = Q0[i] + lr * (e * p_new - reg * Q0[i])
        assert np.allclose(P[u], p_new, atol=1e-15) and np.allclose(Q[i], q_new, atol=1e-15)
        assert np.isclose(bu[u], bu0[u] + lr * (e - reg * bu0[u]))
        assert np.isclose(bi[i], bi0[i] + lr * (e - reg * bi0[i]))
        assert np.isclose(b[0], b0[0] + lr * (e - reg * b0[0]))
        others = [r for r in range(3) if r != u]
        assert np.array_equal(P[others], P0[others])


def _small_problem(seed=0):
    rng = np.random.default_rng(seed)
    return np.unique(np.c_[rng.integers(0, 50, 600), rng.integers(0, 30, 600)], axis=0)


def test_loss_falls_without_regularisation():
    train = _small_problem()
    model = mf.MF(50, 30, 8, np.random.default_rng(0))
    pos_u, pos_i = train[:, 0].astype(np.int32), train[:, 1].astype(np.int32)
    rng = np.random.default_rng(1)
    losses = [model.epoch(pos_u, pos_i, 30, 8, 0.002, 0.0, rng) for _ in range(5)]
    assert all(b < a for a, b in zip(losses, losses[1:])), losses


def test_same_seed_same_parameters():
    train = _small_problem()
    a, _ = mf.train_mf(train, 50, 30, 8, 3, np.random.default_rng(5))
    b, _ = mf.train_mf(train, 50, 30, 8, 3, np.random.default_rng(5))
    assert np.array_equal(a.P, b.P) and np.array_equal(a.Q, b.Q) and np.array_equal(a.bi, b.bi)


def test_recovers_a_low_rank_logistic_model():
    rng = np.random.default_rng(42)
    n_u, n_i = 1000, 300
    beta = rng.normal(-2.0, 0.5, n_i)
    U, V = rng.normal(0, 0.7, (n_u, 4)), rng.normal(0, 0.7, (n_i, 4))
    logit = beta[None, :] + U @ V.T
    y = rng.random((n_u, n_i)) < _sig(logit)
    train = np.argwhere(y)
    model, _ = mf.train_mf(train, n_u, n_i, 8, 256, np.random.default_rng(7))  # 64 epochs at lr 0.002 stop short (0.52)
    scores = model.score_rows(np.arange(n_u))
    rho_mf, rho_pop = [], []
    for u in range(n_u):
        unobs = ~y[u]
        rho_mf.append(spearmanr(scores[u, unobs], logit[u, unobs])[0])
        rho_pop.append(spearmanr(beta[unobs], logit[u, unobs])[0])
    assert np.mean(rho_mf) >= 0.7, np.mean(rho_mf)
    assert np.mean(rho_mf) >= np.mean(rho_pop) + 0.15, (np.mean(rho_mf), np.mean(rho_pop))
