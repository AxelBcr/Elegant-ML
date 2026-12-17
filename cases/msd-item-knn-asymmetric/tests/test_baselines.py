import numpy as np
import scipy.sparse as sp

from msd_item_knn_asymmetric import ease, ials


def test_ease_columns_are_ridge_regressions():
    rng = np.random.default_rng(0)
    X = (rng.random((200, 40)) < 0.2).astype(np.float64)
    csr = sp.csr_matrix(X.astype(np.int32))
    songs = np.arange(40)
    G = ease.gram(csr, songs)
    np.testing.assert_array_equal(G, X.T @ X)
    lam = 7.0
    B = ease.weights(ease.inverse(G, lam))
    assert np.all(np.diag(B) == 0)
    for j in range(40):
        o = np.delete(np.arange(40), j)
        beta = np.linalg.solve(X[:, o].T @ X[:, o] + lam * np.eye(39), X[:, o].T @ X[:, j])
        np.testing.assert_allclose(B[o, j], beta, rtol=0, atol=1e-8)


def test_ease_inverse_float32_close_to_float64():
    rng = np.random.default_rng(1)
    X = sp.csr_matrix((rng.random((500, 60)) < 0.1).astype(np.int32))
    G = ease.gram(X, np.arange(60))
    p64 = ease.inverse(G, 5.0)
    p32 = ease.inverse(G, 5.0, np.float32)
    np.testing.assert_allclose(p32, p64, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(p64, np.linalg.inv(G + 5.0 * np.eye(60)), atol=1e-10)


def test_ials_fold_in_matches_closed_form():
    rng = np.random.default_rng(2)
    train = sp.csr_matrix((rng.random((400, 120)) < 0.08).astype(np.int32) * rng.integers(1, 9, (400, 120)))
    vis = sp.csr_matrix((rng.random((20, 120)) < 0.1).astype(np.int32) * rng.integers(1, 9, (20, 120)))
    for logcount in (False, True):
        m = ials.fit(train, factors=8, reg=3.0, alpha=10.0, logcount=logcount, iterations=4)
        U = ials.fold_in(m, vis, logcount)
        Y = m.item_factors.astype(np.float64)
        V = ials.transform(vis, logcount)
        for u in range(vis.shape[0]):
            idx = V.indices[V.indptr[u] : V.indptr[u + 1]]
            c = 10.0 * V.data[V.indptr[u] : V.indptr[u + 1]].astype(np.float64)
            A = Y.T @ Y + (Y[idx].T * (c - 1.0)) @ Y[idx] + 3.0 * np.eye(8)
            x = np.linalg.solve(A, Y[idx].T @ c)
            np.testing.assert_allclose(U[u], x, rtol=1e-3, atol=1e-3 * np.abs(x).max())


def test_ials_exact_fold_in_matches_closed_form():
    rng = np.random.default_rng(3)
    train = sp.csr_matrix((rng.random((400, 120)) < 0.08).astype(np.int32) * rng.integers(1, 9, (400, 120)))
    vis = sp.csr_matrix((rng.random((20, 120)) < 0.1).astype(np.int32) * rng.integers(1, 9, (20, 120)))
    for logcount in (False, True):
        m = ials.fit(train, factors=8, reg=0.3, alpha=51.0, logcount=logcount, iterations=4, limit_all_blas=False)
        U = ials.fold_in_exact(m, vis, logcount, chunk=7)
        Y = m.item_factors.astype(np.float64)
        V = ials.transform(vis, logcount)
        for u in range(vis.shape[0]):
            idx = V.indices[V.indptr[u] : V.indptr[u + 1]]
            c = 51.0 * V.data[V.indptr[u] : V.indptr[u + 1]].astype(np.float64)
            A = Y.T @ Y + (Y[idx].T * (c - 1.0)) @ Y[idx] + 0.3 * np.eye(8)
            x = np.linalg.solve(A, Y[idx].T @ c)
            np.testing.assert_allclose(U[u], x, rtol=1e-5, atol=1e-6 * np.abs(x).max())
