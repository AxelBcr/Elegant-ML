"""EASE of Steck (2019): item-item weights B = I - P diagMat(1 / diag P), P = (X'X + lambda I)^-1, score X B."""

import numpy as np
from scipy import sparse


def fit_ease(X: sparse.csr_matrix, lam: float) -> np.ndarray:
    G = (X.T @ X).toarray().astype(np.float64)
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    B = P / (-np.diag(P))
    B[np.diag_indices_from(B)] = 0.0
    return B


def interaction_matrix(train, n_users, n_items) -> sparse.csr_matrix:
    return sparse.csr_matrix((np.ones(len(train)), (train[:, 0], train[:, 1])), shape=(n_users, n_items))


class EASE:
    def __init__(self, train, n_users, n_items, lam):
        self.X = interaction_matrix(train, n_users, n_items)
        self.B = fit_ease(self.X, lam)

    def score_rows(self, users):
        return np.asarray(self.X[users] @ self.B)

    def n_params(self):
        return self.B.size - self.B.shape[0]
