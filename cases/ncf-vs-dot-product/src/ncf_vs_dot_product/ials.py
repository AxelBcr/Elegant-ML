"""iALS of Rendle, Krichene, Zhang, Koren (2022): squared loss on all pairs (observed target 1, weight 1; every pair
weight alpha0 towards 0) with frequency-scaled L2, solved exactly by alternating least squares, users first."""

import numpy as np


class IALS:
    def __init__(self, n_users, n_items, d, rng, reg=0.007, alpha0=0.3, nu=1.0):
        std = 0.1 / np.sqrt(d)
        self.W = rng.normal(0.0, std, (n_users, d))
        self.H = rng.normal(0.0, std, (n_items, d))
        self.reg, self.alpha0, self.nu = reg, alpha0, nu

    def _reg(self, counts, n_other):
        return self.reg * (counts + self.alpha0 * n_other) ** self.nu

    def solve_side(self, indptr, indices, fixed, out):
        """Exact minimiser of the loss over every row of `out` with `fixed` held."""
        G = self.alpha0 * (fixed.T @ fixed)
        d = fixed.shape[1]
        counts = np.diff(indptr)
        lam = self._reg(counts, fixed.shape[0])
        for r in range(out.shape[0]):
            Hr = fixed[indices[indptr[r]:indptr[r + 1]]]
            A = Hr.T @ Hr + G
            A[np.diag_indices(d)] += lam[r]
            out[r] = np.linalg.solve(A, Hr.sum(0))

    def sweep(self, by_user, by_item):
        self.solve_side(*by_user, self.H, self.W)
        self.solve_side(*by_item, self.W, self.H)

    def loss(self, by_user, by_item):
        indptr, indices = by_user
        users = np.repeat(np.arange(self.W.shape[0]), np.diff(indptr))
        pred = np.einsum("ij,ij->i", self.W[users], self.H[indices])
        total = ((pred - 1.0) ** 2).sum() + self.alpha0 * ((self.W.T @ self.W) * (self.H.T @ self.H)).sum()
        cu, ci = np.diff(by_user[0]), np.diff(by_item[0])
        total += (self._reg(cu, self.H.shape[0]) * (self.W ** 2).sum(1)).sum()
        total += (self._reg(ci, self.W.shape[0]) * (self.H ** 2).sum(1)).sum()
        return float(total)

    def score_rows(self, users):
        return self.W[users] @ self.H.T

    def n_params(self):
        return self.W.size + self.H.size


def csr_pair(train, n_users, n_items):
    """(indptr, indices) of the user-to-items and item-to-users lists."""
    def build(rows, cols, n):
        order = np.argsort(rows, kind="stable")
        return np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))]), cols[order]
    return build(train[:, 0], train[:, 1], n_users), build(train[:, 1], train[:, 0], n_items)


def train_ials(train, n_users, n_items, d, sweeps, rng, **kw):
    model = IALS(n_users, n_items, d, rng, **kw)
    by_user, by_item = csr_pair(train, n_users, n_items)
    for _ in range(sweeps):
        model.sweep(by_user, by_item)
    return model, model.loss(by_user, by_item)
