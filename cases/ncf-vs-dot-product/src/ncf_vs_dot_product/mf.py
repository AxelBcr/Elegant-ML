"""Matrix factorisation trained as in Rendle et al.'s `mf_simple.py`: per-example SGD on the logistic loss with m
uniform negatives per positive (positives can be drawn), L2 on every parameter, updates in the script's order.
Also the GMF variant of ablation A9 (a free or penalised weight vector between the two embeddings)."""

import math

import numpy as np
from numba import njit


@njit(cache=True)
def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


@njit(cache=True)
def _log1pexp(z):
    return z + math.log1p(math.exp(-z)) if z > 0 else math.log1p(math.exp(z))


@njit(cache=True, fastmath={"reassoc", "contract"})
def sgd_epoch(order, pos_u, pos_i, neg_i, m, P, Q, bu, bi, b, lr, reg, use_bias):
    """One pass over the shuffled examples. Example k < n_pos is positive pair k; example n_pos + j is the j-th
    negative, whose user is that of positive pair j // m. Returns the mean log loss before each update."""
    n_pos = pos_u.shape[0]
    f = P.shape[1]
    loss = 0.0
    for t in range(order.shape[0]):
        k = order[t]
        if k < n_pos:
            u = pos_u[k]
            i = pos_i[k]
            y = 1.0
        else:
            j = k - n_pos
            u = pos_u[j // m]
            i = neg_i[j]
            y = 0.0
        p = P[u]
        q = Q[i]
        z = 0.0
        for c in range(f):
            z += p[c] * q[c]
        if use_bias:
            z += b[0] + bu[u] + bi[i]
        loss += _log1pexp(-z) if y > 0 else _log1pexp(z)
        e = y - _sigmoid(z)
        for c in range(f):
            p[c] += lr * (e * q[c] - reg * p[c])
        for c in range(f):  # reads the updated user row, as the script's NumPy row views do
            q[c] += lr * (e * p[c] - reg * q[c])
        if use_bias:
            bu[u] += lr * (e - reg * bu[u])
            bi[i] += lr * (e - reg * bi[i])
            b[0] += lr * (e - reg * b[0])
    return loss / order.shape[0]


@njit(cache=True)
def gmf_sgd_epoch(order, pos_u, pos_i, neg_i, m, P, Q, w, b, lr, reg, reg_w):
    """GMF score w.(p * q) + b trained like MF: L2 `reg` on P and Q, `reg_w` on w (0 leaves w free)."""
    n_pos = pos_u.shape[0]
    f = P.shape[1]
    loss = 0.0
    for t in range(order.shape[0]):
        k = order[t]
        if k < n_pos:
            u = pos_u[k]
            i = pos_i[k]
            y = 1.0
        else:
            j = k - n_pos
            u = pos_u[j // m]
            i = neg_i[j]
            y = 0.0
        z = b[0]
        for c in range(f):
            z += w[c] * P[u, c] * Q[i, c]
        loss += _log1pexp(-z) if y > 0 else _log1pexp(z)
        e = y - _sigmoid(z)
        for c in range(f):
            pu = P[u, c]
            qi = Q[i, c]
            P[u, c] += lr * (e * w[c] * qi - reg * pu)
            Q[i, c] += lr * (e * w[c] * P[u, c] - reg * qi)
            w[c] += lr * (e * pu * qi - reg_w * w[c])
        b[0] += lr * e
    return loss / order.shape[0]


class MF:
    """Score b + b_u + b_i + <p_u, q_i> with d - 1 factors (d counts the bias coordinate), or <p_u, q_i> with d
    factors when `use_bias` is False (ablation A3)."""

    def __init__(self, n_users, n_items, d, rng, std=0.1, use_bias=True):
        f = d - 1 if use_bias else d
        self.P = rng.normal(0.0, std, (n_users, f))
        self.Q = rng.normal(0.0, std, (n_items, f))
        self.bu, self.bi, self.b = np.zeros(n_users), np.zeros(n_items), np.zeros(1)
        self.use_bias = use_bias

    def epoch(self, pos_u, pos_i, n_items, m, lr, reg, rng, order=None):
        """`order` (int32, length n_pos (1 + m)) is shuffled in place; passing the previous epoch's array saves an
        allocation, and a shuffled permutation stays uniform."""
        neg_i = rng.integers(0, n_items, size=len(pos_u) * m, dtype=np.int32)
        if order is None:
            order = np.arange(len(pos_u) * (1 + m), dtype=np.int32)
        rng.shuffle(order)
        return sgd_epoch(order, pos_u, pos_i, neg_i, m, self.P, self.Q, self.bu, self.bi, self.b, lr, reg,
                         self.use_bias)

    def score_rows(self, users):
        s = self.P[users] @ self.Q.T
        return s + self.bi[None, :] + self.bu[users, None] + self.b[0] if self.use_bias else s

    def n_params(self):
        return self.P.size + self.Q.size + (self.bu.size + self.bi.size + 1 if self.use_bias else 0)


def train_mf(train, n_users, n_items, d, epochs, rng, lr=0.002, m=8, reg=0.005, use_bias=True, log_every=0,
             on_log=None):
    """Rendle's settings by default. `on_log(epoch, model)` is called every `log_every` epochs."""
    model = MF(n_users, n_items, d, rng, use_bias=use_bias)
    pos_u, pos_i = train[:, 0].astype(np.int32), train[:, 1].astype(np.int32)
    loss = float("nan")
    order = np.arange(len(pos_u) * (1 + m), dtype=np.int32)
    for ep in range(1, epochs + 1):
        loss = model.epoch(pos_u, pos_i, n_items, m, lr, reg, rng, order)
        if log_every and on_log is not None and ep % log_every == 0:
            on_log(ep, model)
    return model, loss


def train_gmf_sgd(train, n_users, n_items, k, epochs, rng, lr=0.002, m=8, reg=0.005, penalise_w=False):
    """Ablation A9: GMF with MF's SGD settings; returns the model arrays and per-epoch ||w|| and mean squared
    embedding norm."""
    P = rng.normal(0.0, 0.1, (n_users, k))
    Q = rng.normal(0.0, 0.1, (n_items, k))
    w, b = np.ones(k), np.zeros(1)
    pos_u, pos_i = train[:, 0].astype(np.int32), train[:, 1].astype(np.int32)
    w_norm, emb_sq, losses = [], [], []
    order = np.arange(len(pos_u) * (1 + m), dtype=np.int32)
    for _ in range(epochs):
        neg_i = rng.integers(0, n_items, size=len(pos_u) * m, dtype=np.int32)
        rng.shuffle(order)
        losses.append(gmf_sgd_epoch(order, pos_u, pos_i, neg_i, m, P, Q, w, b, lr, reg, reg if penalise_w else 0.0))
        w_norm.append(float(np.linalg.norm(w)))
        emb_sq.append(float(((P ** 2).sum() + (Q ** 2).sum()) / (n_users + n_items)))
    return {"P": P, "Q": Q, "w": w, "b": b, "w_norm": w_norm, "emb_sq": emb_sq, "loss": losses}
