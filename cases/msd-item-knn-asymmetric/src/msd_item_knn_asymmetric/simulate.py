"""Synthetic listening worlds with known truth for the tests.

Popularity world: every history drawn without replacement from Zipf weights b_i ~ 1/i, so popularity is the Bayes
ranking. Taste clusters: 20 clusters with pi_{k,i} ~ b_i exp(1.5 z_{k,i}); the oracle ranks by the cluster posterior.
History sizes: 10 + negative binomial (mean 17), capped at 100; evaluation users hide ceil(n/2) songs.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class World:
    train: sp.csr_matrix
    vis: sp.csr_matrix
    hid: sp.csr_matrix
    pi: np.ndarray  # (clusters, songs) song probabilities; one row for the popularity world
    clusters: np.ndarray  # cluster of each evaluation user


def _sizes(rng, n):
    return np.minimum(10 + rng.negative_binomial(2, 2 / 19, size=n), 100)


def _histories(rng, n, pi, cl):
    sizes = _sizes(rng, n)
    return [rng.choice(pi.shape[1], size=s, replace=False, p=pi[c]) for s, c in zip(sizes, cl)]


def _csr(rows, n_songs):
    ptr = np.zeros(len(rows) + 1, np.int64)
    ptr[1:] = np.cumsum([r.size for r in rows])
    idx = np.concatenate(rows).astype(np.int32) if rows else np.zeros(0, np.int32)
    return sp.csr_matrix((np.ones(idx.size, np.int32), idx, ptr), shape=(len(rows), n_songs))


def make_world(n_songs=2000, n_train=20_000, n_eval=2_000, clusters=0, seed=0) -> World:
    rng = np.random.default_rng(seed)
    b = 1.0 / np.arange(1, n_songs + 1)
    if clusters:
        pi = b[None, :] * np.exp(1.5 * rng.standard_normal((clusters, n_songs)))
    else:
        pi = b[None, :].copy()
    pi /= pi.sum(1, keepdims=True)
    k = pi.shape[0]
    train = _histories(rng, n_train, pi, rng.integers(0, k, n_train))
    cl = rng.integers(0, k, n_eval)
    ev = _histories(rng, n_eval, pi, cl)
    vis, hid = [], []
    for h in ev:
        m = -(-h.size // 2)
        hid.append(h[:m])
        vis.append(h[m:])
    return World(_csr(train, n_songs), _csr(vis, n_songs), _csr(hid, n_songs), pi, cl)


def oracle_lists(w: World, K=500) -> np.ndarray:
    """Rank by sum_k p(k | V) pi_{k,i}, the posterior from the multinomial likelihood of the visible songs."""
    lp = np.log(w.pi)
    out = np.zeros((w.vis.shape[0], K), np.int32)
    for u in range(w.vis.shape[0]):
        v = w.vis.indices[w.vis.indptr[u] : w.vis.indptr[u + 1]]
        ll = lp[:, v].sum(1)
        post = np.exp(ll - ll.max())
        post /= post.sum()
        s = post @ w.pi
        s[v] = -np.inf
        out[u] = np.argsort(-s, kind="stable")[:K]
    return out
