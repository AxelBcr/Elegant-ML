"""Aggregation of two ranked lists: stochastic (`SReco.GetStochasticRec`, the winning rule) and Borda (Section 4.3.3).

The linear rule (Section 4.3.2) needs full score vectors and lives in `knn.linear_blend`.
"""

import numpy as np
from numba import njit, prange

from .knn import TAU, nchunks, topk


def draws(user_ids: np.ndarray, seed: int, n: int = 1000) -> np.ndarray:
    """Uniform draws of one numpy Generator per user, seeded from (seed, user index).

    Each draw picks a ranker; a list-1 draw is skipped only when its song was already placed from list 2, so at
    most 500 draws come from each list and 1,000 draws always fill 500 positions.
    """
    out = np.empty((user_ids.size, n))
    for k, u in enumerate(user_ids):
        out[k] = np.random.default_rng([seed, int(u)]).random(n)
    return out


@njit(parallel=True, cache=True)
def _stochastic(l1, l2, dr, p1, K, n_songs, out, nch):
    nq = l1.shape[0]
    for t in prange(nch):
        mark = np.zeros(n_songs, np.uint8)
        for u in range(t, nq, nch):
            a = 0
            b = 0
            n = 0
            d = 0
            while n < K:
                if dr[u, d] < p1:
                    s = l1[u, a]
                    a += 1
                else:
                    s = l2[u, b]
                    b += 1
                d += 1
                if mark[s] == 0:
                    mark[s] = 1
                    out[u, n] = s
                    n += 1
            for k in range(K):
                mark[out[u, k]] = 0


def stochastic(l1: np.ndarray, l2: np.ndarray, dr: np.ndarray, p1: float, n_songs: int, K: int = TAU) -> np.ndarray:
    """Fill each of the K positions from list 1 with probability p1, else from list 2, skipping placed songs."""
    out = np.empty((l1.shape[0], K), np.int32)
    _stochastic(np.ascontiguousarray(l1), np.ascontiguousarray(l2), dr, p1, K, n_songs, out, nchunks())
    return out


@njit(parallel=True, cache=True)
def _borda(l1, l2, p1, poprank, K, n_songs, out, nch):
    nq = l1.shape[0]
    L = l1.shape[1]
    for t in prange(nch):
        sc = np.zeros(n_songs)
        mark = np.zeros(n_songs, np.uint8)
        cand = np.empty(2 * L, np.int32)
        val = np.empty(2 * L)
        o = np.empty(K, np.int32)
        for u in range(t, nq, nch):
            m = 0
            for r in range(2 * L):
                s = l1[u, r] if r < L else l2[u, r - L]
                sc[s] += (p1 if r < L else 1.0 - p1) * (L - r % L)
                if mark[s] == 0:
                    mark[s] = 1
                    cand[m] = s
                    m += 1
            for c in range(m):
                val[c] = sc[cand[c]]
            topk(cand, val, m, poprank, K, o)
            for k in range(K):
                out[u, k] = o[k]
            for c in range(m):
                sc[cand[c]] = 0.0
                mark[cand[c]] = 0


def borda(l1: np.ndarray, l2: np.ndarray, p1: float, poprank: np.ndarray, n_songs: int, K: int = TAU) -> np.ndarray:
    """Song score sum_k p_k (L - rank_k + 1) over lists of length L (0 when absent); top K, ties by popularity."""
    out = np.empty((l1.shape[0], K), np.int32)
    _borda(np.ascontiguousarray(l1), np.ascontiguousarray(l2), p1, poprank, K, n_songs, out, nchunks())
    return out
