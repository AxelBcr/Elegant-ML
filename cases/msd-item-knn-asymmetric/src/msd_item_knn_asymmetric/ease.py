"""EASE (Steck 2019, Eq. 4, 7, 8) on the most popular songs, and dense-score ranking shared with iALS.

P = (X^T X + lambda I)^-1, B_ij = -P_ij / P_jj off the diagonal, scores x_u B. Only the visible songs inside the item
set enter x_u; for a song j outside V_u the score is -sum_{k in V_u} P_kj / P_jj.
"""

import numpy as np
import scipy.sparse as sp
from numba import get_num_threads, njit, prange
from scipy.linalg import lapack

from .knn import TAU, nchunks, topk


@njit(parallel=True, cache=True)
def _gram(uptr, uidx, col, G, nblk, maxlen):
    n_users = uptr.size - 1
    for b in prange(nblk):
        buf = np.empty(maxlen, np.int64)
        for v in range(n_users):
            m = 0
            for r in range(uptr[v], uptr[v + 1]):
                c = col[uidx[r]]
                if c >= 0:
                    buf[m] = c
                    m += 1
            for x in range(m):
                a = buf[x]
                if a % nblk != b:
                    continue
                for y in range(m):
                    G[a, buf[y]] += 1.0


def gram(train: sp.csr_matrix, songs: np.ndarray, dtype=np.float32) -> np.ndarray:
    """X_N^T X_N accumulated straight into one dense array by a pair loop over users (counts are exact in
    float32 up to 2^24; the largest co-listening count here is 110,479)."""
    col = np.full(train.shape[1], -1, np.int64)
    col[songs] = np.arange(songs.size)
    G = np.zeros((songs.size, songs.size), dtype)
    maxlen = int(np.diff(train.indptr).max())
    _gram(train.indptr.astype(np.int64), train.indices.astype(np.int32), col, G, 4 * get_num_threads(), maxlen)
    return G


@njit(parallel=True, cache=True)
def _lower_to_upper(P):
    n = P.shape[0]
    for i in prange(n):
        for j in range(i + 1, n):
            P[i, j] = P[j, i]


def inverse(G: np.ndarray, lam: float, dtype=np.float64) -> np.ndarray:
    """(G + lambda I)^-1 by an in-place Cholesky factorisation and inversion (LAPACK potrf, potri)."""
    P = G.astype(dtype)
    P[np.diag_indices_from(P)] += lam
    if dtype == np.float64:
        potrf, potri = lapack.dpotrf, lapack.dpotri
    else:
        potrf, potri = lapack.spotrf, lapack.spotri
    c, info = potrf(P.T, lower=0, overwrite_a=1, clean=0)  # P.T is the F-ordered view of the symmetric matrix
    assert info == 0, f"potrf failed ({info})"
    inv, info = potri(c, lower=0, overwrite_c=1)
    assert info == 0, f"potri failed ({info})"
    P = inv.T
    _lower_to_upper(P)
    return P


def weights(P: np.ndarray) -> np.ndarray:
    """B = I - P diagMat(1 / diag(P)) with a zero diagonal (for the tests; scoring uses P directly)."""
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return B


@njit(parallel=True, cache=True)
def rank_dense(S, cols, vptr, vidx, cand_mask, poprank, n_songs, K, out, row0, nch):
    """Top K of each score row over songs cols (visible songs and masked songs removed)."""
    nb = S.shape[0]
    n = cols.size
    for t in prange(nch):
        vis = np.zeros(n_songs, np.uint8)
        cand = np.empty(n, np.int32)
        val = np.empty(n)
        o = np.empty(K, np.int32)
        for r in range(t, nb, nch):
            u = row0 + r
            for p in range(vptr[u], vptr[u + 1]):
                vis[vidx[p]] = 1
            m = 0
            for c in range(n):
                s = cols[c]
                if vis[s] or not cand_mask[s]:
                    continue
                cand[m] = s
                val[m] = S[r, c]
                m += 1
            k = topk(cand, val, m, poprank, K, o)
            for x in range(k):
                out[u, x] = o[x]
            for p in range(vptr[u], vptr[u + 1]):
                vis[vidx[p]] = 0


def rank_rows(score_rows, cols, vis: sp.csr_matrix, cand_mask, poprank, K=TAU, batch=1000) -> np.ndarray:
    """score_rows(lo, hi) -> dense (hi - lo, len(cols)) scores; returns (n_users, K) lists."""
    nq = vis.shape[0]
    out = np.zeros((nq, K), np.int32)
    vptr, vidx = vis.indptr.astype(np.int64), vis.indices.astype(np.int32)
    for lo in range(0, nq, batch):
        hi = min(nq, lo + batch)
        S = np.ascontiguousarray(score_rows(lo, hi), dtype=np.float64)
        rank_dense(S, cols.astype(np.int32), vptr, vidx, cand_mask, poprank, vis.shape[1], K, out, lo, nchunks())
    return out


def ease_lists(P: np.ndarray, songs: np.ndarray, vis: sp.csr_matrix, poprank, K=TAU, batch=1000) -> np.ndarray:
    """EASE lists over the item set `songs`; a user with no visible song inside it gets popularity order."""
    Xv = vis[:, songs].astype(P.dtype)
    Xv.data[:] = 1
    Xv = Xv.tocsr()
    dinv = 1.0 / np.diag(P)
    cand = np.ones(vis.shape[1], np.bool_)
    return rank_rows(lambda lo, hi: -(Xv[lo:hi] @ P) * dinv, songs, vis, cand, poprank, K, batch)
