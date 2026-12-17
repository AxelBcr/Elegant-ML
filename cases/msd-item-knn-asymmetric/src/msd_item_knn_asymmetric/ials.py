"""Implicit ALS (Hu, Koren, Volinsky 2008) with `implicit`; evaluation users folded in by the exact user step.

`implicit` weights an observed pair by alpha * value and an unobserved one by 1, so the fold-in solves
x_u = (Y^T Y + Y^T (C_u - I) Y + lambda I)^-1 Y^T C_u p_u with C_u = alpha * value on the user's songs.
"""

from pathlib import Path

import numpy as np
import scipy.sparse as sp
from implicit.cpu.als import AlternatingLeastSquares
from numba import get_num_threads
from threadpoolctl import ThreadpoolController, threadpool_limits

from .ease import rank_rows
from .knn import TAU


def transform(csr: sp.csr_matrix, logcount: bool) -> sp.csr_matrix:
    """Binary input, or log2(1 + play count) (1 for a single play)."""
    X = csr.astype(np.float32)
    X.data = np.log2(1.0 + X.data) if logcount else np.ones_like(X.data)
    return X.tocsr()


def _row_blas_limit():
    """One thread for the BLAS that implicit's per-row kernels call inside their OpenMP loop (scipy's, through
    scipy.linalg.cython_blas), leaving numpy's BLAS threaded for the Gram products Y^T Y that implicit computes with
    numpy.dot before each half-step; with a single shared BLAS, every BLAS is limited."""
    ctl = ThreadpoolController()
    blas = [c.filepath for c in ctl.lib_controllers if c.user_api == "blas"]
    rows = [p for p in blas if Path(p).parent.name == "scipy.libs"]
    if not rows or len(rows) == len(blas):
        return threadpool_limits(1, "blas")
    return ctl.select(filepath=rows).limit(limits=1)


def fit(train: sp.csr_matrix, factors: int, reg: float, alpha: float, logcount: bool = False,
        iterations: int = 15, seed: int = 2012, limit_all_blas: bool = True) -> AlternatingLeastSquares:
    """limit_all_blas=False threads the Gram products (the post hoc runs at 2,048 factors and more)."""
    lim = threadpool_limits(1, "blas") if limit_all_blas else _row_blas_limit()
    with lim:  # implicit parallelises with OpenMP; BLAS threads would oversubscribe
        m = AlternatingLeastSquares(factors=factors, regularization=reg, alpha=alpha, iterations=iterations,
                                    use_cg=True, random_state=seed, num_threads=get_num_threads())
        m.fit(transform(train, logcount), show_progress=False)
    m.user_factors = None  # the training users' factors are never scored
    return m


def fold_in(m: AlternatingLeastSquares, vis: sp.csr_matrix, logcount: bool = False) -> np.ndarray:
    with threadpool_limits(1, "blas"):
        return m.recalculate_user(np.arange(vis.shape[0]), transform(vis, logcount))


def fold_in_exact(m: AlternatingLeastSquares, vis: sp.csr_matrix, logcount: bool = False,
                  chunk: int = 20_000) -> np.ndarray:
    """The same user step in float64 through the Woodbury identity, for factor counts where a Cholesky of order f per
    user dominates. B = Y^T Y + lambda I is shared by every user and a user's songs add Y_u^T D Y_u with
    D = diag(c - 1), so with W_u = Y_u B^-1 and M = Y_u W_u^T: x_u = W_u^T (c - (D^-1 + M)^-1 M c)."""
    Y = m.item_factors
    f = Y.shape[1]
    B = np.zeros((f, f))
    for lo in range(0, Y.shape[0], chunk):
        Yc = Y[lo : lo + chunk].astype(np.float64)
        B += Yc.T @ Yc
    B[np.diag_indices(f)] += m.regularization
    Binv = np.linalg.inv(B)
    V = transform(vis, logcount)
    songs = np.unique(V.indices)
    pos = np.full(Y.shape[0], -1, np.int64)
    pos[songs] = np.arange(songs.size)
    W = np.empty((songs.size, f))
    for lo in range(0, songs.size, chunk):
        W[lo : lo + chunk] = Y[songs[lo : lo + chunk]].astype(np.float64) @ Binv
    U = np.zeros((vis.shape[0], f), np.float32)
    for u in range(vis.shape[0]):
        a, b = V.indptr[u], V.indptr[u + 1]
        if a == b:
            continue
        idx = V.indices[a:b]
        c = m.alpha * V.data[a:b].astype(np.float64)
        assert c.min() > 1.0, "the identity needs confidence above 1"
        Wu = W[pos[idx]]
        M = Y[idx].astype(np.float64) @ Wu.T
        U[u] = Wu.T @ (c - np.linalg.solve(np.diag(1.0 / (c - 1.0)) + M, M @ c))
    return U


def ials_lists(m: AlternatingLeastSquares, U: np.ndarray, vis: sp.csr_matrix, cand_mask, poprank, K=TAU,
               batch=500) -> np.ndarray:
    """Rank all songs with a training listener by x_u . y_i, visible songs removed."""
    Y = np.ascontiguousarray(m.item_factors)
    cols = np.arange(Y.shape[0])
    return rank_rows(lambda lo, hi: U[lo:hi] @ Y.T, cols, vis, cand_mask, poprank, K, batch)
