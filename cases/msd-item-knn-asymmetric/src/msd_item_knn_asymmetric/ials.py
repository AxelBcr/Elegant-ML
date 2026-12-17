"""Implicit ALS (Hu, Koren, Volinsky 2008) with `implicit`; evaluation users folded in by the exact user step.

`implicit` weights an observed pair by alpha * value and an unobserved one by 1, so the fold-in solves
x_u = (Y^T Y + Y^T (C_u - I) Y + lambda I)^-1 Y^T C_u p_u with C_u = alpha * value on the user's songs.
"""

import numpy as np
import scipy.sparse as sp
from implicit.cpu.als import AlternatingLeastSquares
from numba import get_num_threads
from threadpoolctl import threadpool_limits

from .ease import rank_rows
from .knn import TAU


def transform(csr: sp.csr_matrix, logcount: bool) -> sp.csr_matrix:
    """Binary input, or log2(1 + play count) (1 for a single play)."""
    X = csr.astype(np.float32)
    X.data = np.log2(1.0 + X.data) if logcount else np.ones_like(X.data)
    return X.tocsr()


def fit(train: sp.csr_matrix, factors: int, reg: float, alpha: float, logcount: bool = False,
        iterations: int = 15, seed: int = 2012) -> AlternatingLeastSquares:
    with threadpool_limits(1, "blas"):  # implicit parallelises with OpenMP; BLAS threads would oversubscribe
        m = AlternatingLeastSquares(factors=factors, regularization=reg, alpha=alpha, iterations=iterations,
                                    use_cg=True, random_state=seed, num_threads=get_num_threads())
        m.fit(transform(train, logcount), show_progress=False)
    m.user_factors = None  # the training users' factors are never scored
    return m


def fold_in(m: AlternatingLeastSquares, vis: sp.csr_matrix, logcount: bool = False) -> np.ndarray:
    with threadpool_limits(1, "blas"):
        return m.recalculate_user(np.arange(vis.shape[0]), transform(vis, logcount))


def ials_lists(m: AlternatingLeastSquares, U: np.ndarray, vis: sp.csr_matrix, cand_mask, poprank, K=TAU,
               batch=500) -> np.ndarray:
    """Rank all songs with a training listener by x_u . y_i, visible songs removed."""
    Y = np.ascontiguousarray(m.item_factors)
    cols = np.arange(Y.shape[0])
    return rank_rows(lambda lo, hi: U[lo:hi] @ Y.T, cols, vis, cand_mask, poprank, K, batch)
