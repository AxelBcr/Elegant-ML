"""HR@10 and NDCG@10 per user with ties resolved by their expected value, on the sampled candidates and on the full
ranking (every item absent from the user's train-file rows)."""

from typing import Callable

import numpy as np

from .data import Split

K = 10
# D[p] = sum_{q < p} 1 / log2(q + 2): the NDCG mass of positions 0 .. p-1
_D = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(K) + 2.0))])


def tie_metrics(g: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expected HR@10 and NDCG@10 when g candidates score above the held-out item and e tie with it, the tie broken
    uniformly at random: h = mean over k = 0..e of 1{g + k < 10}, n likewise with weight 1 / log2(g + k + 2)."""
    lo = np.minimum(g, K)
    hi = np.minimum(g + e + 1, K)
    return (hi - lo) / (e + 1.0), (_D[hi] - _D[lo]) / (e + 1.0)


def sampled_from_pairs(s_test: np.ndarray, s_neg: np.ndarray, neg_mask: np.ndarray):
    g = ((s_neg > s_test[:, None]) & neg_mask).sum(1)
    e = ((s_neg == s_test[:, None]) & neg_mask).sum(1)
    return tie_metrics(g, e)


def evaluate(score_rows: Callable[[np.ndarray], np.ndarray], split: Split, full: bool = True,
             train_mask: np.ndarray | None = None, chunk: int = 512) -> dict:
    """Score every user's row of items with `score_rows(users) -> (len(users), n_items)` float64 and compute the
    per-user sampled metrics (h, n) and, with `full`, the full-ranking ones (hf, nf) and the mean AUC."""
    U = split.n_users
    h, n = np.empty(U), np.empty(U)
    hf, nf, auc = np.empty(U), np.empty(U), np.empty(U)
    if full and train_mask is None:
        train_mask = split.train_mask()
    for a in range(0, U, chunk):
        users = np.arange(a, min(a + chunk, U))
        S = np.asarray(score_rows(users), dtype=np.float64)
        rows = np.arange(len(users))
        s_t = S[rows, split.test[users]]
        h[users], n[users] = sampled_from_pairs(s_t, S[rows[:, None], split.neg[users]], split.neg_mask[users])
        if full:
            cand = ~train_mask[users]
            cand[rows, split.test[users]] = False
            gt = ((S > s_t[:, None]) & cand).sum(1)
            eq = ((S == s_t[:, None]) & cand).sum(1)
            hf[users], nf[users] = tie_metrics(gt, eq)
            auc[users] = (cand.sum(1) - gt - 0.5 * eq) / cand.sum(1)
    out = {"h": h, "n": n}
    if full:
        out.update(hf=hf, nf=nf, auc=float(auc.mean()))
    return out


def evaluate_pairs(score_pairs: Callable[[np.ndarray, np.ndarray], np.ndarray], split: Split) -> tuple[float, float]:
    """Sampled HR@10 and NDCG@10 from pair scores only (cheap per-epoch logs and holdout selection)."""
    U = split.n_users
    users = np.repeat(np.arange(U), 1 + split.neg.shape[1])
    items = np.c_[split.test, split.neg].ravel()
    s = np.asarray(score_pairs(users, items), dtype=np.float64).reshape(U, -1)
    h, n = sampled_from_pairs(s[:, 0], s[:, 1:], split.neg_mask)
    return float(h.mean()), float(n.mean())
