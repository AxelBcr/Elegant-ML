"""mAP@500 and the proxies of McFee et al. (Section 4.3), paired intervals and the bootstrap over users."""

import numpy as np
from numba import njit, prange

from .knn import TAU, nchunks


@njit(parallel=True, cache=True)
def _list_metrics(lists, hptr, hidx, n_songs, tau, out, nch):
    nq = lists.shape[0]
    for t in prange(nch):
        hid = np.zeros(n_songs, np.uint8)
        for u in range(t, nq, nch):
            h0, h1 = hptr[u], hptr[u + 1]
            nh = h1 - h0
            for p in range(h0, h1):
                hid[hidx[p]] = 1
            hits = 0
            ap = 0.0
            dcg = 0.0
            rr = 0.0
            p10 = 0
            for k in range(min(tau, lists.shape[1])):
                if hid[lists[u, k]]:
                    hits += 1
                    ap += hits / (k + 1.0)
                    dcg += 1.0 / np.log2(k + 2.0)
                    if rr == 0.0:
                        rr = 1.0 / (k + 1.0)
                    if k < 10:
                        p10 += 1
            idcg = 0.0
            for k in range(min(nh, tau)):
                idcg += 1.0 / np.log2(k + 2.0)
            if nh > 0:
                out[u, 0] = ap / min(nh, tau)
                out[u, 1] = p10 / 10.0
                out[u, 2] = hits / nh
                out[u, 3] = dcg / idcg
                out[u, 4] = rr
            for p in range(h0, h1):
                hid[hidx[p]] = 0


METRICS = ("map500", "p10", "r500", "ndcg500", "mrr")


def list_metrics(lists: np.ndarray, hid) -> np.ndarray:
    """Per-user AP@500, P@10, R@500, nDCG@500 and reciprocal rank (columns in METRICS order)."""
    out = np.zeros((lists.shape[0], 5))
    _list_metrics(np.ascontiguousarray(lists), hid.indptr.astype(np.int64), hid.indices.astype(np.int32),
                  hid.shape[1], TAU, out, nchunks())
    return out


def ap(ranking, hidden, tau=TAU) -> float:
    """Reference AP for one user, a line-by-line port of Aiolli's `MSD_rec.AP`."""
    n_p = len(hidden)
    nc = 0.0
    s = 0.0
    for j, x in enumerate(ranking):
        if j >= tau:
            break
        if x in hidden:
            nc += 1.0
            s += nc / (j + 1)
    return s / min(n_p, tau)


def paired(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0, seed_var: float = 0.0) -> dict:
    """Paired mean difference over users with a normal 95 % interval and a percentile bootstrap.

    seed_var: variance of the mean difference due to the random draws of a stochastic blend; added to the
    user-sampling variance when its standard deviation exceeds 10 % of the user-sampling standard error.
    """
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    m = d.size
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se_user = sd / np.sqrt(m)
    se = se_user
    seed_sd = float(np.sqrt(seed_var))
    if seed_sd > 0.1 * se_user:
        se = float(np.sqrt(se_user**2 + seed_var))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    step = max(1, int(2e7 // m))
    for s in range(0, n_boot, step):
        e = min(n_boot, s + step)
        boots[s:e] = d[rng.integers(0, m, size=(e - s, m))].mean(axis=1)
    return {
        "delta": mean,
        "sd_user": sd,
        "se": se,
        "lo": mean - 1.96 * se,
        "hi": mean + 1.96 * se,
        "boot_lo": float(np.percentile(boots, 2.5)),
        "boot_hi": float(np.percentile(boots, 97.5)),
        "seed_sd": seed_sd,
        "n_users": m,
    }


def c4_reading(p: dict, delta_margin: float = 0.002) -> str:
    """Non-inferiority reading of C4 with margin delta."""
    if p["lo"] > 0:
        return "superior"
    if p["lo"] > -delta_margin:
        return "non-inferior"
    if p["hi"] < -delta_margin:
        return "contradicted"
    return "inconclusive"


def base_score(p: dict) -> int:
    """Verified BASE on the rubric's noise anchors: interval above 0 gives 2, containing 0 gives 1, below gives 0."""
    if p["lo"] > 0:
        return 2
    if p["hi"] < 0:
        return 0
    return 1
