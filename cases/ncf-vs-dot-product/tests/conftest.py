import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # the machine is shared: multi-threaded torch stalls when other jobs hold the cores

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from ncf_vs_dot_product import data as D  # noqa: E402

torch.set_num_threads(1)

HAS_DATA = all((D.DATA / f).exists() for f in ("ml-1m.train.rating", "ml-1m.test.rating", "ml-1m.test.negative"))
needs_data = pytest.mark.skipif(not HAS_DATA, reason="data/ is absent: run `uv run python -m ncf_vs_dot_product.fetch`")


@pytest.fixture(scope="session")
def split():
    return D.load_split(log=lambda *a: None)


def circle_simulator(seed=0, n_users=800, n_items=500):
    """Recommender data outside the dot-product family: items and users on a circle, weights pi_i e^{2.5 1{close}}
    with a window kernel, which no small rank reproduces. Each user draws 40 + Poisson(20) distinct items in sequence;
    the last is held out with 99 uniform negatives among the items the user never drew. Returns the split and the
    oracle log-weights (n_users x n_items)."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, n_items)
    pop = rng.lognormal(0.0, 1.0, n_items)
    phi = rng.uniform(0, 2 * np.pi, n_users)
    dist = np.abs((phi[:, None] - theta[None, :] + np.pi) % (2 * np.pi) - np.pi)
    logw = np.log(pop)[None, :] + 2.5 * (dist < 0.5)
    rows, test, neg = [], np.empty(n_users, np.int64), np.empty((n_users, 99), np.int64)
    for u in range(n_users):
        k = 40 + rng.poisson(20)
        w = np.exp(logw[u])
        g = rng.gumbel(size=n_items)  # Gumbel top-k: a weighted draw without replacement, in draw order
        seq = np.argsort(-(np.log(w) + g))[:k]
        rows += [(u, i) for i in seq[:-1]]
        test[u] = seq[-1]
        neg[u] = rng.choice(np.setdiff1d(np.arange(n_items), seq), 99, replace=False)
    sp = D.Split(train=np.array(rows, np.int64), test=test, neg=neg, neg_mask=np.ones_like(neg, bool),
                 n_users=n_users, n_items=n_items)
    return sp, logw
