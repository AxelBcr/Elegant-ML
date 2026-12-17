import numpy as np
from scipy.stats import hypergeom

from conftest import needs_data
from ncf_vs_dot_product.data import dedupe_mask
from ncf_vs_dot_product.evaluate import evaluate, sampled_from_pairs, tie_metrics


def test_rank_without_ties():
    for r in range(1, 30):
        s_neg = np.r_[np.full(r - 1, 2.0), np.zeros(99 - (r - 1))][None, :]
        h, n = sampled_from_pairs(np.array([1.0]), s_neg, np.ones_like(s_neg, bool))
        assert h[0] == float(r <= 10)
        assert np.isclose(n[0], (1 / np.log2(r + 1)) if r <= 10 else 0.0)


def test_ties_take_their_expected_value():
    s_neg = np.r_[np.full(8, 2.0), np.full(2, 1.0), np.zeros(89)][None, :]
    h, n = sampled_from_pairs(np.array([1.0]), s_neg, np.ones_like(s_neg, bool))
    assert np.isclose(h[0], 2 / 3)
    assert np.isclose(n[0], (1 / np.log2(10) + 1 / np.log2(11)) / 3)


def test_dedupe_removes_the_held_out_item_from_its_negatives():
    test_item = np.array([7])
    neg = np.r_[np.arange(10, 19), 7, np.arange(20, 109)][None, :]
    mask = dedupe_mask(neg, test_item)
    assert (~mask).sum() == 1 and not mask[0, 9]
    scores = np.zeros(200)
    scores[10:19], scores[7] = 2.0, 1.0  # 9 negatives above the held-out item; the duplicate ties with it
    h, n = sampled_from_pairs(scores[test_item], scores[neg], mask)
    assert h[0] == 1.0 and np.isclose(n[0], 1 / np.log2(11))
    h_dup, _ = sampled_from_pairs(scores[test_item], scores[neg], np.ones_like(mask))
    assert h_dup[0] == 0.5


def test_sampled_metric_law():
    """An item at full rank r among n = 3706 lands in the sampled top 10 with probability hypergeom.cdf(9, n-1, r-1,
    99) (Krichene and Rendle Eq. 18)."""
    rng = np.random.default_rng(0)
    n, draws = 3706, 20_000
    for r in (5, 50, 300):
        others = np.arange(n - 1)  # positions of the other items; the first r - 1 rank above the held-out item
        hits = 0
        for a in range(0, draws, 2000):
            idx = np.array([rng.choice(others, 99, replace=False) for _ in range(2000)])
            s_neg = np.where(idx < r - 1, 2.0, 0.0)
            h, _ = sampled_from_pairs(np.ones(2000), s_neg, np.ones_like(s_neg, bool))
            hits += h.sum()
        p = hypergeom.cdf(9, n - 1, r - 1, 99)
        se = np.sqrt(p * (1 - p) / draws)
        assert abs(hits / draws - p) <= 3 * se + 1e-12, (r, hits / draws, p)


@needs_data
def test_itempop_matches_published_numbers(split):
    pop = np.bincount(split.train[:, 1], minlength=split.n_items).astype(float)
    res = evaluate(lambda us: np.broadcast_to(pop, (len(us), len(pop))), split, full=False)
    assert abs(res["h"].mean() - 0.4535) < 1e-4 and abs(res["n"].mean() - 0.2543) < 1e-4
    s_t = pop[split.test]
    s_neg = pop[split.neg]
    g = ((s_neg >= s_t[:, None]) & split.neg_mask).sum(1)  # ties counted against the held-out item
    h, n = tie_metrics(g, np.zeros_like(g))
    assert abs(h.mean() - 0.4531) < 1e-4 and abs(n.mean() - 0.2541) < 1e-4
