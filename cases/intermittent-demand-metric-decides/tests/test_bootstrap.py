import numpy as np

from intermittent_demand_metric_decides import bootstrap as bs


def test_pigeonhole_interval_covers_the_true_mean():
    """300 two-way data sets (2,000 parts x 24 months; part SD 1, month SD 0.3, noise SD 1, mean 0); 1,000 resamples
    each to keep the test short (the run uses 2,000)."""
    rng = np.random.default_rng(7)
    n, m, hits = 2000, 24, 0
    for k in range(300):
        C = rng.normal(0, 1, (n, 1)) + rng.normal(0, 0.3, (1, m)) + rng.normal(0, 1, (n, m))
        W, V = bs.weights(n, m, B=1000, seed=k)
        lo, hi = bs.interval(bs.total(C, W, V) / (n * m))
        hits += lo <= 0 <= hi
    assert 0.93 <= hits / 300 <= 0.995


def test_weights_keep_totals_and_modes():
    W, V = bs.weights(10, 24, B=5, mode="quarters")
    assert np.all(W.sum(1) == 10) and np.all(V.sum(1) == 24)
    assert np.all(V[:, ::3] == V[:, 1::3])
    W, V = bs.weights(10, 6, B=5, mode="parts")
    assert np.all(V == 1)


def test_readings():
    assert bs.reading(-0.04, -0.01, 0.05) == "superior"
    assert bs.reading(-0.02, 0.03, 0.05) == "non-inferior"
    assert bs.reading(0.01, 0.07, 0.05) == "inconclusive"
    assert bs.reading(0.06, 0.08, 0.05) == "contradicted"
