import numpy as np

from temperature_scaling_calibration import metrics as M


def test_ece_hand_example_right_closed_bins():
    conf = np.array([1 / 15, 0.1, 0.5, 0.5, 1.0, 0.95])
    correct = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    # bins (0, 1/15] = {1/15}, (1/15, 2/15] = {0.1}, (7/15, 8/15] = {0.5, 0.5}, (14/15, 1] = {1.0, 0.95}
    expected = (1 / 6) * abs(0 - 1 / 15) + (1 / 6) * abs(1 - 0.1) + (2 / 6) * 0.0 + (2 / 6) * abs(0.5 - 0.975)
    assert abs(M.ece(conf, correct) - expected) < 1e-12


def test_ece_calibrated_and_overstated():
    rng = np.random.default_rng(0)
    c = rng.beta(5, 2, 1_000_000)
    assert M.ece(c, (rng.random(c.size) < c).astype(float)) < 0.002
    c = rng.uniform(0.1, 1.0, 1_000_000)
    assert abs(M.ece(c, (rng.random(c.size) < c - 0.1).astype(float)) - 0.100) < 0.002


def test_debiased_l2_is_unbiased_where_plugin_is_not():
    # Kumar et al.'s estimator is unbiased for the squared l2 error, so the check reads on that scale.
    rng = np.random.default_rng(1)
    deb, plug = [], []
    for _ in range(200):
        c = rng.beta(5, 2, 2000)
        y = (rng.random(2000) < c).astype(float)
        deb.append(M.debiased_l2_sq(c, y))
        plug.append(M.plugin_l2_sq(c, y))
    assert abs(np.mean(deb)) < 0.003
    assert np.mean(plug) > np.mean(deb)


def test_kull_arithmetic_differs_from_float64_only_through_underflow():
    rng = np.random.default_rng(2)
    z = rng.normal(0, 3, (500, 10)).astype(np.float32)
    y = rng.integers(0, 10, 500)
    k = M.kull_uncal(z, y)
    q = M.softmax(z.astype(np.float64))
    assert abs(k["nll"] - M.nll(q, y)) < 1e-5
    assert abs(k["ece"] - M.ece(q.max(1), (q.argmax(1) == y).astype(float))) < 1e-6
