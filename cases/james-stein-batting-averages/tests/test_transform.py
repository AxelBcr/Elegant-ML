import numpy as np

from james_stein_batting_averages.transform import moments


def test_quarter_constant_removes_bias_and_stabilises_variance():
    bias = [abs(moments(n, p)[0]) for n in range(11, 601) for p in np.arange(0.10, 0.351, 0.01)]
    ratio = [moments(n, p)[1] for n in range(12, 601) for p in np.arange(0.15, 0.351, 0.01)]
    assert max(bias) <= 0.0025
    assert 0.95 <= min(ratio) and max(ratio) <= 1.05


def test_zero_constant_is_biased_at_11_at_bats():
    assert abs(moments(11, 0.25, c=0.0)[0]) > 0.015
