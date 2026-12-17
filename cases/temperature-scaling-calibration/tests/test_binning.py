import numpy as np
import pytest
from scipy.special import betaln

from temperature_scaling_calibration.calibrators import BBQ, HB, ConfHB, Iso, bbq_models, complete
from temperature_scaling_calibration.metrics import ece


def binary(n, rng):
    """Score s ~ Beta(2, 2) with P(Y = 1 | s) = s^2, as a two-class problem with logits log(1 - s), log(s)."""
    s = rng.beta(2, 2, n)
    y = (rng.random(n) < s ** 2).astype(np.int64)
    return np.log(np.column_stack([1 - s, s])), y


@pytest.mark.parametrize("method", [HB, Iso, BBQ, ConfHB])
def test_binning_calibrates_a_distorted_binary_score(method):
    rng = np.random.default_rng(7)
    z, y = binary(20_000, rng)
    m = method().fit(z, y)
    zf, yf = binary(1_000_000, rng)
    out = m.predict(zf)
    assert ece(out.conf, (out.pred == yf).astype(float)) < 0.01


def test_bbq_marginal_likelihood_and_weights():
    rng = np.random.default_rng(8)
    xs = np.sort(rng.random(301))
    ts = (rng.random(301) < xs).astype(float)
    inner, _, ll = bbq_models(xs, ts, 2)
    half = 301 // 2
    a0, edges = 1.0, np.array([0.0, inner[0], 1.0])
    direct = 0.0
    for b, sl in enumerate([slice(0, half), slice(half, 301)]):
        p = (edges[b] + edges[b + 1]) / 2
        m, n = ts[sl].sum(), (1 - ts[sl]).sum()
        direct += betaln(m + a0 * p, n + a0 * (1 - p)) - betaln(a0 * p, a0 * (1 - p))
    assert abs(ll - direct) < 1e-9
    z, y = binary(5000, rng)
    for models in BBQ().fit(z, y).models:
        assert abs(sum(w for _, _, w in models) - 1.0) < 1e-12


def test_bbq_with_scores_tied_at_zero_and_one_stays_a_probability():
    rng = np.random.default_rng(11)
    s = np.concatenate([np.zeros(300), np.ones(900), rng.random(800)])
    y = (rng.random(2000) < s).astype(np.int64)
    z = np.log(np.column_stack([1 - s, s]) + 1e-300)
    q = BBQ().fit(z, y).predict(z).q
    assert np.all(np.isfinite(q)) and np.allclose(q.sum(axis=1), 1.0) and q[:, 1].max() > 0.9


def test_conf_hb_completion_is_finite_when_top_probability_rounds_to_one():
    z = np.array([[80.0, 0.0, -5.0], [1.0, 2.0, 0.5]])
    q = complete(z, np.array([0, 1]), np.array([0.9, 0.6]))
    assert np.all(np.isfinite(q)) and np.allclose(q.sum(axis=1), 1.0)
    assert q[0, 0] == 0.9 and q[0, 1] > q[0, 2] > 0
