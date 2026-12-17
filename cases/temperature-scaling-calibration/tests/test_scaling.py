import numpy as np
import pytest
from scipy.optimize import minimize

from temperature_scaling_calibration.calibrators import MS, TS, VS, ts_derivatives, ts_objective
from temperature_scaling_calibration.metrics import ece, nll, softmax


def simulate(n, K, scale, rng):
    """Latent class uniform on K, true logits u = 3 e_c + N(0, I), y ~ Categorical(softmax(u)), z = scale * u."""
    c = rng.integers(0, K, n)
    u = rng.normal(size=(n, K))
    u[np.arange(n), c] += 3.0
    p = softmax(u)
    y = (p.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)
    return np.asarray(scale) * u, y


@pytest.mark.parametrize("K", [10, 100])
def test_ts_recovers_temperature(K):
    z, y = simulate(5000, K, 2.5, np.random.default_rng(0))
    ts = TS().fit(z, y)
    assert ts.grad_ok
    assert abs(ts.T - 2.5) < 3 * ts.se_T


FRAGILE = "statistical check: over seeds 0-19 the ECE bound holds in 13/20 (K=10) and 16/20 (K=100); README Limits"


@pytest.mark.parametrize("K", [pytest.param(10, marks=pytest.mark.xfail(reason=FRAGILE, strict=False)), 100])
def test_ts_calibrates_a_fresh_sample(K):
    rng = np.random.default_rng(0)
    z, y = simulate(5000, K, 2.5, rng)
    ts = TS().fit(z, y)
    zf, yf = simulate(200_000, K, 2.5, rng)
    out = ts.predict(zf)
    assert ece(out.conf, (out.pred == yf).astype(float)) < 0.005


def test_ts_at_unit_temperature_and_against_lbfgs():
    rng = np.random.default_rng(3)
    z, y = simulate(5000, 10, 1.0, rng)
    ts = TS().fit(z, y)
    assert 0.95 <= ts.T <= 1.05
    r = minimize(lambda b: (ts_objective(b[0], z, y), np.array([ts_derivatives(b[0], z, y)[0]])),
                 x0=[1.0], jac=True, method="L-BFGS-B", bounds=[(0.01, 10)], options={"gtol": 1e-10, "ftol": 0})
    assert abs(r.x[0] - ts.beta) < 1e-6


def paired_interval(a, b, rng, B=200):
    d = a - b
    reps = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(B)]
    return np.percentile(reps, [5, 95])


def pointwise_nll(q, y):
    return -np.log(np.maximum(q[np.arange(len(y)), y], 1e-15))


def test_power_vs_beats_ts_on_class_dependent_scale():
    rng = np.random.default_rng(4)
    d = np.tile([1.5, 3.0], 5)
    z, y = simulate(20_000, 10, d, rng)
    zh, yh = simulate(20_000, 10, d, rng)
    ts, vs = TS().fit(z, y), VS().fit(z, y)
    assert np.all(np.abs(vs.w * d - 1.0) < 0.10)
    lo, _ = paired_interval(pointwise_nll(ts.predict(zh).q, yh), pointwise_nll(vs.predict(zh).q, yh), rng)
    assert lo > 0
    odir_big = MS(1e6, 1e6, odir=True).fit(z, y)
    assert abs(nll(odir_big.predict(zh).q, yh) - nll(vs.predict(zh).q, yh)) < 0.001
    odir_zero, ms = MS(0.0, 0.0, odir=True).fit(z, y), MS().fit(z, y)
    assert abs(nll(odir_zero.predict(zh).q, yh) - nll(ms.predict(zh).q, yh)) < 0.001


def test_power_vs_matches_ts_on_scalar_scale():
    rng = np.random.default_rng(5)
    z, y = simulate(20_000, 10, 2.5, rng)
    zh, yh = simulate(20_000, 10, 2.5, rng)
    ts, vs = TS().fit(z, y), VS().fit(z, y)
    assert abs(nll(ts.predict(zh).q, yh) - nll(vs.predict(zh).q, yh)) < 0.005
