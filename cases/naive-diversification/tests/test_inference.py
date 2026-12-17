import numpy as np
from scipy.stats import binom

from naive_diversification.inference import (block_indices, ceq_delta, hac_qs_prewhitened, hac_tests, jk_memmel,
                                             studentised_bootstrap_sharpe)

T, REPS = 377, 4000


def null_pairs(seed):
    """Two i.i.d. normal series with equal mean and volatility (equal Sharpe ratio and CEQ), correlation 0.8."""
    rng = np.random.default_rng(seed)
    C = 0.045**2 * np.array([[1, 0.8], [0.8, 1]])
    L = np.linalg.cholesky(C)
    for _ in range(REPS):
        X = rng.standard_normal((T, 2)) @ L.T + 0.005
        yield X[:, 0], X[:, 1]


def inside_99(rejections: int) -> bool:
    lo, hi = binom.ppf([0.005, 0.995], REPS, 0.05)
    return lo <= rejections <= hi


def test_jk_memmel_variance_and_size():
    stats, theta, up, down = [], [], 0, 0
    for ri, rn in null_pairs(9):
        C = np.cov(ri, rn)
        si, sn = np.sqrt(C[0, 0]), np.sqrt(C[1, 1])
        stat = sn * ri.mean() - si * rn.mean()
        z, p = jk_memmel(ri, rn)
        stats.append(stat)
        theta.append((stat / z) ** 2)
        up += p < 0.05 and z > 0
        down += p < 0.05 and z < 0
    assert abs(np.mean(theta) / np.var(stats) - 1) < 0.10
    assert inside_99(up) and inside_99(down)


def test_ceq_delta_variance_and_size():
    stats, var, up, down = [], [], 0, 0
    for ri, rn in null_pairs(10):
        f = (ri.mean() - ri.var(ddof=1) / 2) - (rn.mean() - rn.var(ddof=1) / 2)
        z, p = ceq_delta(ri, rn)
        stats.append(f)
        var.append((f / z) ** 2)
        up += p < 0.05 and z > 0
        down += p < 0.05 and z < 0
    assert abs(np.mean(var) / np.var(stats) - 1) < 0.10
    assert inside_99(up) and inside_99(down)


def test_hac_size():
    counts = {f"{k}_{lr}": [0, 0] for k in ("sharpe", "ceq") for lr in ("bartlett", "qs")}
    for ri, rn in null_pairs(11):
        for lr, f in (("bartlett", None), ("qs", hac_qs_prewhitened)):
            h = hac_tests(ri, rn, lrcov=f)
            for k in ("sharpe", "ceq"):
                if h[f"p_{k}"] < 0.05:
                    counts[f"{k}_{lr}"][h[f"z_{k}"] < 0] += 1
    assert all(inside_99(c) for v in counts.values() for c in v)


def test_studentised_bootstrap_size():
    reps, pairs = 200, null_pairs(12)
    rejections = sum(studentised_bootstrap_sharpe(*next(pairs), block=6, n_boot=499)["p_two"] < 0.05
                     for _ in range(reps))
    lo, hi = binom.ppf([0.005, 0.995], reps, 0.05)
    assert lo <= rejections <= hi


def test_block_indices_circular_blocks():
    idx = block_indices(30, n_boot=50, block=12, seed=1)
    assert idx.shape == (50, 30)
    steps = np.diff(idx[:, :12], axis=1) % 30
    assert (steps == 1).all()
