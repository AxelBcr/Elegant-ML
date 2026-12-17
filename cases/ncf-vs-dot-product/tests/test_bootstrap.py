import numpy as np

from ncf_vs_dot_product.bootstrap import TwoWayBootstrap


def test_two_way_interval_covers_a_zero_difference():
    """User effects SD 0.3 on the paired difference, seed effects SD 0.003 per arm, 4 and 8 seeds, 6,040 users."""
    rng = np.random.default_rng(2026)
    U, reps, covered = 6040, 400, 0
    for _ in range(reps):
        user = rng.normal(0, 0.3, U)
        a = user[None, :] + rng.normal(0, 0.003, (4, 1))
        b = np.zeros((8, U)) + rng.normal(0, 0.003, (8, 1))
        boot = TwoWayBootstrap(U, B=1000, rng=np.random.default_rng(rng.integers(1 << 32)))
        r = boot.compare("A", a, "B", b)
        covered += r["lo"] <= 0 <= r["hi"]
    assert 0.93 <= covered / reps <= 0.97, covered / reps
