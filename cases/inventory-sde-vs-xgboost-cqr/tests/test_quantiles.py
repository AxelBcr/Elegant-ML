import numpy as np
from scipy import stats

from inventory_sde_vs_xgboost_cqr.quantiles import LEVELS, conformal_offsets, inverse_sample


def test_cqr_reaches_nominal_coverage_on_iid_data():
    rng = np.random.default_rng(7)
    n_cal, n_test = 3000, 20000
    x_cal, x_test = rng.uniform(1, 3, n_cal), rng.uniform(1, 3, n_test)
    y_cal, y_test = x_cal * rng.standard_normal(n_cal), x_test * rng.standard_normal(n_test)

    def model(x):  # a miscalibrated quantile model: too narrow and shifted
        return 0.3 + 0.6 * x[:, None] * stats.norm.ppf(LEVELS)[None]

    off = conformal_offsets(model(x_cal), y_cal, np.ones(n_cal), LEVELS)
    cov = (y_test[:, None] <= model(x_test) + off).mean(0)
    sd = np.sqrt(LEVELS * (1 - LEVELS) / n_test) + np.sqrt(LEVELS * (1 - LEVELS) / n_cal)
    assert np.all(np.abs(cov - LEVELS) <= 3 * sd + 1 / (n_cal + 1)), cov - LEVELS
    raw = (y_test[:, None] <= model(x_test)).mean(0)
    assert np.max(np.abs(raw - LEVELS)) > 0.05  # the uncalibrated model was off


def test_inverse_sampling_reproduces_its_grid():
    grid = stats.lognorm.ppf(LEVELS, 0.8, scale=20.0)
    u = np.random.default_rng(8).random(400000)
    draws = inverse_sample(grid[None], LEVELS, u[None])[0]
    emp = np.quantile(draws, LEVELS)
    np.testing.assert_allclose(emp, grid, rtol=0.03)
    clamped = inverse_sample(grid[None], LEVELS, u[None], tail="clamp")[0]
    assert clamped.max() == grid[-1] and draws.max() > grid[-1]
