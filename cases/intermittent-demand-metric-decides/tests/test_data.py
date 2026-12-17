import numpy as np
import pytest

from intermittent_demand_metric_decides.data import MISSING, ZEROS, load, snyder_subset
from intermittent_demand_metric_decides.fetch import DATA

pytestmark = pytest.mark.skipif(not ((DATA / ZEROS).exists() and (DATA / MISSING).exists()),
                                reason="data/ absent: run the fetch script")


def test_car_parts_data():
    d = load(lambda *a: None)
    assert d.y.shape == (2674, 51)
    incomplete = ~d.complete
    assert incomplete.sum() == 165
    for row in d.observed[incomplete]:
        first_missing = np.argmin(row)
        assert not row[first_missing:].any()  # missing months are trailing
    seasonal = np.abs(d.y[:, 12:39] - d.y[:, :27]).mean(1)
    assert seasonal.mean() == pytest.approx(0.7395496, abs=5e-8)
    assert snyder_subset(d.y, d.complete).sum() == 1046
