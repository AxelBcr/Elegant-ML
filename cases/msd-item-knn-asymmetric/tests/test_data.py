"""The real files: the screen's counts and both hashes (skipped when data/ is absent)."""

import numpy as np
import pytest

from msd_item_knn_asymmetric import data, fetch

pytestmark = pytest.mark.skipif(not data.TRAIN_ZIP.exists() or not data.EVAL_ZIP.exists(), reason="data/ absent")


def test_hashes():
    for name, (_, size, digest) in fetch.FILES.items():
        path = fetch.DATA / name
        assert path.stat().st_size == size
        assert fetch.sha256(path) == digest


def test_screen_counts():
    d = data.load()  # asserts every count of data.SCREEN
    assert abs(d.train.nnz / d.train.shape[0] - 47.456815) < 1e-6
    assert d.train.nnz / d.train.shape[0] == pytest.approx(48_373_586 / 1_019_318, abs=1e-12)
    n_listeners = np.bincount(d.train.indices, minlength=d.n_songs)
    assert n_listeners.max() == 110_479
    assert (n_listeners == 0).sum() == 1_667
