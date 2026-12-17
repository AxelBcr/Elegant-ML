import os
import pickle

import numpy as np
import pytest

from temperature_scaling_calibration import fetch
from temperature_scaling_calibration.bootstrap import METHODS, draw_indices, fit_all, interval, score_all
from temperature_scaling_calibration.calibrators import TS, ConfHB
from temperature_scaling_calibration.data import restricted_loads


def test_ts_and_conf_hb_keep_argmax_on_random_logits():
    rng = np.random.default_rng(9)
    zc = rng.normal(0, 4, (2000, 10))
    yc = rng.integers(0, 10, 2000)
    ts, hb = TS().fit(zc, yc), ConfHB().fit(zc, yc)
    for _ in range(1000):
        z = rng.normal(0, rng.uniform(0.1, 20), (50, 10))
        top = z.argmax(axis=1)
        assert np.array_equal(ts.predict(z).pred, top)
        assert np.array_equal(hb.predict(z).pred, top)


def _replicate(zc, yc, zt, yt, b):
    ic, it = draw_indices(b, 0, len(yc), len(yt))
    models, _ = fit_all(zc[ic], yc[ic], 1.0, 1.0)
    return score_all(models, zt[it], yt[it])[0]


def test_bootstrap_self_comparison_and_seed_reproducibility():
    rng = np.random.default_rng(10)
    zc, zt = rng.normal(0, 3, (400, 5)), rng.normal(0, 3, (600, 5))
    yc, yt = zc.argmax(1), zt.argmax(1)
    flip = rng.random(400) < 0.3
    yc[flip] = rng.integers(0, 5, flip.sum())
    reps = np.array([_replicate(zc, yc, zt, yt, b) for b in range(5)])
    ts = METHODS.index("TS")
    lo, hi = interval(reps[:, ts, 0] - reps[:, ts, 0])
    assert lo == 0.0 and hi == 0.0
    assert np.array_equal(reps[3], _replicate(zc, yc, zt, yt, 3))


def test_restricted_unpickler_accepts_arrays_and_refuses_code():
    raw = pickle.dumps(((np.arange(3.0), np.arange(3)), (np.ones((2, 2), np.float32), np.zeros(2))), protocol=3)
    (a, b), (c, d) = restricted_loads(raw)
    assert np.array_equal(a, np.arange(3.0)) and c.dtype == np.float32

    class Evil:
        def __reduce__(self):
            return os.system, ("echo unsafe",)

    with pytest.raises(pickle.UnpicklingError):
        restricted_loads(pickle.dumps(Evil(), protocol=3))


def test_ablation1_allocation_and_draw():
    from temperature_scaling_calibration.ablations import abl1_draw, allocate

    counts = np.array([34, 63, 50, 41] + [50] * 96)
    a = allocate(counts, 250)
    assert a.sum() == 250 and a.min() >= 1 and np.all(a <= counts)
    assert np.all(np.abs(a - 250 * counts / counts.sum()) < 1.0)
    assert allocate(np.array([1000, 10, 10]), 3).tolist() == [1, 1, 1]
    a = allocate(np.array([5000, 3000, 2000]), 7)
    assert a.tolist() == [4, 2, 1]
    y = np.repeat(np.arange(10), [600, 400] * 5)
    i = abl1_draw(y, 1000, 0, 3)
    assert len(np.unique(i)) == 1000 and np.array_equal(np.bincount(y[i]), [120, 80] * 5)
    assert np.array_equal(i, abl1_draw(y, 1000, 0, 3)) and not np.array_equal(i, abl1_draw(y, 1000, 0, 4))
    assert len(abl1_draw(y, 5000, 0, 0)) == 5000


def test_fetch_refuses_wrong_hash_and_manifest_matches_front_matter(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"not the file")
    with pytest.raises(ValueError):
        fetch.verify(f, "0" * 64)
    assert fetch.manifest_sha256() == fetch.MANIFEST_SHA256
