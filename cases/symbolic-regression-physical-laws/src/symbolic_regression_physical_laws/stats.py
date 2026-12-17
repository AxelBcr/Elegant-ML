"""Bootstrap over laws and the paired tests of the README's Statistics."""

import numpy as np
from scipy import stats as st

from .laws import SEED

B = 10_000


def boot_mean(v, b=B, seed=SEED):
    """Mean of per-law values and its 95 % percentile interval from b resamples of the laws."""
    v = np.asarray(v, float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(b, len(v)))
    m = v[idx].mean(axis=1)
    return {"est": float(v.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))}


def paired_tests(diff):
    """Exact sign test and Wilcoxon signed-rank test on per-law differences (zeros dropped)."""
    d = np.asarray(diff, float)
    nz = d[d != 0]
    pos = int((nz > 0).sum())
    sign_p = float(st.binomtest(pos, len(nz), 0.5).pvalue) if len(nz) else 1.0
    wil_p = float(st.wilcoxon(nz).pvalue) if len(nz) else 1.0
    return {"n_nonzero": int(len(nz)), "n_positive": pos, "sign_test_p": sign_p, "wilcoxon_p": wil_p}
