import numpy as np
import pytest
from scipy.stats import chi2, norm

from naive_diversification.data import DATA, FILES, load, read_block
from naive_diversification.simulate import factor_path, market_model


def test_market_model_recovers_its_parameters():
    n, seed = 50, 20261216
    f = factor_path(seed)
    R, mu, Sigma, beta, sd = market_model(f, n, seed)
    T = len(f)
    K = 1 + 2 * (n - 1)
    z = norm.ppf(1 - 0.01 / K / 2)  # Bonferroni-adjusted 99 % intervals, two-sided
    assert abs(f.mean() - 0.08 / 12) < z * 0.16 / np.sqrt(12) / np.sqrt(T)
    fc = f - f.mean()
    for i in range(n - 1):
        y = R[:, i + 1]
        b = fc @ (y - y.mean()) / (fc @ fc)
        assert abs(b - beta[i]) < z * sd[i] / np.sqrt(fc @ fc)
        resid = y - y.mean() - b * fc
        lo, hi = chi2.ppf([0.01 / K / 2, 1 - 0.01 / K / 2], T - 2)
        s2 = resid @ resid
        assert s2 / hi <= sd[i] ** 2 <= s2 / lo
    assert np.allclose(np.diag(Sigma)[1:], (beta * 0.16) ** 2 / 12 + sd**2)
    assert np.allclose(mu[0], 0.08 / 12)


def has_data():
    return all((DATA / p).exists() for p in FILES["V2005"].values())


@pytest.mark.skipif(not has_data(), reason="run `python -m naive_diversification.fetch` first")
def test_parsers_on_paper_files():
    first = {  # first monthly row printed in each V2005 file
        "ind": (192607, [1.43, 15.63, 4.60, -0.74, 2.89, 0.83, -2.80, 1.76, 7.04, 2.27]),
        "ff": (192607, [2.65, -2.38, -3.03, 0.22]),
        "mom": (192701, [0.17]),
        "p25": (192607, [5.72, -4.86, -0.64, -1.36, 0.23]),
    }
    for key, (date, row) in first.items():
        d, v, _ = read_block(DATA / FILES["V2005"][key])
        assert v.shape[1] == {"ind": 10, "p25": 25, "ff": 4, "mom": 1}[key]
        assert d[0] == date and np.allclose(v[0, : len(row)], row)
        sel = (d >= 196307) & (d <= 200411)
        assert sel.sum() == 497 and not np.isnan(v[sel]).any()
    ds = load("V2005", "FF-4-factor")
    assert ds.R.shape == (497, 24) and ds.dates[0] == 196307 and ds.dates[-1] == 200411
