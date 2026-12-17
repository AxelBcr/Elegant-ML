import numpy as np
import pytest

from james_stein_batting_averages import data


@pytest.fixture(scope="session")
def df():
    if not data.MONTHLY.exists():
        pytest.skip("derived table absent: run `uv run python -m james_stein_batting_averages.fetch`")
    return data.load()


@pytest.fixture(scope="session")
def sp2005(df):
    return data.split(df, 2005)


def simulate(sp, rng, mu=(0.53, 0.40), tau2=(0.0011, 0.0040)):
    """Known truth on the real at-bats: theta ~ N(0.53, 0.0011) for nonpitchers (Brown's tau^2, p. 29) and
    N(0.40, 0.0040) for pitchers (set by hand); hits binomial per month bin and per half."""
    g = sp.pitcher.astype(int)
    theta = rng.normal(np.array(mu)[g], np.sqrt(np.array(tau2)[g]))
    p = np.sin(theta) ** 2
    months = None
    if sp.months is not None:
        months = sp.months.copy()
        months[:, 1, :] = rng.binomial(sp.months[:, 0, :], p[:, None])
        h1 = months[:, 1, :].sum(axis=1)
    else:
        h1 = rng.binomial(sp.N1, p)
    h2 = rng.binomial(sp.N2, p)
    return data.Split(sp.season, sp.id, sp.pitcher, h1, sp.N1, h2, sp.N2, months), theta
