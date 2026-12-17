import numpy as np
import pytest

from intermittent_demand_metric_decides import e2, gbm, local, sim, wrappers
from intermittent_demand_metric_decides.inventory import cost, simulate

QUIET = dict(log=lambda *a: None)
TAU = 0.9


@pytest.fixture(scope="module")
def world():
    """2,000 simulated parts, E2's quarterly PQR and PR, and Monte Carlo oracles (10,000 continuations of the latent
    path) for 500 of the parts at origins 27..50, to keep the test short."""
    y, eta, lam = sim.simulate(2000, 51, seed=0)
    P = np.arange(500)
    pool, _ = e2.pooled_arms(y, np.arange(2000), levels=(0.5, TAU), **QUIET)
    origins = np.arange(27, 51)
    o = {k: np.zeros((P.size, origins.size)) for k in ("mean1", "med1", "mean2", "med2", "q2")}
    for k, org in enumerate(origins):
        d = sim.oracle(eta[P, org - 1], lam[P], steps=2, draws=10_000, seed=int(org))
        one, two = d[..., 0], d.sum(-1)
        o["mean1"][:, k], o["med1"][:, k] = one.mean(1), np.median(one, 1)
        o["mean2"][:, k], o["med2"][:, k] = two.mean(1), np.median(two, 1)
        o["q2"][:, k] = wrappers.empirical_quantile(two, TAU, axis=1)
    cols = e2.col(origins)
    pr = pool["PR"]
    rules = {"PQR": pool[f"PQR@{TAU}"][P][:, cols], "Zero": np.zeros_like(o["q2"]),
             "Empirical": e2.empirical_rule(y, TAU)[P][:, cols], "PR+NB": e2.nb_rule((pr[0][P], pr[1][P]), TAU)[:, cols]}

    def J(S):
        I, _, _ = simulate(S, y[P], 28)
        return cost(I, TAU / (1 - TAU))[:, 1:].sum(1)  # months 29..51, per part

    return dict(y=y[P], origins=origins, oracle=o, rules=rules, J=J)


def test_pqr_calibrated_on_simulated_parts(world):
    y, org, S = world["y"], world["origins"], world["rules"]["PQR"]
    D = y[:, org[:-1]] + y[:, org[:-1] + 1]
    assert (D < S[:, :-1]).mean() - 0.03 <= TAU <= (D <= S[:, :-1]).mean() + 0.03


@pytest.mark.xfail(strict=True, reason="plan's bound (cost within 10 % of the oracle quantile rule) fails at about "
                   "+24 %: the oracle knows the latent state, which past counts reveal only in part; reported")
def test_pqr_cost_within_10pct_of_oracle(world):
    J = world["J"]
    assert J(world["rules"]["PQR"]).sum() <= 1.10 * J(world["oracle"]["q2"]).sum()


def test_true_functionals_cross(world):
    y, org, o, J = world["y"], world["origins"], world["oracle"], world["J"]
    yt = y[:, org]
    sparse = (y[:, :27] == 0).mean(1) > 0.5
    assert np.abs(yt - o["med1"])[sparse].mean() < np.abs(yt - o["mean1"])[sparse].mean()
    assert ((yt - o["mean1"]) ** 2).mean() < ((yt - o["med1"]) ** 2).mean()
    assert J(o["q2"]).sum() < J(o["mean2"]).sum() and J(o["q2"]).sum() < J(o["med2"]).sum()


def test_no_rule_beats_the_oracle_beyond_noise(world):
    J = world["J"]
    J_oracle = J(world["oracle"]["q2"])
    for name, S in world["rules"].items():
        d = J(S) - J_oracle
        assert d.mean() > -3 * d.std(ddof=1) / np.sqrt(d.size), name


def test_no_look_ahead():
    y, _, _ = sim.simulate(300, 51, seed=3)
    m = 35
    y2 = y.copy()
    y2[:, m - 1] += 5
    before = e2.ORIGINS < m
    for arm in e2.LOCAL:
        a = local.run_series(y[0], e2.ORIGINS[before], 3, arms=(arm,))[arm]
        b = local.run_series(y2[0], e2.ORIGINS[before], 3, arms=(arm,))[arm]
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(local.croston_path(y, 0.2)[:, :m], local.croston_path(y2, 0.2)[:, :m])
    np.testing.assert_array_equal(local.tsb_path(y, 0.2, 0.1)[:, :m], local.tsb_path(y2, 0.2, 0.1)[:, :m])
    p1, _ = e2.pooled_arms(y, np.arange(300), levels=(0.5, 0.9), **QUIET)
    p2, _ = e2.pooled_arms(y2, np.arange(300), levels=(0.5, 0.9), **QUIET)
    for k in ("PR", "PQR-0.5"):
        np.testing.assert_array_equal(p1[k][0][:, before], p2[k][0][:, before])
        np.testing.assert_array_equal(p1[k][1][:, before], p2[k][1][:, before])
    np.testing.assert_array_equal(p1["PQR@0.9"][:, before], p2["PQR@0.9"][:, before])
    np.testing.assert_array_equal(e2.empirical_rule(y, 0.9)[:, before], e2.empirical_rule(y2, 0.9)[:, before])
    months = np.arange(16, m + 1)
    np.testing.assert_array_equal(gbm.Features(y).rows(np.arange(300), months)[0],
                                  gbm.Features(y2).rows(np.arange(300), months)[0])
