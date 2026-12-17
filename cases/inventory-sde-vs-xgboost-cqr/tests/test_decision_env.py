import itertools

import numpy as np

from inventory_sde_vs_xgboost_cqr.baselines import lot_sizing_backlog
from inventory_sde_vs_xgboost_cqr.decision import lead_sums, position_grid, saa_order
from inventory_sde_vs_xgboost_cqr.env import L, simulate


def test_iid_demand_orders_up_to_critical_fractile_of_lead_sums():
    rng = np.random.default_rng(0)
    P, S, H = 8, 1000, 10
    D = rng.gamma(2.0, 5.0 * (1 + np.arange(P))[:, None, None], (P, S, H + L))
    net, transit, rho_hat = np.zeros(P), np.zeros((L - 1, P)), np.ones((P, H + L))
    tau = 19 / 20
    q = saa_order(D, None, rho_hat, net, transit, 1.0, 19.0, 0.0)
    W = lead_sums(D, H)
    target = np.quantile(W[:, :, 0], tau, axis=1, method="inverted_cdf")
    _, delta = position_grid(W, net)
    assert np.all(np.abs(q - target) <= delta), (q - target) / delta


def test_transition_conserves_units():
    rng = np.random.default_rng(1)
    T, P = 60, 5
    demand = rng.poisson(10, (T, P)).astype(float)
    rho = rng.beta(5, 2, (T, P))
    net0 = np.full(P, 15.0)
    out = simulate(lambda t, net, tr: rng.uniform(0, 25, P), demand, rho, net0, 1.0, 19.0, 0.0)
    on_hand, backlog = np.maximum(out.net[-1], 0), np.maximum(-out.net[-1], 0)
    pipeline = out.orders[T - L:].sum(0)
    served = demand.sum(0) - backlog
    np.testing.assert_allclose(on_hand + pipeline + out.lost, net0 + out.orders.sum(0) - served)


def _brute_force_lot_sizing(d, h, b, K):
    n, best = len(d), np.inf
    for mask in itertools.product([0, 1], repeat=n):
        days = [j for j in range(n) if mask[j]]
        cost = K * len(days)
        for t, dt in enumerate(d):
            prev = [j for j in days if j <= t]
            nxt = [j for j in days if j > t]
            options = [b * (n - t) * dt] if not nxt else [b * (nxt[0] - t) * dt]
            if prev:
                options.append(h * (t - prev[-1]) * dt)
            cost += min(options)
        best = min(best, cost)
    return best


def test_lot_sizing_with_backlog_matches_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(20):
        d = rng.integers(0, 12, 7).astype(float)
        h, b, K = 1.0, float(rng.choice([2, 4, 19])), float(rng.choice([5, 20, 60]))
        assert np.isclose(lot_sizing_backlog(d, h, b, K), _brute_force_lot_sizing(d, h, b, K))
