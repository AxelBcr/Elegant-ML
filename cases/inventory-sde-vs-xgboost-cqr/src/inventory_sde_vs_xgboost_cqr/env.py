"""The inventory environment: the transition function and the cost, for many (seed, SKU) pairs at once."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

L = 3  # lead time in trading days
# policy(t, net, transit) -> orders (P,); net is the net inventory after today's receipt, transit (L - 1, P) holds the
# orders arriving on days t + 1 .. t + L - 1
Policy = Callable[[int, np.ndarray, np.ndarray], np.ndarray]


@dataclass
class Outcome:
    cost: np.ndarray  # (T, P) daily cost
    orders: np.ndarray  # (T, P)
    net: np.ndarray  # (T, P) end-of-day net inventory
    lost: np.ndarray  # (P,) cumulative units lost to yield


def simulate(policy: Policy, demand: np.ndarray, rho: np.ndarray, net0: np.ndarray, h: float, b: float,
             K: float) -> Outcome:
    """Day t: receive rho_t q_{t-L}; place q_t; serve d_t with backorders; charge cost on the end-of-day net inventory."""
    T, P = demand.shape
    q = np.zeros((T, P))
    net = np.asarray(net0, float).copy()
    nets = np.zeros((T, P))
    lost = np.zeros(P)
    for t in range(T):
        if t >= L:
            net += rho[t] * q[t - L]
            lost += (1 - rho[t]) * q[t - L]
        transit = np.zeros((L - 1, P))
        for k in range(L - 1):
            if t - L + 1 + k >= 0:
                transit[k] = q[t - L + 1 + k]
        q[t] = np.maximum(policy(t, net, transit), 0.0)
        net -= demand[t]
        nets[t] = net
    cost = h * np.maximum(nets, 0) + b * np.maximum(-nets, 0) + K * (q > 0)
    return Outcome(cost, q, nets, lost)


def order_up_to(level: np.ndarray, net: np.ndarray, transit: np.ndarray, rho_bar: np.ndarray | float) -> np.ndarray:
    """q = (S - x)^+ / rho_bar with x the position counting transit orders at the expected yield."""
    x = net + rho_bar * transit.sum(0)
    return np.maximum(level - x, 0.0) / rho_bar
