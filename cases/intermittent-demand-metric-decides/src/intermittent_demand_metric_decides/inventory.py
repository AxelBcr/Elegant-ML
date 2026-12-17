"""Order-up-to simulation with a one-month lead time, backorders and no fixed order cost.

Month m: receive the order placed at the start of month m-1; position x = net inventory (nothing else is on order);
order q = (S_{m-1} - x)^+, which arrives at the start of month m+1; serve demand y_m; cost on the end-of-month net
inventory I_m. The simulation starts at month `start` with net inventory S_{start-1} and nothing on order.
"""

import numpy as np


def simulate(S: np.ndarray, y: np.ndarray, start: int, lead: int = 1):
    """S[:, k] is the level set at origin start-1+k (k = 0..); y has months as columns (month m in column m-1).

    Returns end-of-month net inventory I (n, months start..T), an overshoot flag per decision month (position before
    ordering above S), and the order placed in each month.
    """
    n, T = y.shape
    months = np.arange(start, T + 1)
    net = S[:, 0].astype(float).copy()
    pipe = [np.zeros(n) for _ in range(lead)]  # pipe[j] arrives j+1 months from now
    I = np.empty((n, months.size))
    over = np.zeros((n, months.size), bool)
    Q = np.empty((n, months.size))
    for k, m in enumerate(months):
        if lead:
            net = net + pipe.pop(0)
        x = net + sum(pipe)
        level = S[:, k] if k < S.shape[1] else x
        over[:, k] = x > level
        q = Q[:, k] = np.maximum(level - x, 0.0)
        if lead:
            pipe.append(q)
        else:
            net = net + q
        net = net - y[:, m - 1]
        I[:, k] = net
    return I, over, Q


def cost(I: np.ndarray, b: float, h: float = 1.0) -> np.ndarray:
    return h * np.maximum(I, 0) + b * np.maximum(-I, 0)


def backorder_cost(tau: float, h: float = 1.0) -> float:
    return h * tau / (1 - tau)
