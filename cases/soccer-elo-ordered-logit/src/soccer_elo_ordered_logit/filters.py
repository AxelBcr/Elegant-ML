"""Elo and pi-rating passes over a match stream (numba).

Matches sharing a `block` are predicted from the ratings at the end of the previous block; their updates are then
applied in file order.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def elo_pass(block, h, a, gh, ga, n_teams, k0, gamma, home_adv=0.0):
    """Returns (x, R): x = (R_h - R_a) / 100 before each match, R the final ratings."""
    n = h.shape[0]
    R = np.full(n_teams, 1500.0)
    x = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and block[j] == block[i]:
            x[j] = (R[h[j]] - R[a[j]]) / 100.0
            j += 1
        for m in range(i, j):
            e = 1.0 / (1.0 + 10.0 ** (-(R[h[m]] - R[a[m]] + home_adv) / 400.0))
            gd = gh[m] - ga[m]
            s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0)
            u = k0 * (1.0 + abs(gd)) ** gamma * (s - e)
            R[h[m]] += u
            R[a[m]] -= u
        i = j
    return x, R


@njit(cache=True)
def pi_expected(r):
    """Expected goal difference against an average side for a rating r (Constantinou and Fenton, b = 10, c = 3)."""
    return np.sign(r) * (10.0 ** (abs(r) / 3.0) - 1.0)


@njit(cache=True)
def pi_pass(block, h, a, gh, ga, n_teams, lam, gam, active):
    """Pi-ratings over the active matches. Returns (out, Rh, Ra): out (n, 5) holds the home and away rating of the
    home team, the home and away rating of the away team, and the expected goal difference g_D, all before the match
    (NaN for inactive rows); Rh and Ra are the final home and away ratings."""
    n = h.shape[0]
    Rh = np.zeros(n_teams)
    Ra = np.zeros(n_teams)
    out = np.full((n, 5), np.nan)
    i = 0
    while i < n:
        j = i
        while j < n and block[j] == block[i]:
            if active[j]:
                out[j, 0] = Rh[h[j]]
                out[j, 1] = Ra[h[j]]
                out[j, 2] = Rh[a[j]]
                out[j, 3] = Ra[a[j]]
                out[j, 4] = pi_expected(Rh[h[j]]) - pi_expected(Ra[a[j]])
            j += 1
        for m in range(i, j):
            if not active[m]:
                continue
            err = (gh[m] - ga[m]) - (pi_expected(Rh[h[m]]) - pi_expected(Ra[a[m]]))
            psi = 3.0 * np.log10(1.0 + abs(err))
            step = lam * psi if err > 0 else -lam * psi
            Rh[h[m]] += step
            Ra[h[m]] += gam * step
            Ra[a[m]] -= step
            Rh[a[m]] -= gam * step
        i = j
    return out, Rh, Ra
