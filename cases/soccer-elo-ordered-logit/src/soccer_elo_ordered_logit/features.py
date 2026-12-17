"""The GBT-all features of Hubáček et al. (2019) Table 2, computed from matches in earlier blocks only.

70 base columns (30 per team, 10 per match) plus 5 pi-rating columns per pi variant make the 75 of the plan.
"""

import numpy as np
import pandas as pd

from .filters import pi_pass

PI_RATES = [(0.035, 0.7), (0.06, 0.5), (0.1, 0.3)]
PI_HISTORY = ["3s", "all"]
PI_NAMES = ["h_pi_home", "h_pi_away", "a_pi_home", "a_pi_away", "pi_gd"]
DAMPING = 0.85


def _names() -> list[str]:
    stats = ["win", "draw", "gs_mean", "gs_sd", "gc_mean", "gc_sd"]
    team = [f"hist_{v}_{s}" for v in ("H", "A") for s in stats] + [f"form_{s}" for s in stats] + ["rest_days"]
    team += ["pagerank"] + [f"imp_top{k}" for k in range(1, 6)] + [f"imp_bottom{k}" for k in range(5, 0, -1)]
    match = ["round"] + ["lg_hg_mean", "lg_hg_sd", "lg_ag_mean", "lg_ag_sd", "lg_hwin", "lg_draw", "lg_gd_sd",
                         "lg_teams", "lg_rounds"]
    return [f"h_{c}" for c in team] + [f"a_{c}" for c in team] + match


NAMES = _names()


def _share_stats(n, w, d, gs, gs2, gc, gc2) -> list[float]:
    if n == 0:
        return [np.nan] * 6
    ms, mc = gs / n, gc / n
    return [w / n, d / n, ms, np.sqrt(max(gs2 / n - ms * ms, 0.0)), mc, np.sqrt(max(gc2 / n - mc * mc, 0.0))]


def _pagerank(P: np.ndarray, G: np.ndarray) -> np.ndarray:
    """PageRank on M_ij = points earned by i against j per game; edge j -> i, dangling columns spread evenly."""
    act = G.sum(axis=1) > 0
    out = np.full(len(G), np.nan)
    k = int(act.sum())
    if k == 0:
        return out
    Gs, Ps = G[np.ix_(act, act)], P[np.ix_(act, act)]
    M = np.divide(Ps, Gs, out=np.zeros_like(Ps), where=Gs > 0)
    col = M.sum(axis=0)
    S = np.where(col > 0, M / np.where(col > 0, col, 1.0), 1.0 / k)
    out[act] = np.linalg.solve(np.eye(k) - DAMPING * S, np.full(k, (1 - DAMPING) / k))
    return out


def build_base(df: pd.DataFrame, arr: dict) -> np.ndarray:
    """(n, 70) float32 features; df needs Lge and season, arr the encoded arrays (block, day, h, a, gh, ga, lg)."""
    n = len(df)
    F = np.full((n, len(NAMES)), np.nan, dtype=np.float32)
    block, day, h, a, gh, ga, lg = (arr[k] for k in ("block", "day", "h", "a", "gh", "ga", "lg"))
    si_all = arr["season"] - 2000
    nS = int(si_all.max()) + 1
    nT = arr["n_teams"]
    nL = int(lg.max()) + 1

    local = [dict() for _ in range(nL)]
    teams_ls = {}
    for l, s, t1, t2 in zip(lg, si_all, h, a):
        for t in (t1, t2):
            if t not in local[l]:
                local[l][t] = len(local[l])
            teams_ls.setdefault((l, s), set()).add(local[l][t])
    teams_ls = {k: np.array(sorted(v)) for k, v in teams_ls.items()}
    labels = {l: sorted({s for (ll, s) in teams_ls if ll == l}) for l in range(nL)}
    prev2 = {(l, s): [p for p in labels[l] if p < s][-2:] for (l, s) in teams_ls}

    P = [np.zeros((nS, len(local[l]), len(local[l])), np.float32) for l in range(nL)]
    G = [np.zeros((nS, len(local[l]), len(local[l])), np.float32) for l in range(nL)]
    TB = [np.zeros((nS, len(local[l]), 4)) for l in range(nL)]
    LA = np.zeros((nL, nS, 8))
    hist = np.zeros((nT, nS, 2, 7))
    form: dict[tuple, list] = {}
    last_day = np.full(nT, -1, np.int64)

    i = 0
    while i < n:
        j = i
        while j < n and block[j] == block[i]:
            j += 1
        groups = {}
        for m in range(i, j):
            key = (lg[m], si_all[m])
            if key in groups:
                continue
            l, s = key
            lo = max(s - 2, 0)
            pr = _pagerank(P[l][lo:s + 1].sum(0, dtype=np.float64), G[l][lo:s + 1].sum(0, dtype=np.float64))
            T = teams_ls[key]
            tb = TB[l][s]
            order = np.lexsort((-tb[T, 2], -tb[T, 1], -tb[T, 0]))
            ps = tb[T[order], 0]
            ref = np.concatenate([ps[:5], ps[-5:]])
            lf = [np.nan] * 9
            p2 = prev2[key]
            if p2:
                acc = LA[l, p2].sum(0)
                c = acc[0]
                mh, ma = acc[1] / c, acc[3] / c
                mgd = mh - ma
                last = TB[l][p2[-1]]
                played = last[:, 3] > 0
                lf = [mh, np.sqrt(max(acc[2] / c - mh * mh, 0)), ma, np.sqrt(max(acc[4] / c - ma * ma, 0)),
                      acc[5] / c, acc[6] / c, np.sqrt(max(acc[7] / c - mgd * mgd, 0)), played.sum(),
                      last[:, 3].max()]
            groups[key] = (pr, ref, lf)
        for m in range(i, j):
            l, s = lg[m], si_all[m]
            pr, ref, lf = groups[(l, s)]
            lo = max(s - 2, 0)
            row = []
            for t in (h[m], a[m]):
                for v in (0, 1):
                    row += _share_stats(*hist[t, lo:s + 1, v].sum(0))
                fl = form.get((t, s), [])
                if len(fl) >= 5:
                    f5 = np.array(fl[-5:], float)
                    row += _share_stats(5, (f5[:, 0] > f5[:, 1]).sum(), (f5[:, 0] == f5[:, 1]).sum(), f5[:, 0].sum(),
                                        (f5[:, 0] ** 2).sum(), f5[:, 1].sum(), (f5[:, 1] ** 2).sum())
                else:
                    row += [np.nan] * 6
                row.append(day[m] - last_day[t] if last_day[t] >= 0 else np.nan)
                li = local[l][t]
                row.append(pr[li])
                g = TB[l][s][li, 3]
                row += list((ref - TB[l][s][li, 0]) / g) if g > 0 else [np.nan] * 10
            row.append(TB[l][s][local[l][h[m]], 3] + 1)
            row += lf
            F[m] = row
        for m in range(i, j):
            l, s, th, ta, x, z = lg[m], si_all[m], h[m], a[m], gh[m], ga[m]
            win, dr = float(x > z), float(x == z)
            hist[th, s, 0] += (1, win, dr, x, x * x, z, z * z)
            hist[ta, s, 1] += (1, float(z > x), dr, z, z * z, x, x * x)
            form.setdefault((th, s), []).append((x, z))
            form.setdefault((ta, s), []).append((z, x))
            last_day[th] = last_day[ta] = day[m]
            LA[l, s] += (1, x, x * x, z, z * z, win, dr, (x - z) ** 2)
            ih, ia = local[l][th], local[l][ta]
            ph, pa = 3 * win + dr, 3 * float(z > x) + dr
            P[l][s, ih, ia] += ph
            P[l][s, ia, ih] += pa
            G[l][s, ih, ia] += 1
            G[l][s, ia, ih] += 1
            TB[l][s][ih] += (ph, x - z, x, 1)
            TB[l][s][ia] += (pa, z - x, z, 1)
        i = j
    return F


def pi_features(arr: dict, lam: float, gam: float, history: str) -> np.ndarray:
    """(n, 5) pi-rating columns; history "all" runs from 2000, "3s" restarts from zero over each match's current and
    two preceding season labels."""
    args = (arr["block"], arr["h"], arr["a"], arr["gh"], arr["ga"], arr["n_teams"], lam, gam)
    season = arr["season"]
    if history == "all":
        return pi_pass(*args, np.ones(len(season), np.bool_))[0]
    out = np.full((len(season), 5), np.nan)
    for s in np.unique(season):
        o = pi_pass(*args, (season >= s - 2) & (season <= s))[0]
        rows = season == s
        out[rows] = o[rows]
    return out


def all_pi(arr: dict) -> dict:
    return {(r, hist): pi_features(arr, r[0], r[1], hist) for r in PI_RATES for hist in PI_HISTORY}
