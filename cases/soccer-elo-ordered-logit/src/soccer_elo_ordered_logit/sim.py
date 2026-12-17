"""Simulated leagues from a dynamic Poisson goals model, a family different from Elo-OL (README, Tests)."""

import numpy as np
import pandas as pd
from scipy.stats import poisson

MU, HOME = 0.1, 0.29


def round_robin(n: int) -> list[list[tuple[int, int]]]:
    """Double round robin by the circle method: 2 (n - 1) rounds of n / 2 matches."""
    teams = list(range(n))
    rounds = []
    for r in range(n - 1):
        pairs = [(teams[i], teams[n - 1 - i]) for i in range(n // 2)]
        rounds.append([(a, b) if r % 2 == 0 else (b, a) for a, b in pairs])
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return rounds + [[(b, a) for a, b in rnd] for rnd in rounds]


def wdl(lam_h: np.ndarray, lam_a: np.ndarray, max_goals: int = 20) -> np.ndarray:
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], lam_h[:, None])
    pa = poisson.pmf(g[None, :], lam_a[:, None])
    joint = ph[:, :, None] * pa[:, None, :]
    i, j = np.meshgrid(g, g, indexing="ij")
    p = np.stack([(joint * (i > j)).sum((1, 2)), (joint * (i == j)).sum((1, 2)), (joint * (i < j)).sum((1, 2))], 1)
    return p / p.sum(axis=1, keepdims=True)


def simulate(n_leagues: int = 1, n_teams: int = 20, n_seasons: int = 10, tau: float = 0.0,
             season_shock: float = 0.1, seed: int = 2017) -> pd.DataFrame:
    """Matches with the columns the pipeline uses plus the oracle's (pW, pD, pL)."""
    rng = np.random.default_rng(seed)
    schedule = round_robin(n_teams)
    rows = []
    for lg in range(n_leagues):
        att = rng.normal(0, 0.2, n_teams)
        dfn = rng.normal(0, 0.2, n_teams)
        for s in range(n_seasons):
            if s > 0 and season_shock > 0:
                att += rng.normal(0, season_shock, n_teams)
                dfn += rng.normal(0, season_shock, n_teams)
            for r, rnd in enumerate(schedule):
                day = s * 400 + r * 7
                for i, j in rnd:
                    lh = np.exp(MU + HOME + att[i] - dfn[j])
                    la = np.exp(MU + att[j] - dfn[i])
                    gh, ga = rng.poisson(lh), rng.poisson(la)
                    rows.append((lg, s, day, i, j, lh, la, gh, ga))
                if tau > 0:
                    for i, j in rnd:
                        for t in (i, j):
                            att[t] += rng.normal(0, tau)
                            dfn[t] += rng.normal(0, tau)
    d = pd.DataFrame(rows, columns=["lg", "s", "day", "i", "j", "lh", "la", "hs", "as_"])
    d = d.sort_values(["day", "lg"], kind="stable").reset_index(drop=True)
    d["Lge"] = "SIM" + d["lg"].astype(str)
    d["season"] = 2000 + d["s"]
    d["Sea"] = d["season"].map(lambda v: f"{v % 100:02d}-{(v + 1) % 100:02d}")
    d["Date"] = pd.Timestamp("2000-08-01") + pd.to_timedelta(d["day"], unit="D")
    d["HT"] = d["Lge"] + "_" + d["i"].astype(str)
    d["AT"] = d["Lge"] + "_" + d["j"].astype(str)
    d["y"] = np.select([d["hs"] > d["as_"], d["hs"] == d["as_"]], [0, 1], 2)
    p = wdl(d["lh"].to_numpy(), d["la"].to_numpy())
    d["pW"], d["pD"], d["pL"] = p[:, 0], p[:, 1], p[:, 2]
    return d
