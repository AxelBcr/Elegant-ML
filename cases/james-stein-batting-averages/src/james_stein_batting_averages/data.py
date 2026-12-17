"""Clean the Retrosheet game logs into per-batter monthly totals (README > Reproduction > Data > Cleaning).

The derived table `data/derived/monthly_1996_2019.csv` holds one row per season and batter with at least one
regular-season at-bat: the pitcher flag and at-bats and hits per month bin (4 = March and April, 5, 6, 7, 8,
9 = September and October). `data/derived/allstar_2005.csv` holds the 2005 All-Star split (ablation 5).
"""

import hashlib
import zipfile
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .transform import arcsine

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"
DERIVED = DATA / "derived"
MONTHLY = DERIVED / "monthly_1996_2019.csv"
ALLSTAR = DERIVED / "allstar_2005.csv"
SEASONS = range(1996, 2020)
BINS = (4, 5, 6, 7, 8, 9)
POSITIONS = ["g_c", "g_1b", "g_2b", "g_3b", "g_ss", "g_lf", "g_cf", "g_rf", "g_dh"]
ALLSTAR_DATES = (20050710, 20050714)  # first half through 10 July, second half from 14 July


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _aggregate_batting() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["id", "stattype", "b_ab", "b_h", "date", "gametype"]
    monthly, allstar, counts = [], [], {}

    def add(key, n):
        counts[key] = counts.get(key, 0) + int(n)

    with zipfile.ZipFile(DATA / "batting.zip") as z, z.open("batting.csv") as f:
        for chunk in pd.read_csv(f, usecols=cols, chunksize=2_000_000, dtype={"id": str, "stattype": str,
                                                                              "gametype": str}):
            add("rows_all_seasons", len(chunk))
            season = chunk["date"] // 10000
            chunk = chunk[(season >= SEASONS[0]) & (season <= SEASONS[-1])]
            add("rows_1996_2019", len(chunk))
            for gt, n in chunk["gametype"].value_counts().items():
                add(f"gametype_{gt}", n)
            chunk = chunk[chunk["gametype"] == "regular"]
            add("dropped_stattype_not_value", (chunk["stattype"] != "value").sum())
            chunk = chunk[chunk["stattype"] == "value"]
            add("dropped_missing_ab_or_h", chunk[["b_ab", "b_h"]].isna().any(axis=1).sum())
            chunk = chunk.dropna(subset=["b_ab", "b_h"])
            add("rows_kept", len(chunk))
            month = (chunk["date"] // 100) % 100
            chunk = chunk.assign(season=chunk["date"] // 10000, bin=month.clip(4, 9))
            monthly.append(chunk.groupby(["season", "id", "bin"])[["b_ab", "b_h"]].sum())
            a = chunk[(chunk["season"] == 2005) & ((chunk["date"] <= ALLSTAR_DATES[0]) |
                                                    (chunk["date"] >= ALLSTAR_DATES[1]))]
            a = a.assign(half=np.where(a["date"] <= ALLSTAR_DATES[0], 1, 2))
            allstar.append(a.groupby(["id", "half"])[["b_ab", "b_h"]].sum())
    for k, v in sorted(counts.items()):
        print(f"  batting.csv {k}: {v:,}")
    print("  dropped: every gametype other than regular (playoff = tiebreaker games, and the postseason "
          "and All-Star rows listed above), seasons outside 1996 to 2019")
    m = pd.concat(monthly).groupby(level=[0, 1, 2]).sum()
    a = pd.concat(allstar).groupby(level=[0, 1]).sum()
    return m, a


def _pitcher_flag() -> pd.Series:
    with zipfile.ZipFile(DATA / "allplayers.zip") as z, z.open("allplayers.csv") as f:
        ap = pd.read_csv(f, usecols=["id", "season", "g_p", *POSITIONS], dtype={"id": str})
    ap = ap[(ap["season"] >= SEASONS[0]) & (ap["season"] <= SEASONS[-1])]
    g = ap.groupby(["season", "id"]).sum()
    other = g[POSITIONS].max(axis=1)
    print(f"  allplayers.csv: {len(g):,} batter-seasons, ties between g_p and another position: "
          f"{int(((g['g_p'] == other) & (other > 0)).sum())}")
    return (g["g_p"] > other).astype(int).rename("pitcher")


def build() -> dict:
    """Write the derived tables and return their sha256."""
    DERIVED.mkdir(parents=True, exist_ok=True)
    m, a = _aggregate_batting()
    ab = m["b_ab"].unstack("bin", fill_value=0).reindex(columns=BINS, fill_value=0).astype(int)
    h = m["b_h"].unstack("bin", fill_value=0).reindex(columns=BINS, fill_value=0).astype(int)
    t = pd.concat([ab.add_prefix("AB"), h.add_prefix("H")], axis=1)
    t.columns = [f"AB{b}" for b in BINS] + [f"H{b}" for b in BINS]
    n0 = len(t)
    t = t[t[[f"AB{b}" for b in BINS]].sum(axis=1) >= 1]
    print(f"  dropped batter-seasons with no at-bat: {n0 - len(t):,}")
    pit = _pitcher_flag()
    t = t.join(pit, how="left")
    print(f"  batter-seasons without an allplayers row (set to nonpitcher): {int(t['pitcher'].isna().sum())}")
    t["pitcher"] = t["pitcher"].fillna(0).astype(int)
    t = t.reset_index()
    t = t[["season", "id", "pitcher", *[f"AB{b}" for b in BINS], *[f"H{b}" for b in BINS]]]
    t = t.sort_values(["season", "id"])
    t.to_csv(MONTHLY, index=False, lineterminator="\n")
    a = a.unstack("half", fill_value=0).astype(int)
    a.columns = [f"{'AB' if c == 'b_ab' else 'H'}{half}" for c, half in a.columns]
    a = a.reset_index()[["id", "AB1", "H1", "AB2", "H2"]].sort_values("id")
    a.to_csv(ALLSTAR, index=False, lineterminator="\n")
    print(f"  wrote {MONTHLY.name}: {len(t):,} batter-seasons; {ALLSTAR.name}: {len(a):,} batters")
    return {MONTHLY.name: sha256(MONTHLY), ALLSTAR.name: sha256(ALLSTAR)}


def load() -> pd.DataFrame:
    return pd.read_csv(MONTHLY, dtype={"id": str})


@dataclass(frozen=True)
class Split:
    """First-half data of the batters in S1 and their second-half data; arrays aligned by batter."""

    season: int
    id: np.ndarray
    pitcher: np.ndarray
    H1: np.ndarray
    N1: np.ndarray
    H2: np.ndarray
    N2: np.ndarray
    months: np.ndarray | None = None  # (P, 2, 3): at-bats and hits in the April, May and June bins

    def __post_init__(self):
        object.__setattr__(self, "X1", arcsine(self.H1, self.N1))
        object.__setattr__(self, "X2", arcsine(self.H2, np.maximum(self.N2, 1)))
        object.__setattr__(self, "s2", 1.0 / (4.0 * self.N1))
        object.__setattr__(self, "R1", self.H1 / self.N1)
        object.__setattr__(self, "R2", self.H2 / np.maximum(self.N2, 1))
        object.__setattr__(self, "V", self.N2 >= 11)

    def take(self, idx) -> "Split":
        kw = {f.name: getattr(self, f.name)[idx] for f in fields(self)
              if f.name != "season" and getattr(self, f.name) is not None}
        return replace(self, **kw)

    def __len__(self):
        return len(self.N1)


def split(df: pd.DataFrame, season: int, kind: str = "half", min1: int = 11, nonpitchers: bool = False) -> Split:
    """Batters of `season` with at least `min1` at-bats in the estimation period (README > Cleaning, step 5)."""
    if kind == "allstar":
        d = pd.read_csv(ALLSTAR, dtype={"id": str}).merge(df[df["season"] == 2005][["id", "pitcher"]], on="id")
        n1, h1, n2, h2 = (d[c].to_numpy() for c in ("AB1", "H1", "AB2", "H2"))
    else:
        d = df[df["season"] == season]
        first = {"half": (4, 5, 6), "month1": (4,), "five": (4, 5, 6, 7, 8)}[kind]
        second = [b for b in BINS if b not in first]
        n1 = d[[f"AB{b}" for b in first]].sum(axis=1).to_numpy()
        h1 = d[[f"H{b}" for b in first]].sum(axis=1).to_numpy()
        n2 = d[[f"AB{b}" for b in second]].sum(axis=1).to_numpy()
        h2 = d[[f"H{b}" for b in second]].sum(axis=1).to_numpy()
    keep = n1 >= min1
    if nonpitchers:
        keep &= d["pitcher"].to_numpy() == 0
    d = d[keep]
    months = None
    if kind == "half":
        months = np.stack([d[[f"AB{b}" for b in (4, 5, 6)]].to_numpy(), d[[f"H{b}" for b in (4, 5, 6)]].to_numpy()],
                          axis=1)
    return Split(season, d["id"].to_numpy(), d["pitcher"].to_numpy().astype(bool), h1[keep], n1[keep], h2[keep],
                 n2[keep], months)
