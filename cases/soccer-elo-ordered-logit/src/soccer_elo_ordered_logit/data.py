"""Load and clean ISDB v1.0 and v2.0, the 206 challenge matches and the two submitted forecast files."""

import numpy as np
import pandas as pd

from .fetch import DATA

# (league, season label, name in the file) -> name used here; README, Reproduction, Data, "Name collisions"
COLLISIONS = {
    ("RUS2", "15-16", "Spartak Moscow"): "Spartak Moscow 2",
    ("RUS2", "15-16", "Zenit St Petersburg"): "Zenit St Petersburg 2",
    ("RUS2", "16-17", "Spartak Moscow"): "Spartak Moscow 2",
    ("RUS2", "16-17", "Zenit St Petersburg"): "Zenit St Petersburg 2",
    ("ENG3", "16-17", "Chester"): "Chesterfield",
}
OUTCOME = {"W": 0, "D": 1, "L": 2}
EPOCH = pd.Timestamp("2000-01-01")


def log(msg: str) -> None:
    print(msg, flush=True)


def _collisions(df: pd.DataFrame) -> pd.DataFrame:
    long = pd.concat([
        df[["Sea", "Lge", "HT"]].rename(columns={"HT": "team"}),
        df[["Sea", "Lge", "AT"]].rename(columns={"AT": "team"}),
    ]).drop_duplicates()
    n = long.groupby(["Sea", "team"])["Lge"].transform("nunique")
    return long[n > 1].sort_values(["Sea", "team", "Lge"])


def load_isdb(version: str, verbose: bool = True) -> pd.DataFrame:
    """Cleaned matches sorted by date, file order kept within a date."""
    say = log if verbose else (lambda m: None)
    df = pd.read_csv(DATA / f"ISDBv{version}.txt", sep="\t", dtype=str, keep_default_na=False)
    say(f"v{version}: {len(df):,} rows read")
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    key = ["Lge", "Date", "HT", "AT"]
    dup = df[df.duplicated(key, keep=False)]
    if len(dup):
        keep = dup.sort_values("Sea", kind="stable").groupby(key).tail(1).index
        drop = dup.index.difference(keep)
        for (lge, sea), n in df.loc[drop].groupby(["Lge", "Sea"]).size().items():
            say(f"v{version}: dropped {n} rows of {lge} labelled {sea}, duplicated under a later label")
        df = df.drop(drop)
    found = _collisions(df)
    for (sea, team), g in found.groupby(["Sea", "team"]):
        covered = any((lge, sea, team) in COLLISIONS for lge in g["Lge"])
        say(f"v{version}: name collision {team} in {sea}: {', '.join(g['Lge'])}")
        if not covered:
            raise SystemExit(f"v{version}: team {team} plays in two leagues in {sea} and is absent from the table")
    for (lge, sea, old), new in COLLISIONS.items():
        m = (df["Lge"] == lge) & (df["Sea"] == sea)
        for col in ("HT", "AT"):
            hit = m & (df[col] == old)
            if hit.any():
                say(f"v{version}: renamed {hit.sum()} {col} rows of {old} in {lge} {sea} to {new}")
                df.loc[hit, col] = new
    if len(_collisions(df)):
        raise SystemExit(f"v{version}: name collisions remain after renaming")
    df["hs"] = df["HS"].astype(int)
    df["as_"] = df["AS"].astype(int)
    df["y"] = df["WDL"].map(OUTCOME).astype(int)
    gd = df["hs"] - df["as_"]
    if not ((np.sign(gd) == np.select([df["y"] == 0, df["y"] == 1], [1, 0], -1)).all() and (gd == df["GD"].astype(int)).all()):
        raise SystemExit(f"v{version}: WDL, GD and the goals disagree")
    df["season"] = 2000 + df["Sea"].str[:2].astype(int)
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    say(f"v{version}: {len(df):,} rows after cleaning, {df['Date'].min().date()} to {df['Date'].max().date()}")
    return df[["Sea", "season", "Lge", "Date", "HT", "AT", "hs", "as_", "y"]]


def load_challenge() -> pd.DataFrame:
    """The 206 challenge matches with their outcomes (rows 1 to 206 of Sheet1)."""
    x = pd.read_excel(DATA / "Prediction_set_real_outcomes.xlsx", sheet_name="Sheet1").iloc[:206].copy()
    x["Date"] = pd.to_datetime(x["Date"].astype(str).str.replace("*", "", regex=False).str.strip(), format="%d/%m/%Y")
    x["hs"] = x["HS"].astype(int)
    x["as_"] = x["AS"].astype(int)
    x["y"] = x["WDL"].map(OUTCOME).astype(int)
    return x[["Lge", "Date", "HT", "AT", "hs", "as_", "y"]].reset_index(drop=True)


def load_submission(name: str, challenge: pd.DataFrame) -> np.ndarray:
    """Submitted (W, D, L) probabilities aligned with the 206 challenge rows, renormalised to sum to 1."""
    files = {"hubacek": ("Hubacek_predictions_20170330.xlsx", "Prediction"),
             "constantinou": ("Constantinou_predictions_(Team_ACC).xlsx", "Sheet1")}
    f, sheet = files[name]
    s = pd.read_excel(DATA / f, sheet_name=sheet)
    m = challenge[["Lge", "HT", "AT"]].merge(s[["Lge", "HT", "AT", "xW", "xD", "xL"]], on=["Lge", "HT", "AT"],
                                              how="left", validate="one_to_one")
    p = m[["xW", "xD", "xL"]].to_numpy(float)
    if np.isnan(p).any():
        raise SystemExit(f"{name}: {np.isnan(p).any(axis=1).sum()} challenge matches without a forecast")
    return p / p.sum(axis=1, keepdims=True)


def encode(df: pd.DataFrame, teams: dict | None = None) -> tuple[dict, dict]:
    """Integer arrays for the filters and features; `block` groups matches predicted from the same state."""
    if teams is None:
        names = pd.unique(pd.concat([df["HT"], df["AT"]]))
        teams = {t: i for i, t in enumerate(names)}
    leagues = {l: i for i, l in enumerate(sorted(df["Lge"].unique()))}
    block = df["block"].to_numpy(np.int64) if "block" in df else (df["Date"] - EPOCH).dt.days.to_numpy(np.int64)
    arr = dict(
        block=block,
        day=(df["Date"] - EPOCH).dt.days.to_numpy(np.int64),
        h=df["HT"].map(teams).to_numpy(np.int64),
        a=df["AT"].map(teams).to_numpy(np.int64),
        gh=df["hs"].to_numpy(np.int64),
        ga=df["as_"].to_numpy(np.int64),
        y=df["y"].to_numpy(np.int64),
        season=df["season"].to_numpy(np.int64),
        lg=df["Lge"].map(leagues).to_numpy(np.int64),
        n_teams=len(teams),
    )
    return arr, teams


def with_challenge(v1: pd.DataFrame, challenge: pd.DataFrame) -> pd.DataFrame:
    """v1.0 followed by the 206 matches as one block: all predicted from the state after the last v1.0 match."""
    v = v1.copy()
    v["block"] = (v["Date"] - EPOCH).dt.days
    c = challenge.copy()
    last = v.groupby("Lge")["Sea"].max()
    c["Sea"] = c["Lge"].map(last)
    c["season"] = 2000 + c["Sea"].str[:2].astype(int)
    c["block"] = v["block"].max() + 1
    c["challenge"] = True
    v["challenge"] = False
    return pd.concat([v, c[v.columns]], ignore_index=True)
