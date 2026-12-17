"""Download the data files named in the write-up's front matter, check their sha256, and parse them into losses."""

import hashlib
import io
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"
MARKET = "data/F-F_Research_Data_Factors_daily_CSV_202412.zip"
MARKET_LIVE = "data/live/F-F_Research_Data_Factors_daily_CSV.zip"
INDUSTRIES = "data/10_Industry_Portfolios_daily_CSV_202412.zip"
FLOAT_START = {  # first rate used: the date each currency floated against the dollar
    "DEXUSUK": "1972-06-23",
    "DEXJPUS": "1973-03-19",
    "DEXSZUS": "1973-03-19",
    "DEXCAUS": "1971-01-04",  # floating since June 1970, before the series starts
    "DEXUSAL": "1983-12-12",
}


def manifest():
    """The `files:` entries of the README front matter: path, url, bytes, sha256, release."""
    front = (CASE / "README.md").read_text(encoding="utf-8").split("\n---", 1)[0]
    entries = []
    for block in re.split(r"\n\s*- path: ", front.split("files:", 1)[1])[1:]:
        e = {"path": block.split("\n", 1)[0].strip()}
        for key in ("url", "bytes", "sha256", "release"):
            m = re.search(rf"^\s*{key}: (.+)$", block, re.M)
            e[key] = m.group(1).strip()
        entries.append(e)
    return entries


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _download(url, dest, tries=3):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research reproduction)"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                dest.write_bytes(r.read())
            return
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def fetch(verbose=True):
    """Download missing files and refuse any hash mismatch, except the live file that the library replaces monthly
    (its hash is printed so it can be recorded)."""
    live = {}
    for e in manifest():
        dest = CASE / e["path"]
        if not dest.exists():
            _download(e["url"], dest)
        h = sha256(dest)
        is_live = "/live/" in e["path"]
        if is_live:
            live[e["path"]] = h
        elif h != e["sha256"]:
            raise RuntimeError(f"sha256 mismatch for {e['path']}: {h} (front matter {e['sha256']})")
        if verbose:
            tag = "live, hash recorded" if is_live and h != e["sha256"] else "ok"
            print(f"{e['path']:58s} {dest.stat().st_size:>9,d} B  {h}  {tag}")
    return live


def _read_ff_block(path, header_start):
    """Rows of the block whose header line starts with `header_start`, up to the first blank line."""
    with zipfile.ZipFile(CASE / path) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    i = next(j for j, ln in enumerate(lines) if ln.replace(" ", "").startswith(header_start))
    body = []
    for ln in lines[i + 1:]:
        if not ln.strip():
            break
        body.append(ln)
    cols = ["date"] + [c.strip() for c in lines[i].split(",")[1:]]
    df = pd.read_csv(io.StringIO("\n".join(body)), header=None, names=cols, skipinitialspace=True)
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.set_index("date")


def load_market(path=MARKET, saturdays="keep"):
    """Daily market losses x = -100 ln(1 + r/100) with r = Mkt-RF + RF in percent.

    saturdays="compound" folds each Saturday return into the next trading day (ablation 7)."""
    df = _read_ff_block(path, ",Mkt-RF,SMB,HML,RF")
    r = (df["Mkt-RF"] + df["RF"]) / 100.0
    if saturdays == "compound":
        g = np.log1p(r)
        sat = r.index.day_of_week == 5
        carry = pd.Series(np.where(sat, g, 0.0), index=r.index).shift(1, fill_value=0.0)
        g = (g + carry)[~sat]
        r = np.expm1(g)
    return (-100.0 * np.log1p(r)).rename("loss")


def load_industries():
    """Losses of the 10 value-weighted industry portfolios (first block of the file)."""
    df = _read_ff_block(INDUSTRIES, ",NoDur,Durbl")
    df.columns = [c.strip() for c in df.columns]
    if (df <= -99.99).any().any():
        raise ValueError("missing-value codes in the industry file")
    return -100.0 * np.log1p(df / 100.0)


def load_fx(code, sign=None):
    """Daily losses of a holder of the foreign currency from an H.10 rate, from the date it floated.

    Per-dollar quotes lose when the rate rises (x = +100 ln P_t/P_{t-1}); dollars-per-unit quotes (DEXUSUK, DEXUSAL)
    lose when it falls. `sign` overrides the direction (ablation 7: a holder of dollars)."""
    df = pd.read_csv(CASE / f"data/{code}_1971-01-04_2024-12-31.csv", parse_dates=["observation_date"])
    p = pd.to_numeric(df[code], errors="coerce")
    p.index = df["observation_date"]
    p = p.dropna()
    p = p[p.index >= FLOAT_START[code]]
    if sign is None:
        sign = -1.0 if code.startswith("DEXUS") else 1.0
    return (sign * 100.0 * np.log(p / p.shift(1))).dropna().rename("loss")


def cleaning_log():
    m = load_market()
    s = load_fx("DEXUSUK")
    raw = pd.read_csv(CASE / "data/DEXUSUK_1971-01-04_2024-12-31.csv")
    val = pd.to_numeric(raw["DEXUSUK"], errors="coerce")
    empty = int(val.isna().sum())
    before = int((val.notna() & (pd.to_datetime(raw["observation_date"]) < FLOAT_START["DEXUSUK"])).sum())
    return {
        "market": {"rows": int(m.size), "first": str(m.index[0].date()), "last": str(m.index[-1].date()),
                   "saturdays": int((m.index.day_of_week == 5).sum())},
        "sterling": {"rows_read": int(len(raw)), "empty_dropped": empty, "rows_before_float_dropped": before,
                     "returns": int(s.size), "first": str(s.index[0].date()), "last": str(s.index[-1].date())},
    }


if __name__ == "__main__":
    fetch()
    for k, v in cleaning_log().items():
        print(k, v)
