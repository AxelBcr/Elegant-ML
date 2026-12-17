"""Parse the Fama-French zip files and assemble the datasets of RFS Table 2 as monthly excess returns (decimal)."""

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parents[2]
DATA = CASE / "data"
ROW = re.compile(r"^\s*(\d{6})\s*,?\s*(.*)$")

FILES = {
    "V2005": {"ind": "v2005/10_Industry_Portfolios_old.zip", "p25": "v2005/25_Portfolios_5x5_.zip",
              "ff": "v2005/F-F_Research_Data_Factors_TXT.zip", "mom": "v2005/F-F_Momentum_Factor.zip"},
    "V2005-alt": {"ind": "v2005/10_Industry_Portfolios.zip", "p25": "v2005/25_Portfolios_5x5_.zip",
                  "ff": "v2005/F-F_Research_Data_Factors_TXT.zip", "mom": "v2005/F-F_Momentum_Factor.zip"},
    "V2024": {"ind": "v2024/10_Industry_Portfolios_CSV.zip", "p25": "v2024/25_Portfolios_5x5_CSV.zip",
              "ff": "v2024/F-F_Research_Data_Factors_CSV.zip", "mom": "v2024/F-F_Momentum_Factor_CSV.zip",
              "ind48": "v2024/48_Industry_Portfolios_CSV.zip"},
    "live": {"ind": "live/10_Industry_Portfolios_CSV.zip", "p25": "live/25_Portfolios_5x5_CSV.zip",
             "ff": "live/F-F_Research_Data_Factors_CSV.zip", "mom": "live/F-F_Momentum_Factor_CSV.zip"},
}
DATASETS = ["Industry", "MKT/SMB/HML", "FF-1-factor", "FF-3-factor", "FF-4-factor"]
PAPER = (196307, 200411)


@dataclass
class Dataset:
    name: str
    dates: np.ndarray  # yyyymm, int
    R: np.ndarray  # T x N monthly excess returns, decimal
    rf: np.ndarray  # T, decimal
    names: list[str]
    mkt: int  # column of Mkt-RF, the value-weighted arm


def read_block(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """First monthly block of a library file: (yyyymm, values in percent with NaN for missing, CRSP release)."""
    with zipfile.ZipFile(path) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    release = re.search(r"(\d{6}) CRSP database", text[:400]).group(1)
    start = next((i for i, s in enumerate(lines) if "Average Value Weighted Returns -- Monthly" in s), 0)
    dates, rows = [], []
    for s in lines[start:]:
        m = ROW.match(s)
        if m is None:
            if rows:
                break
            continue
        dates.append(int(m.group(1)))
        rows.append([float(v) for v in re.split(r"[,\s]+", m.group(2).strip()) if v])
    vals = np.array(rows)
    vals[(vals <= -99.99 + 1e-9) & (vals >= -999 - 1e-9)] = np.nan
    return np.array(dates), vals, release


def _select(dates: np.ndarray, vals: np.ndarray, start: int, end: int) -> np.ndarray:
    sel = (dates >= start) & (dates <= end)
    return vals[sel]


def release(vintage: str) -> dict:
    return {k: read_block(DATA / v)[2] for k, v in FILES[vintage].items()}


def load(vintage: str, name: str, start: int = PAPER[0], end: int = PAPER[1]) -> Dataset:
    """One dataset of RFS Table 2 (or Ind48 for ablation 4) on months start..end (yyyymm, inclusive)."""
    f = FILES[vintage]
    fd, fv, _ = read_block(DATA / f["ff"])
    end = min(end, fd.max())
    sel = (fd >= start) & (fd <= end)
    dates = fd[sel]
    ff = fv[sel] / 100
    mkt, smb, hml, rf = ff.T

    def block(key: str) -> np.ndarray:
        d, v, _ = read_block(DATA / f[key])
        out = _select(d, v, start, end) / 100
        assert np.array_equal(d[(d >= start) & (d <= end)], dates), f"{key}: months differ from the factor file"
        return out

    if name == "Industry":
        cols, names, m = [block("ind") - rf[:, None], mkt[:, None]], [f"ind{i}" for i in range(10)] + ["Mkt-RF"], 10
    elif name == "MKT/SMB/HML":
        cols, names, m = [ff[:, :3]], ["Mkt-RF", "SMB", "HML"], 0
    elif name.startswith("FF-"):
        p20 = block("p25")[:, :20] - rf[:, None]  # size-major order: columns 21-25 are the largest size quintile
        extra = {"FF-1-factor": [mkt], "FF-3-factor": [mkt, smb, hml],
                 "FF-4-factor": [mkt, smb, hml, block("mom")[:, 0]]}[name]
        cols = [p20, np.column_stack(extra)]
        names = [f"p{i}" for i in range(20)] + ["Mkt-RF", "SMB", "HML", "UMD"][: len(extra)]
        m = 20
    elif name == "Ind48":
        cols, names, m = [block("ind48") - rf[:, None], mkt[:, None]], [f"ind{i}" for i in range(48)] + ["Mkt-RF"], 48
    else:
        raise ValueError(name)
    R = np.column_stack(cols)
    if np.isnan(R).any():
        raise ValueError(f"{vintage} {name}: {int(np.isnan(R).sum())} missing values in {start}-{end}")
    return Dataset(name, dates, R, rf, names, m)
