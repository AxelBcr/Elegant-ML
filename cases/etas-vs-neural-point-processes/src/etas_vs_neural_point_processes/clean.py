"""Evaluation units, catalog cleaning and event sets.

Cleaning steps (each logged with counts): keep events inside or on the region polygon (shapely ``intersects``, as in
etas), round magnitudes to 0.1 half up, keep magnitudes at least Mc, sort by time.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from etas.inversion import polygon_surface, round_half_up
from shapely.geometry import Polygon

from .fetch import CASE, DATA

DELTA_M = 0.1


@dataclass(frozen=True)
class Unit:
    key: str
    catalog: str
    shape: str
    mc: float
    auxiliary_start: str
    timewindow_start: str
    timewindow_end: str
    testwindow_end: str
    validation_start: str  # end of the Smooth/Separable/Hawkes-Gauss validation fit
    csep_cell: float
    source_dir: str | None


UNITS = {
    "SanJac_10": Unit("SanJac_10", "SanJac_catalog.csv", "SanJac_shape.npy", 1.0, "2008-01-01", "2009-01-01",
                      "2016-01-01", "2018-01-01", "2014-01-01", 0.01, "SanJac_10"),
    "SCEDC_30": Unit("SCEDC_30", "SCEDC_catalog.csv", "SCEDC_shape.npy", 3.0, "1981-01-01", "1985-01-01",
                     "2014-01-01", "2020-01-01", "2005-01-01", 0.05, "SCEDC_30"),
    "WHITE_06": Unit("WHITE_06", "WHITE_catalog.csv", "WHITE_shape.npy", 0.6, "2008-01-01", "2009-01-01",
                     "2017-01-01", "2021-01-01", "2014-01-01", 0.01, None),
}


def shape_coords(unit):
    """Region vertices as (lat, lon), the etas convention."""
    return np.load(DATA / UNITS[unit].shape)


def region_polygon(unit):
    return Polygon(shape_coords(unit))


def region_area(unit):
    """Area of R in km² as etas computes it (Albers equal-area)."""
    return polygon_surface(region_polygon(unit))


def region_bounds(unit):
    """(lat_min, lat_max, lon_min, lon_max) of the rectangular region."""
    c = shape_coords(unit)
    return c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max()


def load_raw(unit):
    """The EarthquakeNPP catalog file, times as naive UTC datetimes."""
    df = pd.read_csv(DATA / UNITS[unit].catalog).rename(columns={"id": "index"})
    df["time_str"] = df["time"]
    df["time"] = pd.to_datetime(df["time"], format="ISO8601")
    return df


def round_int(m):
    """Half-up rounding to 0.1 with integer arithmetic on hundredths (magnitudes carry at most two decimals)."""
    hundredths = np.rint(np.asarray(m, dtype=float) * 100).astype(np.int64)
    return ((hundredths + 5) // 10) / 10.0


def round_etas(m):
    """The package's floating-point rounding, ``round_half_up(m / 0.1) * 0.1``."""
    return round_half_up(np.asarray(m, dtype=float) / DELTA_M) * DELTA_M


def inside_region(df, unit):
    poly = region_polygon(unit)
    pts = shapely.points(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    return shapely.intersects(pts, poly)


def event_set(unit, rounding="etas", mc=None, log=None):
    """Events inside or on R, magnitudes rounded to 0.1, at least Mc, between the auxiliary start and the end of
    the test window, sorted by time. Adds ``window`` (auxiliary, training, test) and ``day`` (UTC day index from
    the test start, test events only)."""
    u = UNITS[unit]
    mc = u.mc if mc is None else mc
    df = load_raw(unit)
    n0 = len(df)
    inside = inside_region(df, unit)
    dropped = df.loc[~inside, ["time", "magnitude"]]
    df = df[inside].copy()
    df["magnitude_raw"] = df["magnitude"]
    df["magnitude"] = round_int(df["magnitude"]) if rounding == "int" else round_etas(df["magnitude"])
    df = df[df["magnitude"] >= mc - 1e-9]
    df = df[(df["time"] >= u.auxiliary_start) & (df["time"] < u.testwindow_end)]
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    df["window"] = np.where(df["time"] < u.timewindow_start, "auxiliary",
                            np.where(df["time"] < u.timewindow_end, "training", "test"))
    t0 = pd.Timestamp(u.timewindow_end)
    df["day"] = np.where(df["window"] == "test", ((df["time"] - t0) // pd.Timedelta(days=1)).astype(int), -1)
    if log is not None:
        log[f"{unit}_{rounding}"] = {
            "file_events": int(n0),
            "outside_region": [f"{t:%Y-%m-%d} M{m}" for t, m in zip(dropped["time"], dropped["magnitude"])],
            "kept": int(len(df)),
            **{w: int((df["window"] == w).sum()) for w in ("auxiliary", "training", "test")},
        }
    return df


def test_days(unit):
    u = UNITS[unit]
    return int((pd.Timestamp(u.testwindow_end) - pd.Timestamp(u.timewindow_end)) / pd.Timedelta(days=1))


def write_scedc_clean(path=None):
    """``SCEDC_30_clean.csv`` for the NPP common-set runs: source columns, rows inside or on R, magnitudes rounded
    half up by integer arithmetic and written with one decimal."""
    path = Path(path or DATA / "npp_push" / "SCEDC_30_clean.csv")
    df = load_raw("SCEDC_30")
    df = df[inside_region(df, "SCEDC_30")].copy()
    df["magnitude"] = round_int(df["magnitude"])
    out = df[["index", "time_str", "longitude", "latitude", "magnitude", "x", "y"]].rename(columns={"time_str": "time"})
    out["magnitude"] = out["magnitude"].map(lambda v: f"{v:.1f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, lineterminator="\n")
    return path


def source_config(unit):
    return json.loads((DATA / "source_etas" / "config" / f"{unit}.json").read_text())


def source_parameters(unit):
    return json.loads((DATA / "source_etas" / unit / "parameters_0.json").read_text())


def source_scores(unit):
    return json.loads((DATA / "source_etas" / unit / "ll_scores.json").read_text())


def source_augmented(unit):
    return pd.read_csv(DATA / "source_etas" / unit / "augmented_catalog.csv", parse_dates=["time"])


RESULTS = CASE / "results"
SCORES = DATA / "scores"
