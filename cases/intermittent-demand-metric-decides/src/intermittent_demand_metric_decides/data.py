"""Parse the .tsf files, check them, and build the masks and per-part quantities the experiments use.

Months are numbered 1 (January 1998) to 51 (March 2002); column m-1 of an array holds month m.
"""

from dataclasses import dataclass

import numpy as np

from .fetch import DATA

ZEROS = "car_parts_dataset_without_missing_values.tsf"
MISSING = "car_parts_dataset_with_missing_values.tsf"
T = 51


def parse_tsf(path) -> tuple[list[str], np.ndarray]:
    """Series names and an (n, length) float array; '?' becomes NaN."""
    names, rows, in_data = [], [], False
    for line in open(path, encoding="latin-1"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("@data"):
            in_data = True
            continue
        if in_data:
            name, start, values = line.split(":", 2)
            assert start.startswith("1998-01-01"), start
            names.append(name)
            rows.append([np.nan if v == "?" else float(v) for v in values.split(",")])
    return names, np.array(rows)


@dataclass
class CarParts:
    y: np.ndarray          # (2674, 51) demand, imputed months as 0 (the source's input)
    observed: np.ndarray   # (2674, 51) True where the with-missing file has a value
    complete: np.ndarray   # (2674,) every month observed

    @property
    def n(self) -> int:
        return self.y.shape[0]


def load(log=print) -> CarParts:
    names_z, z = parse_tsf(DATA / ZEROS)
    names_m, m = parse_tsf(DATA / MISSING)
    assert names_z == names_m == [f"T{k}" for k in range(1, 2675)], "series names or order differ"
    assert z.shape == m.shape == (2674, T), (z.shape, m.shape)
    observed = ~np.isnan(m)
    assert np.array_equal(z[observed], m[observed]), "files differ where a value exists"
    assert (z[~observed] == 0).all(), "the zeros file holds a non-zero value at a missing cell"
    assert (z == np.round(z)).all() and z.min() >= 0, "values are not non-negative integers"
    complete = observed.all(axis=1)
    log(f"data: {z.shape[0]} series x {T} months; {int((~observed).sum())} missing cells in "
        f"{int((~complete).sum())} series (imputed as 0); {int(complete.sum())} complete series; "
        f"values 0 to {int(z.max())}; share of zeros {np.mean(z == 0):.3f}")
    return CarParts(y=z, observed=observed, complete=complete)


def lag1_scales(y: np.ndarray, last: int = 27) -> tuple[np.ndarray, np.ndarray]:
    """M5 scales over months f_i+1..last (f_i first positive month): mean |diff| and mean diff^2; NaN if undefined."""
    s1 = np.full(y.shape[0], np.nan)
    s2 = np.full(y.shape[0], np.nan)
    for i, row in enumerate(y[:, :last]):
        pos = np.flatnonzero(row > 0)
        if pos.size and pos[0] < last - 1:
            d = np.diff(row[pos[0]:])
            s1[i], s2[i] = np.abs(d).mean(), (d ** 2).mean()
    return s1, s2


def sbc_class(y: np.ndarray, last: int = 27) -> np.ndarray:
    """Syntetos-Boylan-Croston class over months 1..last: smooth, erratic, intermittent, lumpy, or unclassified."""
    out = np.empty(y.shape[0], dtype=object)
    for i, row in enumerate(y[:, :last]):
        sizes = row[row > 0]
        if sizes.size < 2:
            out[i] = "unclassified"
            continue
        adi = last / sizes.size
        cv2 = (sizes.std() / sizes.mean()) ** 2
        out[i] = ("lumpy" if cv2 >= 0.49 else "intermittent") if adi >= 1.32 else ("erratic" if cv2 >= 0.49 else "smooth")
    return out


def snyder_subset(y: np.ndarray, complete: np.ndarray) -> np.ndarray:
    """Snyder, Ord and Beaumont's rule: ten or more positive months, some demand in the first 15 and the last 15."""
    pos = y > 0
    return complete & (pos.sum(1) >= 10) & pos[:, :15].any(1) & pos[:, -15:].any(1)
