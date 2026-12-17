"""Brown's noise-corrected validation criteria (eqs. 3.4 to 3.6 and 5.1), each normalised by the naive rule."""

import numpy as np


def tse(sp, d, m):
    """TSE-hat on the arcsine scale over the batters in mask m."""
    return float(np.sum((sp.X2[m] - d[m]) ** 2) - np.sum(1.0 / (4.0 * sp.N2[m])))


def tse_r(sp, rt, m):
    """TSE-hat_R on the batting-average scale (eq. 3.6)."""
    return float(np.sum((sp.R2[m] - rt[m]) ** 2) - np.sum(sp.R2[m] * (1 - sp.R2[m]) / sp.N2[m]))


def twse(sp, d, m):
    """TWSE-hat, weighted by first-half at-bats (eq. 5.1)."""
    return float(np.sum(sp.N1[m] * (sp.X2[m] - d[m]) ** 2) - np.sum(sp.N1[m] / (4.0 * sp.N2[m])))


def table(sp, preds: dict, rpreds: dict, m) -> dict:
    """{rule: {tse, tse_r, twse}} normalised by the naive rule over the same batters (mask m)."""
    base = {"tse": tse(sp, sp.X1, m), "tse_r": tse_r(sp, sp.R1, m), "twse": twse(sp, sp.X1, m)}
    out = {}
    for name, d in preds.items():
        rt = rpreds.get(name, np.sin(d) ** 2)
        out[name] = {"tse": tse(sp, d, m) / base["tse"], "tse_r": tse_r(sp, rt, m) / base["tse_r"],
                     "twse": twse(sp, d, m) / base["twse"]}
    return out
