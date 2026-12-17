"""Checks for the verified scorecard: Brown's Section 7 binomial tests, Bock's sufficient condition, SURE of the
James-Stein rules (THEORY) and the coverage of predictive intervals (UNC)."""

import numpy as np
from scipy import stats

from . import estimators as est
from .data import BINS
from .transform import arcsine


def bh_discoveries(p: np.ndarray, q: float = 0.05) -> int:
    """Benjamini-Hochberg: the largest i with P_(i) <= q i / m."""
    p = np.sort(p)
    ok = np.nonzero(p <= q * np.arange(1, len(p) + 1) / len(p))[0]
    return int(ok[-1] + 1) if len(ok) else 0


def binomial_tests(df, season: int) -> dict:
    """Brown Section 7: two-halves Z (eq. 7.1, batters with at least 12 at-bats in both halves) with the
    Kolmogorov-Smirnov test and BH; the monthly chi-square (eq. 7.2, months with at least 12 at-bats) with BH on the
    one-sided P_i = 1 - U_i and the family-wise P* = 1 - max(U)^P."""
    d = df[df["season"] == season]
    ab = d[[f"AB{b}" for b in BINS]].to_numpy()
    h = d[[f"H{b}" for b in BINS]].to_numpy()
    n1, n2 = ab[:, :3].sum(1), ab[:, 3:].sum(1)
    h1, h2 = h[:, :3].sum(1), h[:, 3:].sum(1)
    m = (n1 >= 12) & (n2 >= 12)
    z = (arcsine(h1[m], n1[m]) - arcsine(h2[m], n2[m])) / np.sqrt(1 / (4 * n1[m]) + 1 / (4 * n2[m]))
    p_two = 2 * stats.norm.sf(np.abs(z))
    q = ab >= 12
    keep = q.sum(1) >= 2
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(q, arcsine(h, np.maximum(ab, 1)), 0.0)
    w = np.where(q, ab, 0)
    xhat = (w * x).sum(1) / np.maximum(w.sum(1), 1)
    z2 = (4 * w * (x - xhat[:, None]) ** 2).sum(1)[keep]
    u = stats.chi2.cdf(z2, q.sum(1)[keep] - 1)
    return {"halves_n": int(m.sum()), "halves_z_mean": float(z.mean()), "halves_z_sd": float(z.std(ddof=1)),
            "halves_ks_p": float(stats.kstest(z, "norm").pvalue), "halves_bh_discoveries": bh_discoveries(p_two),
            "monthly_n": int(keep.sum()), "monthly_pitchers": int(d["pitcher"].to_numpy()[keep].sum()),
            "monthly_bh_discoveries": bh_discoveries(1 - u), "monthly_familywise_p": float(1 - u.max() ** len(u))}


def bock(s2) -> dict:
    """Bock (1975) sufficient condition for minimaxity under unweighted loss: P - 3 <= 2 (sum s2 / max s2 - 2)."""
    return {"constant": len(s2) - 3, "bound": float(2 * (s2.sum() / s2.max() - 2)),
            "holds": bool(len(s2) - 3 <= 2 * (s2.sum() / s2.max() - 2))}


def sure(sp) -> dict:
    """SURE of pooled James-Stein and of JS-G against the MLE's risk sum s2 over S1."""
    g = sp.pitcher
    js_g = sum(est.sure_js(sp.X1[g == k], sp.s2[g == k]) for k in (False, True))
    return {"mle": float(sp.s2.sum()), "js": est.sure_js(sp.X1, sp.s2), "js_g": float(js_g)}


def mc_risk(sp, draws: int, seed: int) -> dict:
    """Monte Carlo unweighted risk sum (delta_i - theta_i)^2 over S1 of JS-G and pooled James-Stein against the MLE
    X1, at the season's N1. theta comes from the two-group prior N(mu_g, tau2_g) of EB(MM) fitted within each pitcher
    group; X1 comes from binomial hits through the transformation ("binomial") or from N(theta, 1 / (4 N1))
    ("normal")."""
    rng = np.random.default_rng(seed)
    g = sp.pitcher
    mu, sd = np.empty(len(sp)), np.empty(len(sp))
    for k in (False, True):
        m = g == k
        _, mu[m], t2 = est.eb_mm(sp.X1[m], sp.s2[m])
        sd[m] = np.sqrt(t2)
    out = {}
    for noise in ("binomial", "normal"):
        loss = np.empty((draws, 3))
        for r in range(draws):
            th = np.clip(mu + sd * rng.standard_normal(len(sp)), 0.0, np.pi / 2)
            if noise == "binomial":
                x = arcsine(rng.binomial(sp.N1, np.sin(th) ** 2), sp.N1)
            else:
                x = th + np.sqrt(sp.s2) * rng.standard_normal(len(sp))
            dg = np.empty(len(sp))
            for k in (False, True):
                m = g == k
                dg[m] = est.js(x[m], sp.s2[m])[0]
            loss[r] = [np.sum((x - th) ** 2), np.sum((dg - th) ** 2), np.sum((est.js(x, sp.s2)[0] - th) ** 2)]
        mle = float(loss[:, 0].mean())
        out[noise] = {"mle": mle}
        for j, rule in ((1, "js_g"), (2, "js")):
            gain = loss[:, 0] - loss[:, j]
            out[noise][rule] = {"risk": float(loss[:, j].mean()), "ratio": float(loss[:, j].mean()) / mle,
                                "gain_mean": float(gain.mean()), "gain_se": float(gain.std(ddof=1) / np.sqrt(draws)),
                                "share_draws_losing": float(np.mean(gain < 0))}
    return out


def coverage(sp, centre, var_post, levels=(0.8, 0.9)) -> dict:
    """Coverage on V of delta +- z sqrt(v + 1 / (4 N2)) for X2."""
    out = {}
    for lv in levels:
        z = stats.norm.ppf(0.5 + lv / 2)
        half = z * np.sqrt(var_post + 1 / (4 * np.maximum(sp.N2, 1)))
        out[f"{lv:.2f}"] = float(np.mean(np.abs(sp.X2 - centre)[sp.V] <= half[sp.V]))
    return out


def rule_intervals(sp) -> dict:
    """Coverage of EB(MM), pooled James-Stein and JS-G intervals (README > Checks > UNC)."""
    out = {}
    d, mu, t2 = est.eb_mm(sp.X1, sp.s2)
    out["ebmm"] = coverage(sp, d, t2 * sp.s2 / (t2 + sp.s2))
    d, mu, B = est.js(sp.X1, sp.s2)
    out["js"] = coverage(sp, d, max(0.0, 1 - B) * sp.s2)
    d, v = np.empty(len(sp)), np.empty(len(sp))
    for k in (False, True):
        m = sp.pitcher == k
        d[m], _, B = est.js(sp.X1[m], sp.s2[m])
        v[m] = max(0.0, 1 - B) * sp.s2[m]
    out["js_g"] = coverage(sp, d, v)
    return out
