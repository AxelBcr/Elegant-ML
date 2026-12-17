"""Every closed-form arm of the comparison on one split: Brown's pooled rules, the grouped rules and the
Fay-Herriot rule (a C8 candidate)."""

import numpy as np

from . import estimators as est

POOLED = ("naive", "mean", "wmean", "ebmm", "ebml", "npeb", "hb", "js")
GROUPED = ("gmean", "gwmean", "ebmm_g", "ebml_g", "npeb_g", "hb_g", "js_g")
OTHER = ("fh",)
SEVEN = ("naive", "mean", "ebmm", "ebml", "npeb", "hb", "js")  # Brown's Table 2 rows


def _group_const(v, g):
    out = np.empty(len(g))
    for k in np.unique(g):
        out[g == k] = v[g == k].mean()
    return out


def fh_design(sp):
    return np.column_stack([np.ones(len(sp)), sp.pitcher.astype(float), np.log(sp.N1)])


def predict(sp, names=POOLED + GROUPED + OTHER, X=None, s2=None):
    """Predictions on the arcsine scale for every batter of S1, the batting-average overrides Brown uses for the naive
    rule and the means (p. 25), and the fitted quantities. X and s2 default to the split's first half."""
    X = sp.X1 if X is None else X
    s2 = sp.s2 if s2 is None else s2
    g = sp.pitcher
    P = len(X)
    pr, rp, par = {}, {}, {}
    for n in names:
        if n == "naive":
            pr[n] = X.copy()
            rp[n] = sp.R1
        elif n == "mean":
            pr[n] = np.full(P, X.mean())
            rp[n] = np.full(P, sp.R1.mean())
        elif n == "wmean":
            pr[n] = np.full(P, est.wmean(X, s2))
        elif n == "ebmm":
            pr[n], mu, t2 = est.eb_mm(X, s2)
            par[n] = {"mu": mu, "tau2": t2}
        elif n == "ebmm1":
            pr[n], mu, t2 = est.eb_mm(X, s2, one_step=True)
            par[n] = {"mu": mu, "tau2": t2}
        elif n == "ebml":
            pr[n], mu, t2 = est.eb_ml(X, s2)
            par[n] = {"mu": mu, "tau2": t2}
        elif n == "npeb":
            pr[n] = est.npeb(X, s2)
        elif n == "hb":
            pr[n], M = est.hb(X, s2)
            par[n] = {"M": M}
        elif n == "js":
            pr[n], mu, B = est.js(X, s2)
            par[n] = {"mu": mu, "B": B}
        elif n == "gmean":
            pr[n] = _group_const(X, g)
            rp[n] = _group_const(sp.R1, g)
        elif n == "gwmean":
            pr[n] = est.grouped(lambda x, s: np.full(len(x), est.wmean(x, s)), X, s2, g)
        elif n == "ebmm_g":
            pr[n] = est.grouped(est.eb_mm, X, s2, g)
        elif n == "ebml_g":
            pr[n] = est.grouped(est.eb_ml, X, s2, g)
        elif n == "npeb_g":
            pr[n] = est.grouped(est.npeb, X, s2, g)
        elif n == "hb_g":
            pr[n] = est.grouped(est.hb, X, s2, g)
        elif n == "js_g":
            d = np.empty(P)
            par[n] = {}
            for k, label in ((False, "nonpitchers"), (True, "pitchers")):
                m = g == k
                d[m], mu, B = est.js(X[m], s2[m])
                par[n][label] = {"mu": mu, "B": B}
            pr[n] = d
        elif n == "fh":
            pr[n], t2 = est.fay_herriot(X, s2, fh_design(sp))
            par[n] = {"tau2": t2}
        else:
            raise KeyError(n)
    return pr, rp, par
