"""Abrams-law models fitted by bounded nonlinear least squares (MPa scale) and data loading."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

COLS = ["cement", "slag", "ash", "water", "sp", "coarse", "fine", "age", "strength"]


def load(path="data/raw/Concrete_Data.xls"):
    d = pd.read_excel(path, engine="xlrd")
    d.columns = COLS
    d["group"] = d.groupby(COLS[:7], sort=False).ngroup()  # same recipe, any age
    return d


class Abrams:
    """kind: 'A0' f=A exp(-b wc) age^k ; 'A1' f=A exp(-b wc) age/(age+tau) ;
    'A2' f=A exp(-b w/(c+ks slag+kf ash)+d sp) age^k."""

    def __init__(self, kind="A0"):
        self.kind = kind

    @staticmethod
    def _a(X):  # X: DataFrame
        return {c: X[c].to_numpy(float) for c in COLS[:8]}

    def _f(self, th, a):
        k = self.kind
        if k == "A0":
            return np.exp(th[0] - th[1] * a["water"] / a["cement"]) * a["age"] ** th[2]
        if k == "A1":
            return np.exp(th[0] - th[1] * a["water"] / a["cement"]) * a["age"] / (a["age"] + th[2])
        B = a["cement"] + th[2] * a["slag"] + th[3] * a["ash"]
        return np.exp(th[0] - th[1] * a["water"] / B + th[4] * a["sp"] / 100) * a["age"] ** th[5]

    def fit(self, X, y):
        a, y = self._a(X), np.asarray(y, float)
        wc = a["water"] / a["cement"]
        # log-linear OLS start: log y = a0 - b wc + k log age
        Z = np.c_[np.ones(len(y)), -wc, np.log(a["age"])]
        c0 = np.linalg.lstsq(Z, np.log(y), rcond=None)[0]
        if self.kind == "A0":
            starts = [c0, c0 + [0.3, 0.5, 0.0]]
            lo, hi = [-5, 0, 0], [10, 10, 1]
        elif self.kind == "A1":
            starts = [[c0[0] + 1, c0[1], t] for t in (3.0, 10.0)]
            lo, hi = [-5, 0, 0.01], [10, 10, 200]
        else:
            starts = [[c0[0], c0[1], ks, kf, 0.0, c0[2]] for ks, kf in ((0.5, 0.3), (1.0, 0.0))]
            lo, hi = [-5, 0, 0, 0, -5, 0], [10, 10, 3, 3, 5, 1]
        best = None
        for s in starts:
            s = np.clip(s, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            r = least_squares(lambda th: self._f(th, a) - y, s, bounds=(lo, hi), x_scale="jac")
            if best is None or r.cost < best.cost:
                best = r
        self.theta_ = best.x
        return self

    def predict(self, X):
        return self._f(self.theta_, self._a(X))

    @property
    def n_params(self):
        return {"A0": 3, "A1": 3, "A2": 6}[self.kind]


class OLS:
    """OLS on the 7 mix components + log age (8 params)."""

    def fit(self, X, y):
        self.c_ = np.linalg.lstsq(self._z(X), np.asarray(y, float), rcond=None)[0]
        return self

    @staticmethod
    def _z(X):
        return np.c_[np.ones(len(X)), X[COLS[:7]].to_numpy(float), np.log(X["age"].to_numpy(float))]

    def predict(self, X):
        return self._z(X) @ self.c_


class MeanModel:
    def fit(self, X, y):
        self.m_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m_)
