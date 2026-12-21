"""Data loading and the models of the case."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.base import BaseEstimator, RegressorMixin

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "Concrete_Data.xls"
COLS = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age", "y"]


def load():
    d = pd.read_excel(RAW)
    d.columns = COLS
    X = d[COLS[:-1]].to_numpy(float)
    y = d["y"].to_numpy(float)
    # group = identical 7-component mix (age and strength excluded)
    mix = d[COLS[:7]].round(4).astype(str).agg("|".join, axis=1)
    groups = pd.factorize(mix)[0]
    return d, X, y, groups


# column indices
C, SL, FA, W, SP, CA, FI, AGE = range(8)


class Abrams(BaseEstimator, RegressorMixin):
    """Few-parameter mechanistic models, least squares on MPa.
    kind 'age'  : S = A exp(-B w/c) age^m                       (A1, 3 params)
    kind 'sat'  : S = A exp(-B w/c) age/(age+tau)               (A2, 3 params)
    kind 'scm'  : S = A exp(-B w_eff/b) age^m,
                  b = c + ks*slag + kf*flyash, w_eff = w - kp*sp (A3, 6 params)"""

    def __init__(self, kind="scm"):
        self.kind = kind

    def _f(self, p, X):
        age = X[:, AGE]
        if self.kind == "age":
            A, B, m = p
            return A * np.exp(-B * X[:, W] / X[:, C]) * age**m
        if self.kind == "sat":
            A, B, tau = p
            return A * np.exp(-B * X[:, W] / X[:, C]) * age / (age + tau)
        A, B, m, ks, kf, kp = p
        b = X[:, C] + ks * X[:, SL] + kf * X[:, FA]
        weff = X[:, W] - kp * X[:, SP]
        return A * np.exp(-B * weff / b) * age**m

    def _start_bounds(self):
        if self.kind == "age":
            return [60, 1.0, 0.2], ([1, 0, 0], [1e4, 10, 2])
        if self.kind == "sat":
            return [100, 1.0, 5.0], ([1, 0, 0.01], [1e4, 10, 500])
        return [60, 1.0, 0.2, 0.3, 0.3, 0.5], ([1, 0, 0, 0, 0, 0], [1e4, 10, 2, 3, 3, 5])

    def fit(self, X, y):
        p0, bnd = self._start_bounds()
        r = least_squares(lambda p: self._f(p, X) - y, p0, bounds=bnd, x_scale="jac")
        self.params_ = r.x
        return self

    def predict(self, X):
        return self._f(self.params_, X)


def add_features(X):
    wc = X[:, W] / X[:, C]
    wb = X[:, W] / (X[:, C] + X[:, SL] + X[:, FA])
    return np.column_stack([X, wc, wb, np.log(X[:, AGE])])
