"""Abrams-law models and shared helpers."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

FEATS = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age"]


def load():
    df = pd.read_csv("data/concrete.csv")
    df["mix"] = df[FEATS[:-1]].round(3).astype(str).agg("|".join, axis=1)
    df["gid"] = df.groupby("mix").ngroup()
    return df


class Abrams:
    """f = A * exp(-B * w/binder) * g(age) [* exp(gamma*SP/binder)].
    binder: 'c' (cement only) or 'eff' (c + ks*slag + kf*flyash).
    age: 'hyper' t/(tau+t) or 'power' t**k.  sp: add superplasticizer term."""

    def __init__(self, binder="c", age="hyper", sp=False):
        self.binder, self.age, self.sp = binder, age, sp

    def _unpack(self, p):
        A, B, a = p[0], p[1], p[2]
        i = 3
        ks = kf = 0.0
        if self.binder == "eff":
            ks, kf = p[3], p[4]; i = 5
        gam = p[i] if self.sp else 0.0
        return A, B, a, ks, kf, gam

    def _f(self, p, X):
        A, B, a, ks, kf, gam = self._unpack(p)
        bind = X.cement.values + ks * X.slag.values + kf * X.flyash.values
        t = X.age.values
        g = t / (a + t) if self.age == "hyper" else t ** a
        out = A * np.exp(-B * X.water.values / bind) * g
        if self.sp:
            out = out * np.exp(gam * X.sp.values / bind * 100)
        return out

    def fit(self, X, y):
        x0 = [60.0, 1.5, 10.0 if self.age == "hyper" else 0.2]
        lo = [1.0, 0.0, 0.01 if self.age == "hyper" else 0.0]
        hi = [1e4, 10.0, 1e3 if self.age == "hyper" else 1.0]
        if self.binder == "eff":
            x0 += [0.5, 0.5]; lo += [0.0, 0.0]; hi += [3.0, 3.0]
        if self.sp:
            x0 += [0.0]; lo += [-5.0]; hi += [5.0]
        if self.age == "hyper":  # A absorbs scale; start A larger
            x0[0] = 150.0
        r = least_squares(lambda p: self._f(p, X) - y, x0, bounds=(lo, hi), x_scale="jac")
        self.p_ = r.x
        return self

    def predict(self, X):
        return self._f(self.p_, X)

    @property
    def n_params(self):
        return len(self.p_)
