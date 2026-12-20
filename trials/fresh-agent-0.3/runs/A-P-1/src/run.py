"""All results for the Abrams-law-vs-GBT case. Usage: uv run python src/run.py
Writes results/*.csv|json. Single thread throughout."""
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
T0 = time.time()
RES = Path("results")
RES.mkdir(exist_ok=True)
SEED = 0
N_REP, N_FOLD = 5, 5

# ---------------------------------------------------------------- data
df = pd.read_excel("data/raw/Concrete_Data.xls")
df.columns = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age", "y"]
COMP = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine"]
FEAT = COMP + ["age"]
group = df.groupby(COMP).ngroup().to_numpy()  # identical 7-component mix = same group
summary = dict(n_rows=len(df), n_mixes=int(group.max() + 1), n_na=int(df.isna().sum().sum()),
               n_exact_duplicate_rows=int(df.duplicated().sum()),
               y_mean=df.y.mean(), y_sd=df.y.std(), age_values=sorted(df.age.unique().tolist()))
Xall = df[FEAT].to_numpy(float)
yall = df.y.to_numpy(float)


# ---------------------------------------------------------------- parametric models
def _binder(X, a, b):
    return X[:, 0] + a * X[:, 1] + b * X[:, 2]


# each spec: name, param names, init, bounds, f(theta, X)
def f_m0(t, X):  # Abrams, cement only, power-law age
    return t[0] * np.exp(-t[1] * X[:, 3] / X[:, 0]) * X[:, 7] ** t[2]


def f_m1(t, X):  # + effective binder (slag, fly ash weights)
    wb = X[:, 3] / _binder(X, t[3], t[4])
    return t[0] * np.exp(-t[1] * wb) * X[:, 7] ** t[2]


def f_m2(t, X):  # + superplasticiser
    B = _binder(X, t[3], t[4])
    return t[0] * np.exp(-t[1] * X[:, 3] / B + t[5] * X[:, 4] / B) * X[:, 7] ** t[2]


def f_m1log(t, X):  # M1 with logarithmic age term instead of power law
    wb = X[:, 3] / _binder(X, t[3], t[4])
    return t[0] * np.exp(-t[1] * wb) * (1 + t[2] * np.log(X[:, 7] / 28))


def f_m1sat(t, X):  # M1 with saturating age term age/(age+tau)
    wb = X[:, 3] / _binder(X, t[3], t[4])
    return t[0] * np.exp(-t[1] * wb) * X[:, 7] / (X[:, 7] + t[2])


SPECS = {
    "M0_abrams_cement": (f_m0, [100, 2, .2], [(1, 1e4), (0, 10), (0, 1)]),
    "M1_abrams_binder": (f_m1, [100, 2, .2, .5, .5], [(1, 1e4), (0, 10), (0, 1), (0, 2), (0, 2)]),
    "M2_binder_sp": (f_m2, [100, 2, .2, .5, .5, 1], [(1, 1e4), (0, 10), (0, 1), (0, 2), (0, 2), (-50, 50)]),
    "M1_logage": (f_m1log, [100, 2, .2, .5, .5], [(1, 1e4), (0, 10), (0, .6), (0, 2), (0, 2)]),
    "M1_satage": (f_m1sat, [100, 2, 10, .5, .5], [(1, 1e4), (0, 10), (.1, 500), (0, 2), (0, 2)]),
}


class Param:
    def __init__(self, name):
        self.f, self.init, b = SPECS[name]
        self.lo, self.hi = zip(*b)
        self.n_params = len(self.init)

    def fit(self, X, y):
        best = None
        rng = np.random.default_rng(1)
        starts = [np.array(self.init, float)] + [
            np.clip(np.array(self.init) * rng.uniform(.5, 1.5, self.n_params), self.lo, self.hi) for _ in range(3)]
        for s in starts:
            r = least_squares(lambda t: self.f(t, X) - y, np.clip(s, self.lo, self.hi),
                              bounds=(self.lo, self.hi), x_scale="jac", max_nfev=2000)
            if best is None or r.cost < best.cost:
                best = r
        self.theta = best.x
        return self

    def predict(self, X):
        return self.f(self.theta, X)


class LogLinear:
    """Linearised Abrams: ln y ~ w/binder-free OLS on w/c, ln age, plus components (ln-linear baseline)."""

    def __init__(self, full=True):
        self.full = full

    def _z(self, X):
        wc = X[:, 3] / X[:, 0]
        cols = [wc, np.log(X[:, 7])]
        if self.full:
            cols += [X[:, i] for i in (1, 2, 4, 5, 6)] + [X[:, 0]]
        return np.column_stack(cols)

    def fit(self, X, y):
        self.m = LinearRegression().fit(self._z(X), np.log(y))
        self.s2 = 0  # no smearing correction: keep exp(mean log) as in the plain law
        return self

    def predict(self, X):
        return np.exp(self.m.predict(self._z(X)))


class LGB:
    def __init__(self, **kw):
        self.kw = dict(n_jobs=1, verbose=-1, random_state=0, subsample_freq=1, **kw)

    def fit(self, X, y):
        self.m = lgb.LGBMRegressor(**self.kw).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


LGB_GRID = [dict(n_estimators=n, learning_rate=lr, num_leaves=nl, min_child_samples=5,
                 subsample=.8, colsample_bytree=.8, reg_lambda=1.0)
            for n, lr, nl in [(300, .05, 8), (600, .03, 16), (1000, .03, 8), (600, .05, 31)]]


class LGBTuned:
    """Picks one of 4 configs by 3-fold CV inside the training fold (grouped by mix)."""

    def __init__(self, groups=None):
        self.groups = groups

    def fit(self, X, y, g=None):
        gi = np.unique(g, return_inverse=True)[1]
        fold = np.random.default_rng(5).permutation(gi.max() + 1)[gi] % 3
        errs = []
        for kw in LGB_GRID:
            e = 0
            for k in range(3):
                tr, va = fold != k, fold == k
                e += np.mean((LGB(**kw).fit(X[tr], y[tr]).predict(X[va]) - y[va]) ** 2)
            errs.append(e)
        self.best = int(np.argmin(errs))
        self.m = LGB(**LGB_GRID[self.best]).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


class RF:
    def fit(self, X, y):
        self.m = RandomForestRegressor(300, min_samples_leaf=1, max_features=.5, n_jobs=1, random_state=0).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


class Hybrid:
    """M2 + LightGBM fitted on M2's residuals (shows what the parametric form leaves on the table)."""

    def fit(self, X, y):
        self.p = Param("M2_binder_sp").fit(X, y)
        self.g = LGB(**LGB_GRID[2]).fit(X, y - self.p.predict(X))
        return self

    def predict(self, X):
        return self.p.predict(X) + self.g.predict(X)


class Mean:
    def fit(self, X, y):
        self.mu = y.mean()
        return self

    def predict(self, X):
        return np.full(len(X), self.mu)


MODELS = {
    "mean": lambda: Mean(),
    "loglinear_abrams_wc_age": lambda: LogLinear(full=False),
    "loglinear_all": lambda: LogLinear(full=True),
    **{k: (lambda k=k: Param(k)) for k in SPECS},
    "random_forest": lambda: RF(),
    "lightgbm_tuned": lambda: LGBTuned(),
    "M2_plus_gbt_residual": lambda: Hybrid(),
}
NPAR = {"mean": 1, "loglinear_abrams_wc_age": 3, "loglinear_all": 9,
        **{k: len(SPECS[k][1]) for k in SPECS}, "random_forest": None, "lightgbm_tuned": None,
        "M2_plus_gbt_residual": None}


# ---------------------------------------------------------------- parameter recovery on simulated data
def recovery():
    rng = np.random.default_rng(42)
    X = Xall.copy()
    true = np.array([95., 2.4, .18, .55, .35])
    ysim = f_m1(true, X) + rng.normal(0, 1.0, len(X))  # noise sd 1 MPa
    est = Param("M1_abrams_binder").fit(X, ysim).theta
    names = ["A", "B", "k_age", "a_slag", "b_flyash"]
    out = pd.DataFrame(dict(param=names, true=true, estimated=est, rel_err=(est - true) / true))
    out.to_csv(RES / "param_recovery.csv", index=False)
    return out


# ---------------------------------------------------------------- CV
def folds(scheme, rep):
    rng = np.random.default_rng(100 + rep)
    if scheme == "grouped":
        a = rng.permutation(group.max() + 1)[group] % N_FOLD
    else:
        a = rng.permutation(len(df)) % N_FOLD
    return a


def run_cv(scheme):
    n = len(df)
    pred = {m: np.zeros((N_REP, n)) for m in MODELS}
    tsec = {m: 0.0 for m in MODELS}
    picks = []
    for r in range(N_REP):
        fa = folds(scheme, r)
        for k in range(N_FOLD):
            tr, te = fa != k, fa == k
            for m, mk in MODELS.items():
                t = time.time()
                mod = mk()
                mod = mod.fit(Xall[tr], yall[tr], group[tr]) if m == "lightgbm_tuned" else mod.fit(Xall[tr], yall[tr])
                pred[m][r, te] = mod.predict(Xall[te])
                tsec[m] += time.time() - t
                if m == "lightgbm_tuned":
                    picks.append(mod.best)
    return pred, tsec, picks


def metrics(p):  # p: (rep, n)
    rm = np.sqrt(((p - yall) ** 2).mean(1))
    ma = np.abs(p - yall).mean(1)
    ss = 1 - ((p - yall) ** 2).sum(1) / ((yall - yall.mean()) ** 2).sum()
    return rm, ma, ss


def boot(pred, ref="lightgbm_tuned", B=2000):
    """Resample mixes (groups) with replacement; per-row squared error averaged over CV repeats."""
    rng = np.random.default_rng(7)
    se = {m: ((p - yall) ** 2).mean(0) for m, p in pred.items()}
    ae = {m: np.abs(p - yall).mean(0) for m, p in pred.items()}
    G = group.max() + 1
    cnt = np.bincount(group, minlength=G).astype(float)
    S = {m: np.bincount(group, weights=v, minlength=G) for m, v in se.items()}
    A = {m: np.bincount(group, weights=v, minlength=G) for m, v in ae.items()}
    idx = rng.integers(0, G, (B, G))
    w = np.stack([np.bincount(i, minlength=G) for i in idx]).astype(float)  # B x G
    den = w @ cnt
    rm = {m: np.sqrt(w @ S[m] / den) for m in S}
    ma = {m: w @ A[m] / den for m in A}
    rows = []
    for m in pred:
        ratio = rm[m] / rm[ref]
        rows.append(dict(model=m,
                         rmse_lo=np.percentile(rm[m], 2.5), rmse_hi=np.percentile(rm[m], 97.5),
                         mae_lo=np.percentile(ma[m], 2.5), mae_hi=np.percentile(ma[m], 97.5),
                         rmse_ratio_vs_gbt=np.sqrt(S[m].sum() / cnt.sum()) / np.sqrt(S[ref].sum() / cnt.sum()),
                         ratio_lo=np.percentile(ratio, 2.5), ratio_hi=np.percentile(ratio, 97.5)))
    return pd.DataFrame(rows).set_index("model")


def by_age(pred):
    bins = {"age<=7": df.age <= 7, "age 14-28": (df.age > 7) & (df.age <= 28), "age>28": df.age > 28}
    out = {}
    for m in ["M0_abrams_cement", "M1_abrams_binder", "M2_binder_sp", "lightgbm_tuned"]:
        out[m] = {b: float(np.sqrt(((pred[m] - yall) ** 2).mean(0)[msk.to_numpy()].mean())) for b, msk in bins.items()}
    o = pd.DataFrame(out).T
    o["n"] = ""
    return o.drop(columns="n")


# ---------------------------------------------------------------- main
rec = recovery()
summary["recovery_max_abs_rel_err"] = float(rec.rel_err.abs().max())

for scheme in ["grouped", "random"]:
    pred, tsec, picks = run_cv(scheme)
    rows = []
    for m in pred:
        a, b, c = metrics(pred[m])
        rows.append(dict(model=m, n_params=NPAR[m], rmse=a.mean(), rmse_sd_over_repeats=a.std(ddof=1),
                         mae=b.mean(), r2=c.mean(), fit_seconds_total=tsec[m]))
    tab = pd.DataFrame(rows).set_index("model").join(boot(pred))
    tab.round(4).to_csv(RES / f"cv_{scheme}.csv")
    print(f"\n== {scheme} CV ==\n", tab.round(3).to_string())
    if scheme == "grouped":
        by_age(pred).round(3).to_csv(RES / "rmse_by_age_grouped.csv")
        print(by_age(pred).round(3))
        summary["lgb_config_picks_grouped"] = np.bincount(picks, minlength=4).tolist()
        np.save(RES / "oof_grouped_M1.npy", pred["M1_abrams_binder"])

# full-data fits for interpretation (descriptive only, not for evaluation)
fits = {}
for k in SPECS:
    p = Param(k).fit(Xall, yall)
    fits[k] = dict(theta=p.theta.round(4).tolist(), train_rmse=float(np.sqrt(np.mean((p.predict(Xall) - yall) ** 2))))
summary["full_data_fits"] = fits
summary["total_seconds"] = time.time() - T0
(RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps(summary, indent=1, default=float))
