"""All results for the Abrams-law-vs-GBT case. Usage: uv run python run.py  (writes results/*)"""
import json, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb

warnings.filterwarnings("ignore")
T0 = time.time()
COLS = ["cement", "slag", "ash", "water", "sp", "coarse", "fine", "age", "strength"]
df = pd.read_excel("data/raw/Concrete_Data.xls", engine="xlrd")
df.columns = COLS
X, y = df.drop(columns="strength").reset_index(drop=True), df["strength"].values
# group = identical mix (7 components); same mix measured at several ages must not straddle train/test
groups = pd.factorize(X[COLS[:7]].round(2).astype(str).agg("|".join, axis=1))[0]
N_REP, K = 10, 5

# ---------------------------------------------------------------- Abrams-type models
def age_term(t, s, p=0.5):
    return np.exp(s * (1 - (28.0 / t) ** p))          # CEB-FIP form: =1 at 28 d

class Abrams:
    """f = A exp(-B * w/b) * age_term;  b = cement (+ ka*slag + kb*ash)  [scm]; age exponent p free [freep]"""
    def __init__(self, scm=False, freep=False, logage=False):
        self.scm, self.freep, self.logage = scm, freep, logage
    def _pred(self, th, X):
        A, B, s = th[:3]; i = 3
        ks, ka = (th[3], th[4]) if self.scm else (0.0, 0.0)
        i = 5 if self.scm else 3
        p = th[i] if self.freep else 0.5
        wb = X.water.values / (X.cement.values + ks * X.slag.values + ka * X.ash.values)
        t = X.age.values.astype(float)
        a = (1 + s * np.log(t / 28.0)) if self.logage else age_term(t, s, p)
        return A * np.exp(-B * wb) * a
    @property
    def n_params(self): return 3 + 2 * self.scm + self.freep
    def fit(self, X, y):
        lo = [1, 0, 0] + ([0, 0] if self.scm else []) + ([0.05] if self.freep else [])
        hi = [500, 10, 5] + ([2, 2] if self.scm else []) + ([2.0] if self.freep else [])
        x0 = [100, 1.5, 0.3] + ([0.5, 0.5] if self.scm else []) + ([0.5] if self.freep else [])
        r = least_squares(lambda th: self._pred(th, X) - y, x0, bounds=(lo, hi))
        self.th = r.x; return self
    def predict(self, X): return self._pred(self.th, X)

class Lgb:
    def __init__(self, **kw): self.kw = dict(n_estimators=600, learning_rate=0.03, num_leaves=12, min_child_samples=5,
                                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                              n_jobs=1, verbose=-1, random_state=0); self.kw.update(kw)
    def fit(self, X, y): self.m = lgb.LGBMRegressor(**self.kw).fit(X, y); return self
    def predict(self, X): return self.m.predict(X)

class Hybrid:
    """Abrams (5 params) + LightGBM on its residuals."""
    def fit(self, X, y):
        self.a = Abrams(scm=True).fit(X, y)
        self.g = Lgb(n_estimators=300, num_leaves=6, min_child_samples=10).fit(X, y - self.a.predict(X)); return self
    def predict(self, X): return self.a.predict(X) + self.g.predict(X)

class RF:
    def fit(self, X, y): self.m = RandomForestRegressor(300, min_samples_leaf=1, n_jobs=1, random_state=0).fit(X, y); return self
    def predict(self, X): return self.m.predict(X)

class RidgeLog:
    """strong-ish linear baseline: ridge on log-age, w/c and raw components"""
    def _f(self, X):
        F = X.copy(); F["logage"] = np.log(X.age); F["wc"] = X.water / X.cement; F["wb"] = X.water / (X.cement + X.slag + X.ash)
        return F
    def fit(self, X, y): self.m = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(self._s(self._f(X), True), y); return self
    def _s(self, F, fit=False):
        if fit: self.mu, self.sd = F.mean(), F.std()
        return (F - self.mu) / self.sd
    def predict(self, X): return self.m.predict(self._s(self._f(X)))

MODELS = {
    "abrams_wc_3p": lambda: Abrams(),
    "abrams_wc_logage_3p": lambda: Abrams(logage=True),
    "abrams_wb_5p": lambda: Abrams(scm=True),
    "abrams_wb_freeage_6p": lambda: Abrams(scm=True, freep=True),
    "ridge_log": lambda: RidgeLog(),
    "rf": lambda: RF(),
    "lightgbm": lambda: Lgb(),
    "abrams5p+lgb_resid": lambda: Hybrid(),
}
NP = {"abrams_wc_3p": 3, "abrams_wc_logage_3p": 3, "abrams_wb_5p": 5, "abrams_wb_freeage_6p": 6}

def metrics(y, p):
    e = p - y
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                r2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)))

def cv(models, split_fn, reps):
    """returns {model: [oof prediction array per repeat]}; split_fn(rep) -> list of (tr, te)"""
    out = {m: [] for m in models}
    for r in range(reps):
        P = {m: np.full(len(y), np.nan) for m in models}
        for tr, te in split_fn(r):
            for m in models:
                P[m][te] = MODELS[m]().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        for m in models: out[m].append(P[m])
    return out

def grouped_splits(r, idx=None, g=None):
    g = groups if g is None else g
    rng = np.random.RandomState(r); ug = np.unique(g); perm = dict(zip(ug, rng.permutation(len(ug))))
    return list(GroupKFold(K).split(X, y, np.array([perm[v] for v in g])))

def plain_splits(r):
    rng = np.random.RandomState(100 + r); fold = rng.permutation(len(y)) % K
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(K)]

def boot_diff(P1, P2, nb=2000, seed=0):
    """cluster (mix-group) bootstrap of RMSE difference RMSE(P1)-RMSE(P2) on repeat-averaged OOF squared errors"""
    e1 = np.mean([(p - y) ** 2 for p in P1], 0); e2 = np.mean([(p - y) ** 2 for p in P2], 0)
    ug = np.unique(groups); idx = [np.where(groups == g)[0] for g in ug]
    rng = np.random.RandomState(seed); d = []
    for _ in range(nb):
        s = np.concatenate([idx[i] for i in rng.randint(0, len(ug), len(ug))])
        d.append(np.sqrt(e1[s].mean()) - np.sqrt(e2[s].mean()))
    return float(np.mean(e1) ** .5 - np.mean(e2) ** .5), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

def boot_ci(P, nb=2000, seed=0):
    e = np.mean([(p - y) ** 2 for p in P], 0); ug = np.unique(groups); idx = [np.where(groups == g)[0] for g in ug]
    rng = np.random.RandomState(seed)
    d = [np.sqrt(e[np.concatenate([idx[i] for i in rng.randint(0, len(ug), len(ug))])].mean()) for _ in range(nb)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

R = {"n": int(len(y)), "n_mix_groups": int(len(np.unique(groups))), "n_exact_duplicate_rows": int(df.duplicated().sum())}
print(R, flush=True)

# ---------------------------------------------------------------- 1. main: grouped CV (honest) and plain CV (leaky)
res = {}
for name, fn in [("grouped", grouped_splits), ("random_rows", plain_splits)]:
    oof = cv(MODELS, fn, N_REP)
    tab = {}
    for m, Ps in oof.items():
        per = [metrics(y, p) for p in Ps]
        tab[m] = {"n_params": NP.get(m), "rmse": float(np.mean([q["rmse"] for q in per])),
                  "rmse_sd_over_repeats": float(np.std([q["rmse"] for q in per])),
                  "mae": float(np.mean([q["mae"] for q in per])), "r2": float(np.mean([q["r2"] for q in per])),
                  "rmse_ci95_groupboot": boot_ci(Ps)}
    res[name] = tab
    if name == "grouped":
        res["paired_rmse_diff_grouped"] = {}
        for a in MODELS:
            if a == "lightgbm": continue
            d, ci = boot_diff(oof[a], oof["lightgbm"]); res["paired_rmse_diff_grouped"][f"{a} - lightgbm"] = {"diff": d, "ci95": ci}
        oof_grouped = oof
    print(name, "done", round(time.time() - T0), "s", flush=True)
    pd.DataFrame(tab).T.to_csv(f"results/cv_{name}.csv")

# per-age-band error (grouped OOF, repeat-averaged)
bands = pd.cut(X.age, [0, 7, 28, 90, 400], labels=["<=7", "8-28", "29-90", ">90"])
band = {}
for m in ["abrams_wc_3p", "abrams_wb_5p", "lightgbm"]:
    p = np.mean(oof_grouped[m], 0)
    band[m] = {str(b): float(np.sqrt(np.mean((p[bands == b] - y[bands == b]) ** 2))) for b in bands.cat.categories}
band["n"] = {str(b): int((bands == b).sum()) for b in bands.cat.categories}
res["rmse_by_age_band_grouped"] = band

# ---------------------------------------------------------------- 2. split-conformal 90% intervals (grouped, 3 repeats)
cov = {m: [] for m in ["abrams_wb_5p", "lightgbm"]}; wid = {m: [] for m in cov}
for r in range(3):
    for tr, te in grouped_splits(r):
        rng = np.random.RandomState(r); ug = np.unique(groups[tr]); calg = set(rng.choice(ug, len(ug) // 4, replace=False))
        incal = np.array([g in calg for g in groups[tr]]); fit_i, cal_i = tr[~incal], tr[incal]
        for m in cov:
            mod = MODELS[m]().fit(X.iloc[fit_i], y[fit_i])
            res_cal = np.abs(y[cal_i] - mod.predict(X.iloc[cal_i]))
            q = np.quantile(res_cal, min(1, np.ceil((len(cal_i) + 1) * 0.9) / len(cal_i)))
            cov[m].append(float(np.mean(np.abs(y[te] - mod.predict(X.iloc[te])) <= q))); wid[m].append(float(2 * q))
res["conformal90"] = {m: {"coverage_mean": float(np.mean(cov[m])), "coverage_sd_over_folds": float(np.std(cov[m])),
                          "mean_width_MPa": float(np.mean(wid[m]))} for m in cov}
print("conformal done", round(time.time() - T0), "s", flush=True)

# ---------------------------------------------------------------- 3. learning curve (grouped folds, train subsampled)
lc = {}
small = ["abrams_wc_3p", "abrams_wb_5p", "ridge_log", "lightgbm", "abrams5p+lgb_resid"]
for n in [40, 80, 160, 320, 640]:
    acc = {m: [] for m in small}
    for r in range(6):
        for tr, te in grouped_splits(r):
            rng = np.random.RandomState(1000 * r + n); sub = rng.choice(tr, min(n, len(tr)), replace=False)
            for m in small:
                acc[m].append(float(np.sqrt(np.mean((MODELS[m]().fit(X.iloc[sub], y[sub]).predict(X.iloc[te]) - y[te]) ** 2))))
    lc[n] = {m: {"rmse_mean": float(np.mean(v)), "rmse_sd": float(np.std(v))} for m, v in acc.items()}
res["learning_curve_rmse_by_train_size"] = lc
print("learning curve done", round(time.time() - T0), "s", flush=True)

# ---------------------------------------------------------------- 4. extrapolation in age: train age<=28, test age>28
ex = {}
for cut_lo, name in [(28, "train<=28d_test>28d"), (7, "train<=7d_test>7d")]:
    tr, te = np.where(X.age <= cut_lo)[0], np.where(X.age > cut_lo)[0]
    # make sure no mix is in both
    te = te[~np.isin(groups[te], groups[tr])]
    ex[name] = {"n_train": int(len(tr)), "n_test": int(len(te)), "models": {}}
    for m in ["abrams_wb_5p", "abrams_wb_freeage_6p", "ridge_log", "lightgbm", "abrams5p+lgb_resid"]:
        try:
            mod = MODELS[m]().fit(X.iloc[tr], y[tr]); ex[name]["models"][m] = metrics(y[te], mod.predict(X.iloc[te]))
        except Exception as e:  # e.g. no variation in age within training data
            ex[name]["models"][m] = str(e)
res["age_extrapolation"] = ex

# ---------------------------------------------------------------- 5. full-data parameter values (descriptive)
for m in ["abrams_wc_3p", "abrams_wb_5p"]:
    mod = MODELS[m]().fit(X, y); res.setdefault("full_data_params", {})[m] = [float(v) for v in mod.th]

res["compute_seconds"] = round(time.time() - T0, 1)
json.dump({**R, **res}, open("results/results.json", "w"), indent=1)
print("TOTAL", res["compute_seconds"], "s")
