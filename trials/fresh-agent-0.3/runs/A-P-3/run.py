"""All results: `uv run python fetch.py && uv run python run.py`. Choices are frozen in choices.md."""
import json, time, warnings, hashlib, numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import KFold, GroupKFold, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb, xgboost as xgb
warnings.filterwarnings("ignore")
T0 = time.time()
df = pd.read_excel("data/raw/Concrete_Data.xls")
df.columns = ["c", "slag", "ash", "w", "sp", "ca", "fa", "age", "y"]
X, y = df.drop(columns="y"), df["y"].values
grp = pd.factorize(df[["c", "slag", "ash", "w", "sp", "ca", "fa"]].round(3).apply(tuple, axis=1))[0]
G = int(grp.max() + 1)
print("rows", len(df), "mix groups", G)

# ---------- Abrams-family models ----------
def f_A1(p, d): return p[0] * np.exp(-p[1] * d.w / d.c) * d.age ** p[2]
def f_A2(p, d): return p[0] * np.exp(-p[1] * d.w / d.c) * d.age / (d.age + p[2])
def f_A3(p, d):
    b = d.c + p[3] * d.slag + p[4] * d.ash
    return p[0] * np.exp(-p[1] * d.w / b) * d.age / (d.age + p[2]) * np.exp(p[5] * d.sp / 10)
SPEC = {  # f, starts, lo, hi
    "A1": (f_A1, [[100, 1., .2], [60, .5, .3], [150, 2, .1]], [1, 0, 0], [1e4, 10, 1.5]),
    "A2": (f_A2, [[100, 1., 10], [150, .5, 30], [80, 2, 3]], [1, 0, .01], [1e4, 10, 500]),
    "A3": (f_A3, [[100, 1., 10, .3, .3, 0], [150, .5, 30, .1, .1, .01], [80, 2, 3, .6, .1, .05]],
           [1, 0, .01, 0, 0, -1], [1e4, 10, 500, 3, 3, 1]),
}
class Abrams:
    def __init__(s, k): s.k = k
    def fit(s, d, yy):
        f, st, lo, hi = SPEC[s.k]; best = None
        for p0 in st:
            r = least_squares(lambda p: f(p, d) - yy, p0, bounds=(lo, hi), x_scale=np.maximum(np.abs(p0), .1))
            if best is None or r.cost < best.cost: best = r
        s.p = best.x; return s
    def predict(s, d): return SPEC[s.k][0](s.p, d)
class Sk:
    def __init__(s, make, feats): s.make, s.feats = make, feats
    def fit(s, d, yy): s.m = s.make().fit(s.feats(d), yy); return s
    def predict(s, d): return s.m.predict(s.feats(d))
raw = lambda d: d.values
eng = lambda d: np.c_[d.w / d.c, np.log(d.age), d.slag / d.c, d.ash / d.c, d.sp / d.c]
lgbp = dict(n_estimators=600, learning_rate=.03, num_leaves=15, min_child_samples=5, subsample=.8, subsample_freq=1,
            colsample_bytree=.8, verbose=-1, n_jobs=1, random_state=0)
class Mean:
    def fit(s, d, yy): s.m = yy.mean(); return s
    def predict(s, d): return np.full(len(d), s.m)
class LgbTuned:
    def fit(s, d, yy):
        g = GridSearchCV(lgb.LGBMRegressor(**lgbp), {"num_leaves": [4, 15, 31], "learning_rate": [.03, .1], "n_estimators": [300, 800]},
                         cv=3, scoring="neg_root_mean_squared_error", n_jobs=1).fit(d.values, yy)
        s.m, s.best = g.best_estimator_, g.best_params_; return s
    def predict(s, d): return s.m.predict(d.values)
MODELS = {
    "mean": lambda: Mean(),
    "ols_raw": lambda: Sk(LinearRegression, raw),
    "ols_wc_logage": lambda: Sk(LinearRegression, eng),
    "abrams_A1_powerage": lambda: Abrams("A1"),
    "abrams_A2_hyperbolic_age": lambda: Abrams("A2"),
    "abrams_A3_scm_sp": lambda: Abrams("A3"),
    "lightgbm": lambda: Sk(lambda: lgb.LGBMRegressor(**lgbp), raw),
    "xgboost": lambda: Sk(lambda: xgb.XGBRegressor(n_estimators=600, learning_rate=.03, max_depth=5, subsample=.8, colsample_bytree=.8,
                                                    min_child_weight=2, n_jobs=1, random_state=0), raw),
    "hist_gbt": lambda: Sk(lambda: HistGradientBoostingRegressor(max_iter=500, learning_rate=.05, max_leaf_nodes=15, random_state=0), raw),
    "lightgbm_tuned": lambda: LgbTuned(),
}
NPAR = {"mean": 1, "ols_raw": 9, "ols_wc_logage": 6, "abrams_A1_powerage": 3, "abrams_A2_hyperbolic_age": 3, "abrams_A3_scm_sp": 6}
TUNED_REPS, NREP = 3, 10

def folds(scheme, rep):
    if scheme == "random": return list(KFold(5, shuffle=True, random_state=rep).split(X))
    perm = np.random.RandomState(rep).permutation(G)  # relabel groups -> different group folds per repeat
    return list(GroupKFold(5).split(X, y, perm[grp]))

# parameter recovery on simulated data (A2, noise sd 4 MPa)
rng = np.random.RandomState(1); true = np.array([110., 1.1, 12.])
ys = f_A2(true, X) + rng.normal(0, 4, len(X))
rec = {"true": true.tolist(), "est": Abrams("A2").fit(X, ys).p.round(3).tolist()}
print("recovery", rec)

oof = {}; runs = []; tuned_params = []
for scheme in ["group", "random"]:
    for m in MODELS: oof[(scheme, m)] = np.full((NREP, len(y)), np.nan)
    for rep in range(NREP):
        for k, (tr, te) in enumerate(folds(scheme, rep)):
            for m, mk in MODELS.items():
                if m == "lightgbm_tuned" and rep >= TUNED_REPS: continue
                mod = mk().fit(X.iloc[tr], y[tr]); pr = mod.predict(X.iloc[te])
                oof[(scheme, m)][rep, te] = pr
                if m == "lightgbm_tuned": tuned_params.append(mod.best)
                runs.append(dict(scheme=scheme, model=m, rep=rep, fold=k, rmse=float(np.sqrt(np.mean((pr - y[te]) ** 2))),
                                 mae=float(np.mean(np.abs(pr - y[te]))), n=len(te)))
    print(scheme, "done", round(time.time() - T0), "s", flush=True)
pd.DataFrame(runs).to_json("results/runs.jsonl", orient="records", lines=True)

params = {k: Abrams(k).fit(X, y).p.round(4).tolist() for k in SPEC}  # descriptive, full data

# ---------- summary: group bootstrap over mixes ----------
B = 2000; brng = np.random.RandomState(0)
members = [np.where(grp == g)[0] for g in range(G)]
bidx = [np.concatenate([members[g] for g in brng.randint(0, G, G)]) for _ in range(B)]
def se_of(scheme, m, reps=None):
    o = oof[(scheme, m)]; ok = np.where(~np.isnan(o).all(1))[0]
    if reps is not None: ok = ok[:reps]
    return np.mean((o[ok] - y) ** 2, 0)  # per-sample squared error averaged over repeats
rows, ratios = [], []
for scheme in ["group", "random"]:
    se = {m: se_of(scheme, m) for m in MODELS}
    for m in MODELS:
        o = oof[(scheme, m)]; ok = np.where(~np.isnan(o).all(1))[0]
        bs = np.array([np.sqrt(se[m][i].mean()) for i in bidx])
        rows.append(dict(scheme=scheme, model=m, n_params=NPAR.get(m, "many"), rmse=np.sqrt(se[m].mean()),
                         rmse_lo=np.percentile(bs, 2.5), rmse_hi=np.percentile(bs, 97.5),
                         rmse_across_repeats_sd=np.std([np.sqrt(np.mean((o[r] - y) ** 2)) for r in ok]),
                         mae=np.mean([np.mean(np.abs(o[r] - y)) for r in ok]), r2=1 - se[m].mean() / np.var(y), reps=len(ok)))
    for a in ["abrams_A1_powerage", "abrams_A2_hyperbolic_age", "abrams_A3_scm_sp", "ols_wc_logage"]:
        for g in ["lightgbm", "xgboost", "hist_gbt", "lightgbm_tuned"]:
            ra = se_of(scheme, a, TUNED_REPS if g == "lightgbm_tuned" else None)  # same repeats for both sides
            rg = se[g]
            rb = np.array([np.sqrt(ra[i].mean() / rg[i].mean()) for i in bidx])
            ratios.append(dict(scheme=scheme, model=a, vs=g, rmse_ratio=np.sqrt(ra.mean() / rg.mean()),
                               lo=np.percentile(rb, 2.5), hi=np.percentile(rb, 97.5)))
S = pd.DataFrame(rows).round(4); R = pd.DataFrame(ratios).round(4)
S.to_csv("results/summary.csv", index=False); R.to_csv("results/ratios.csv", index=False)
json.dump(dict(recovery=rec, full_data_params={"A1[a,b,g]": params["A1"], "A2[a,b,tau]": params["A2"],
                                              "A3[a,b,tau,k_slag,k_ash,h_sp]": params["A3"]},
               tuned_choices=[str(t) for t in tuned_params], n_groups=G, n_rows=len(y),
               data_sha256=hashlib.sha256(open("data/raw/Concrete_Data.xls", "rb").read()).hexdigest(),
               compute_seconds=round(time.time() - T0)), open("results/meta.json", "w"), indent=1)
# RMSE by age bucket (group scheme)
ab = pd.cut(df.age, [0, 3, 7, 14, 28, 60, 400]); out = []
for m in ["abrams_A2_hyperbolic_age", "abrams_A3_scm_sp", "lightgbm"]:
    e = se_of("group", m)
    for k in ab.cat.categories:
        msk = (ab == k).values; out.append(dict(model=m, age=str(k), n=int(msk.sum()), rmse=float(np.sqrt(e[msk].mean()))))
pd.DataFrame(out).round(3).to_csv("results/error_by_age.csv", index=False)
print(S.to_string()); print(R.to_string()); print(params); print("total", round(time.time() - T0), "s")
