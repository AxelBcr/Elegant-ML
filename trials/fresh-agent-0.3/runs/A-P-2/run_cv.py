"""Main experiment: grouped repeated CV, bootstrap ratios, conformal coverage, learning curve. Writes results/."""
import json, time, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from models import Abrams, FEATS, load

warnings.filterwarnings("ignore")
T0 = time.time()
df = load()
y = df.strength.values
G = df.gid.values
N = len(df)
K, REPS = 5, 5
rng_cfg = np.random.default_rng(123)

# ---------- helpers ----------
def folds(groups, k, seed):
    ug = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(ug)
    fid = {g: i % k for i, g in enumerate(perm)}
    f = np.array([fid[g] for g in groups])
    return [(np.where(f != j)[0], np.where(f == j)[0]) for j in range(k)]

def row_folds(n, k, seed):
    f = np.random.default_rng(seed).permutation(n) % k
    return [(np.where(f != j)[0], np.where(f == j)[0]) for j in range(k)]

def lin_X(X):
    Z = X[FEATS].copy(); Z["logage"] = np.log(Z.age); return Z

XGB_SPACE = [dict(n_estimators=int(rng_cfg.choice([150, 300, 500])), learning_rate=float(rng_cfg.choice([0.02, 0.05, 0.1])),
                  max_depth=int(rng_cfg.choice([3, 4, 6])), subsample=float(rng_cfg.choice([0.7, 0.85, 1.0])),
                  colsample_bytree=float(rng_cfg.choice([0.6, 0.8, 1.0])), min_child_weight=int(rng_cfg.choice([1, 3, 5])),
                  reg_lambda=float(rng_cfg.choice([0.5, 1, 5]))) for _ in range(8)]
XGB_FIXED = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.85, colsample_bytree=0.8, min_child_weight=3)
mk_xgb = lambda **kw: XGBRegressor(n_jobs=1, random_state=0, verbosity=0, **kw)

def fit_xgb_tuned(Xtr, ytr, gtr, seed):
    best, bp = 1e9, None
    inner = folds(gtr, 3, seed)
    for p in XGB_SPACE:
        se = 0.0
        for a, b in inner:
            m = mk_xgb(**p).fit(Xtr.iloc[a][FEATS], ytr[a])
            se += ((m.predict(Xtr.iloc[b][FEATS]) - ytr[b]) ** 2).sum()
        if se < best: best, bp = se, p
    return mk_xgb(**bp).fit(Xtr[FEATS], ytr), bp

class Hybrid:
    def fit(self, X, y):
        self.a = Abrams("eff", "hyper").fit(X, y)
        self.x = mk_xgb(n_estimators=300, learning_rate=0.05, max_depth=3, min_child_weight=3).fit(X[FEATS], y - self.a.predict(X))
        return self
    def predict(self, X): return self.a.predict(X) + self.x.predict(X[FEATS])

class Wrap:  # uniform interface
    def __init__(self, fit, pred): self._fit, self._pred = fit, pred
    def fit(self, X, y): self.m = self._fit(X, y); return self
    def predict(self, X): return self._pred(self.m, X)

ARMS_FAST = {
    "mean": lambda: Wrap(lambda X, y: y.mean(), lambda m, X: np.full(len(X), m)),
    "ridge_loglin": lambda: Wrap(lambda X, y: make_pipeline(StandardScaler(), Ridge(1.0)).fit(lin_X(X), y), lambda m, X: m.predict(lin_X(X))),
    "gbr_fixed": lambda: Wrap(lambda X, y: GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=0).fit(X[FEATS], y), lambda m, X: m.predict(X[FEATS])),
    "abrams3": lambda: Abrams("c", "hyper"),
    "abrams3_power": lambda: Abrams("c", "power"),
    "abrams5": lambda: Abrams("eff", "hyper"),
    "abrams5_power": lambda: Abrams("eff", "power"),
    "abrams6": lambda: Abrams("eff", "hyper", sp=True),
    "hybrid_abrams5_xgb": lambda: Hybrid(),
}
ARMS = list(ARMS_FAST) + ["xgb_tuned"]

# ---------- 1. repeated grouped CV (and row-wise CV as leak-prone view) ----------
def cv(scheme):
    oof = {a: np.zeros((REPS, N)) for a in ARMS}
    chosen = []
    with open("results/runs.jsonl", "a") as log:
        for r in range(REPS):
            fs = folds(G, K, 1000 + r) if scheme == "grouped" else row_folds(N, K, 1000 + r)
            for j, (tr, te) in enumerate(fs):
                Xtr, Xte, ytr = df.iloc[tr], df.iloc[te], y[tr]
                for a, mk in ARMS_FAST.items():
                    oof[a][r, te] = mk().fit(Xtr, ytr).predict(Xte)
                if scheme == "grouped":
                    m, bp = fit_xgb_tuned(Xtr, ytr, G[tr], 77 + r * 10 + j)
                    chosen.append(bp)
                else:  # row-wise view is secondary: fixed XGB params to save compute
                    m = mk_xgb(**XGB_FIXED).fit(Xtr[FEATS], ytr)
                oof["xgb_tuned"][r, te] = m.predict(Xte[FEATS])
                log.write(json.dumps({"scheme": scheme, "rep": r, "fold": j, "elapsed_s": round(time.time() - T0, 1)}) + "\n"); log.flush()
    return oof, chosen

res = {}
oof_g, chosen = cv("grouped")
print("grouped done", round(time.time() - T0), "s", flush=True)
oof_r, _ = cv("row")
print("row done", round(time.time() - T0), "s", flush=True)
json.dump(chosen, open("results/xgb_chosen_params.json", "w"))

def metrics(oof):
    rows = []
    for a in ARMS:
        rm = np.sqrt(((oof[a] - y) ** 2).mean(1)); ma = np.abs(oof[a] - y).mean(1)
        r2 = 1 - ((oof[a] - y) ** 2).sum(1) / ((y - y.mean()) ** 2).sum()
        rows.append(dict(arm=a, rmse=rm.mean(), rmse_sd_over_reps=rm.std(ddof=1), mae=ma.mean(), r2=r2.mean()))
    return pd.DataFrame(rows).set_index("arm")

mg, mr = metrics(oof_g), metrics(oof_r)

# cluster bootstrap over mixes: RMSE ratio vs tuned XGB (per-row MSE averaged over repeats)
def boot_ratio(oof, B=2000, seed=5):
    se = {a: ((oof[a] - y) ** 2).mean(0) for a in ARMS}
    ug = np.unique(G); idx = {g: np.where(G == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    S = np.array([[se[a][idx[g]].sum() for a in ARMS] for g in ug]); n_g = np.array([len(idx[g]) for g in ug])
    out = {a: [] for a in ARMS}
    for _ in range(B):
        s = rng.integers(0, len(ug), len(ug))
        tot = S[s].sum(0); n = n_g[s].sum()
        rm = np.sqrt(tot / n)
        for i, a in enumerate(ARMS): out[a].append(rm[i] / rm[ARMS.index("xgb_tuned")])
    return pd.DataFrame({a: dict(ratio=np.sqrt(se[a].mean()) / np.sqrt(se["xgb_tuned"].mean()),
                                 lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)) for a, v in out.items()}).T
bg, br = boot_ratio(oof_g), boot_ratio(oof_r)
mg = mg.join(bg.add_prefix("ratio_vs_xgb_")); mr = mr.join(br.add_prefix("ratio_vs_xgb_"))
mg.to_csv("results/cv_grouped.csv"); mr.to_csv("results/cv_rowwise.csv")
print(mg.round(3).to_string()); print(mr.round(3).to_string(), flush=True)

# residual by age bin (grouped CV, rep 0)
bins = pd.cut(df.age, [0, 3, 7, 14, 28, 56, 400])
rb = {a: pd.Series((oof_g[a][0] - y) ** 2).groupby(bins.values).mean().pow(0.5) for a in ["abrams3", "abrams5", "xgb_tuned"]}
pd.DataFrame(rb).to_csv("results/rmse_by_age_bin.csv")

# full-data fits for parameter report (descriptive, in-sample)
pars = {}
for a in ["abrams3", "abrams3_power", "abrams5", "abrams6"]:
    m = ARMS_FAST[a]().fit(df, y); pars[a] = dict(params=m.p_.round(4).tolist(), insample_rmse=float(np.sqrt(((m.predict(df) - y) ** 2).mean())))
json.dump(pars, open("results/full_fit_params.json", "w"), indent=1)

# parameter stability across bootstrap of mixes (abrams3, abrams5)
rng = np.random.default_rng(9); ug = np.unique(G); bp = {"abrams3": [], "abrams5": []}
for _ in range(200):
    gs = rng.choice(ug, len(ug)); ix = np.concatenate([np.where(G == g)[0] for g in gs])
    for a in bp: bp[a].append(ARMS_FAST[a]().fit(df.iloc[ix], y[ix]).p_)
json.dump({a: dict(mean=np.mean(v, 0).round(3).tolist(), ci95_lo=np.percentile(v, 2.5, 0).round(3).tolist(), ci95_hi=np.percentile(v, 97.5, 0).round(3).tolist()) for a, v in bp.items()}, open("results/param_bootstrap.json", "w"), indent=1)
print("params done", round(time.time() - T0), "s", flush=True)

# ---------- 2. split-conformal 90% intervals ----------
CONF = {"abrams3": lambda: Abrams("c", "hyper"), "abrams5": lambda: Abrams("eff", "hyper"),
        "xgb_fixed": lambda: Wrap(lambda X, y: mk_xgb(**XGB_FIXED).fit(X[FEATS], y), lambda m, X: m.predict(X[FEATS]))}
cov = {a: [] for a in CONF}; wid = {a: [] for a in CONF}; young = {a: [] for a in CONF}; old = {a: [] for a in CONF}
alpha = 0.10
for r in range(REPS):
    for j, (tr, te) in enumerate(folds(G, K, 2000 + r)):
        ug = np.unique(G[tr]); rg = np.random.default_rng(r * 10 + j); cal_g = set(rg.choice(ug, int(0.25 * len(ug)), replace=False))
        is_cal = np.array([g in cal_g for g in G[tr]])
        ptr, ca = tr[~is_cal], tr[is_cal]
        for a, mk in CONF.items():
            m = mk().fit(df.iloc[ptr], y[ptr])
            s = np.abs(m.predict(df.iloc[ca]) - y[ca]); q = np.quantile(s, min(1, np.ceil((len(s) + 1) * (1 - alpha)) / len(s)))
            hit = np.abs(m.predict(df.iloc[te]) - y[te]) <= q
            cov[a].append(hit.mean()); wid[a].append(2 * q)
            ya = df.age.values[te] <= 7
            if ya.any(): young[a].append(hit[ya].mean())
            if (~ya).any(): old[a].append(hit[~ya].mean())
conf = pd.DataFrame({a: dict(coverage_mean=np.mean(cov[a]), coverage_sd_over_folds=np.std(cov[a], ddof=1), width_mpa=np.mean(wid[a]),
                             coverage_age_le7=np.mean(young[a]), coverage_age_gt7=np.mean(old[a])) for a in CONF}).T
conf.to_csv("results/conformal90.csv"); print(conf.round(3).to_string(), flush=True)

# ---------- 3. learning curve over training-set size (grouped, 3 reps) ----------
LC = {"abrams3": CONF["abrams3"], "abrams5": CONF["abrams5"], "xgb_fixed": CONF["xgb_fixed"], "ridge_loglin": ARMS_FAST["ridge_loglin"]}
rows = []
for frac in [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]:
    se = {a: [] for a in LC}
    for r in range(3):
        for j, (tr, te) in enumerate(folds(G, K, 3000 + r)):
            ug = np.unique(G[tr]); rg = np.random.default_rng(r * 10 + j + 1)
            keep = set(rg.choice(ug, max(3, int(frac * len(ug))), replace=False)); sub = tr[[g in keep for g in G[tr]]]
            for a, mk in LC.items():
                se[a].append(np.sqrt(((mk().fit(df.iloc[sub], y[sub]).predict(df.iloc[te]) - y[te]) ** 2).mean()))
    rows.append(dict(frac=frac, n_train_rows_approx=int(frac * 0.8 * N), **{a: np.mean(v) for a, v in se.items()}))
pd.DataFrame(rows).to_csv("results/learning_curve.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string())
tot = time.time() - T0
json.dump({"total_compute_s": round(tot, 1)}, open("results/compute.json", "w"))
print("TOTAL", round(tot), "s")
