"""All model runs. Usage: uv run python src/run.py   (reads data/raw/hour.csv, writes results/)."""
import json, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

warnings.filterwarnings("ignore")
T0 = time.time()
RES = "results/"
df = pd.read_csv("data/raw/hour.csv")
df["date"] = pd.to_datetime(df.dteday)
df["week"] = ((df.date - df.date.min()).dt.days // 7).astype(int)
N_CFG = 15
ALPHAS = np.logspace(-6, -1, N_CFG)
TARGETS = ["casual", "registered"]

GBT_FEATS = ["hr", "workingday", "holiday", "weekday", "season", "mnth", "weathersit",
             "temp", "atemp", "hum", "windspeed", "yr"]
SMALL_FEATS = ["hr", "workingday", "holiday", "season", "weathersit", "temp", "hum", "windspeed", "yr"]


def glm_X(d, interaction, rich=False):
    X = pd.DataFrame(index=d.index)
    for h in range(24):
        X[f"hr{h}"] = (d.hr == h).astype(float)
    if interaction:
        for h in range(24):
            X[f"hr{h}_wd"] = ((d.hr == h) & (d.workingday == 1)).astype(float)
    if rich:
        bad = (d.weathersit >= 3).astype(float)
        for h in range(24):
            X[f"hr{h}_temp"] = (d.hr == h) * d.temp
            X[f"hr{h}_bad"] = (d.hr == h) * bad
    X["workingday"] = d.workingday.astype(float)
    X["holiday"] = d.holiday.astype(float)
    for s in (2, 3, 4):
        X[f"season{s}"] = (d.season == s).astype(float)
    for w in (2, 3, 4):
        X[f"weather{w}"] = (d.weathersit == w).astype(float)
    X["temp"] = d.temp; X["temp2"] = d.temp ** 2
    X["hum"] = d.hum; X["windspeed"] = d.windspeed; X["yr"] = d.yr.astype(float)
    return X


def sample_cfgs(rng):
    out = []
    for _ in range(N_CFG):
        out.append(dict(num_leaves=int(rng.integers(4, 65)),
                        learning_rate=float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))),
                        n_estimators=int(rng.integers(100, 401)),
                        min_child_samples=int(rng.integers(10, 101)),
                        colsample_bytree=float(rng.uniform(0.6, 1.0)),
                        reg_lambda=float(rng.uniform(0, 10))))
    return out


GBT_CFGS = sample_cfgs(np.random.default_rng(0))


def rmse(y, mu):
    return float(np.sqrt(np.mean((np.asarray(y) - mu) ** 2)))


# Each "model" is fit(train, val_split) -> predict function. Returns dict target->mu on test.
def fit_glm(tr, te, inner_tr, inner_va, interaction, rich=False):
    preds, info = {}, {}
    Xall = {k: glm_X(d, interaction, rich) for k, d in (("tr", tr), ("te", te), ("itr", inner_tr), ("iva", inner_va))}
    for t in TARGETS:
        best = None
        for a in ALPHAS:
            m = PoissonRegressor(alpha=a, max_iter=300).fit(Xall["itr"], inner_tr[t])
            s = rmse(inner_va[t], m.predict(Xall["iva"]))
            if best is None or s < best[0]:
                best = (s, a)
        m = PoissonRegressor(alpha=best[1], max_iter=300).fit(Xall["tr"], tr[t])
        preds[t] = m.predict(Xall["te"])
        info[t] = {"alpha": float(best[1]), "coef": dict(zip(Xall["tr"].columns, map(float, m.coef_))),
                   "intercept": float(m.intercept_)}
    return preds, info


def fit_gbt(tr, te, inner_tr, inner_va, feats):
    preds, info = {}, {}
    for t in TARGETS:
        best = None
        for i, c in enumerate(GBT_CFGS):
            m = lgb.LGBMRegressor(objective="poisson", n_jobs=1, random_state=0, verbose=-1, **c)
            m.fit(inner_tr[feats], inner_tr[t])
            s = rmse(inner_va[t], m.predict(inner_va[feats]))
            if best is None or s < best[0]:
                best = (s, i)
        c = GBT_CFGS[best[1]]
        m = lgb.LGBMRegressor(objective="poisson", n_jobs=1, random_state=0, verbose=-1, **c).fit(tr[feats], tr[t])
        preds[t] = m.predict(te[feats])
        info[t] = {"cfg_index": best[1], **c}
    return preds, info


def fit_trivial(tr, te, *_):
    g = tr.groupby(["hr", "workingday"])[TARGETS].mean()
    key = pd.MultiIndex.from_frame(te[["hr", "workingday"]])
    return {t: g[t].reindex(key).values for t in TARGETS}, {}


def fit_trivial2(tr, te, *_):
    g = tr.groupby(["hr", "workingday", "season"])[TARGETS].mean()
    key = pd.MultiIndex.from_frame(te[["hr", "workingday", "season"]])
    return {t: g[t].reindex(key).values for t in TARGETS}, {}


def fit_gbt_default(tr, te, *_):
    p = {}
    for t in TARGETS:
        m = lgb.LGBMRegressor(objective="poisson", n_estimators=100, n_jobs=1, random_state=0, verbose=-1)
        p[t] = m.fit(tr[GBT_FEATS], tr[t]).predict(te[GBT_FEATS])
    return p, {}


MODELS = {
    "B0_trivial": fit_trivial,
    "B2_trivial": fit_trivial2,
    "GLM_R": lambda *a: fit_glm(*a, interaction=True, rich=True),
    "GBT_D": fit_gbt_default,
    "GLM_I": lambda *a: fit_glm(*a, interaction=True),
    "GLM_M": lambda *a: fit_glm(*a, interaction=False),
    "GBT": lambda *a: fit_gbt(*a, feats=GBT_FEATS),
    "GBT_S": lambda *a: fit_gbt(*a, feats=SMALL_FEATS),
}


def run_split(splits):
    """splits: list of (name, train_df, test_df, inner_train, inner_val). Returns long prediction frame, info."""
    rows, infos = [], {}
    for name, tr, te, itr, iva in splits:
        for mn, fn in MODELS.items():
            p, info = fn(tr, te, itr, iva)
            out = te[["instant", "dteday", "casual", "registered", "cnt"]].copy()
            out["fold"] = name; out["model"] = mn
            out["mu_casual"] = p["casual"]; out["mu_registered"] = p["registered"]
            out["mu"] = p["casual"] + p["registered"]
            rows.append(out); infos[f"{name}|{mn}"] = info
        print(name, "done", round(time.time() - T0, 1), "s", flush=True)
    return pd.concat(rows, ignore_index=True), infos


# ---- primary: forward chaining
fw = []
for name, (a, b) in {"Q2_2012": ("2012-04-01", "2012-07-01"), "Q3_2012": ("2012-07-01", "2012-10-01"),
                     "Q4_2012": ("2012-10-01", "2013-01-01")}.items():
    tr = df[df.date < a]; te = df[(df.date >= a) & (df.date < b)]
    cut = pd.Timestamp(a) - pd.DateOffset(months=3)
    fw.append((name, tr, te, tr[tr.date < cut], tr[tr.date >= cut]))
P1, I1 = run_split(fw)
P1.to_csv(RES + "pred_forward.csv", index=False)
json.dump(I1, open(RES + "fit_info_forward.json", "w"))

# ---- secondary: 5-fold CV grouped by week, 2 shuffle seeds
rs = []
weeks = np.sort(df.week.unique())
for seed in (0,):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(weeks)
    fold_of = {w: i % 5 for i, w in enumerate(perm)}
    f = df.week.map(fold_of)
    for k in range(5):
        tr = df[f != k]; te = df[f == k]
        trw = np.sort(tr.week.unique()); vw = set(rng.choice(trw, size=len(trw) // 5, replace=False))
        iv = tr.week.isin(vw)
        rs.append((f"s{seed}_f{k}", tr, te, tr[~iv], tr[iv]))
P2, I2 = run_split(rs)
P2["seed"] = P2.fold.str[1].astype(int)
P2.to_csv(RES + "pred_randomcv.csv", index=False)
json.dump(I2, open(RES + "fit_info_randomcv.json", "w"))

json.dump({"total_seconds": time.time() - T0}, open(RES + "runtime.json", "w"))
print("total", time.time() - T0)
