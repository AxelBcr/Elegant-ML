"""Run all experiments. Writes results/*.csv|json. One thread."""
import json, time
import numpy as np, pandas as pd
from scipy.stats import poisson, nbinom
from sklearn.linear_model import PoissonRegressor
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

t0 = time.time()
rng = np.random.default_rng(0)
df = pd.read_csv("data/raw/hour.csv", parse_dates=["dteday"])
df["month_start"] = df.dteday.values.astype("datetime64[M]")
df["day"] = (df.dteday - df.dteday.min()).dt.days


# ---------- parameter recovery on simulated data ----------
def recovery():
    n = 20000
    X = rng.normal(size=(n, 3))
    b = np.array([0.5, -0.3, 0.2])
    y = rng.poisson(np.exp(1.0 + X @ b))
    m = PoissonRegressor(alpha=0, max_iter=500).fit(X, y)
    return dict(true=b.tolist(), est=m.coef_.round(3).tolist(), intercept=round(float(m.intercept_), 3),
                max_abs_err=float(np.abs(m.coef_ - b).max()))


rec = recovery()
assert rec["max_abs_err"] < 0.03, rec


# ---------- features ----------
def glm_X(d, interaction=True, month=False):
    cols = {}
    hr = pd.get_dummies(d.hr, prefix="h").reindex(columns=[f"h_{i}" for i in range(24)], fill_value=0).astype(float)
    for c in hr:
        cols[c] = hr[c].values
    if interaction:
        for c in hr:
            cols[c + "_wd"] = hr[c].values * d.workingday.values
    else:
        cols["workingday"] = d.workingday.values.astype(float)
    cols["holiday"] = d.holiday.values.astype(float)
    for s in (2, 3, 4):
        cols[f"season{s}"] = (d.season.values == s).astype(float)
    for w in (2, 3, 4):
        cols[f"wx{w}"] = (d.weathersit.values == w).astype(float)
    cols["temp"] = d.temp.values
    cols["temp2"] = d.temp.values ** 2
    cols["atemp"] = d.atemp.values
    cols["hum"] = d.hum.values
    cols["wind"] = d.windspeed.values
    cols["yr"] = d.yr.values.astype(float)
    if month:
        for m in range(2, 13):
            cols[f"m{m}"] = (d.mnth.values == m).astype(float)
    return pd.DataFrame(cols)


GBT_COLS = ["hr", "workingday", "holiday", "weekday", "season", "weathersit", "temp", "atemp", "hum", "windspeed", "yr", "mnth"]
GRID = [dict(learning_rate=lr, max_leaf_nodes=nl, max_iter=it, min_samples_leaf=20)
        for lr, nl, it in [(0.05, 8, 200), (0.05, 16, 300), (0.1, 8, 200), (0.1, 16, 200), (0.05, 31, 300), (0.1, 31, 150)]]


def fit_glm(tr, y, **kw):
    X = glm_X(tr, **kw)
    m = PoissonRegressor(alpha=1e-4, max_iter=1000).fit(X, y)
    return m, X.shape[1] + 1


def pred_glm(m, te, **kw):
    return m.predict(glm_X(te, **kw))


def fit_gbt(tr, y):
    """pick config on last 3 months of the training window, refit on all of it."""
    cut = tr.month_start.max() - pd.DateOffset(months=3)
    ia = np.where(tr.month_start.values <= np.datetime64(cut))[0]
    ib = np.where(tr.month_start.values > np.datetime64(cut))[0]
    best, bs = None, 1e18
    for g in GRID:
        m = HGB(loss="poisson", random_state=0, **g).fit(tr.iloc[ia][GBT_COLS], y[ia])
        s = np.mean((m.predict(tr.iloc[ib][GBT_COLS]) - y[ib]) ** 2)
        if s < bs:
            best, bs = g, s
    return HGB(loss="poisson", random_state=0, **best).fit(tr[GBT_COLS], y), best


blocks = [("2012-04-01", "2012-07-01"), ("2012-07-01", "2012-10-01"), ("2012-10-01", "2013-01-01")]
preds, info = [], []
for k, (s, e) in enumerate(blocks):
    tr = df[df.dteday < s].reset_index(drop=True)
    te = df[(df.dteday >= s) & (df.dteday < e)].reset_index(drop=True)
    out = te[["instant", "dteday", "day", "hr", "workingday", "cnt", "casual", "registered"]].copy()
    out["fold"] = k
    mu = tr.groupby(["hr", "workingday"]).cnt.mean().rename("p").reset_index()
    out["seasonal_mean"] = te.merge(mu, on=["hr", "workingday"], how="left").p.values
    mc, npar = fit_glm(tr, tr.casual.values)
    mr, _ = fit_glm(tr, tr.registered.values)
    out["glm_split"] = pred_glm(mc, te) + pred_glm(mr, te)
    mt, _ = fit_glm(tr, tr.cnt.values)
    out["glm_total"] = pred_glm(mt, te)
    kw = dict(interaction=False)
    a, b = fit_glm(tr, tr.casual.values, **kw)[0], fit_glm(tr, tr.registered.values, **kw)[0]
    out["glm_nointer"] = pred_glm(a, te, **kw) + pred_glm(b, te, **kw)
    kw = dict(month=True)
    a, b = fit_glm(tr, tr.casual.values, **kw)[0], fit_glm(tr, tr.registered.values, **kw)[0]
    out["glm_month"] = pred_glm(a, te, **kw) + pred_glm(b, te, **kw)
    gc, cfg_c = fit_gbt(tr, tr.casual.values)
    gr, cfg_r = fit_gbt(tr, tr.registered.values)
    gt, cfg_t = fit_gbt(tr, tr.cnt.values)
    out["gbt_split"] = gc.predict(te[GBT_COLS]) + gr.predict(te[GBT_COLS])
    out["gbt_total"] = gt.predict(te[GBT_COLS])
    preds.append(out)
    info.append(dict(fold=k, n_train=len(tr), n_test=len(te), glm_params_per_model=npar,
                     gbt_cfg_casual=cfg_c, gbt_cfg_reg=cfg_r, gbt_cfg_total=cfg_t))
    print("fold", k, round(time.time() - t0, 1), "s", flush=True)
P = pd.concat(preds, ignore_index=True)
P.to_csv("results/predictions.csv", index=False)

arms = ["seasonal_mean", "glm_split", "glm_total", "glm_nointer", "glm_month", "gbt_split", "gbt_total"]


def metrics(y, p):
    p = np.clip(p, 1e-6, None)
    yy = np.clip(y, 0, None)
    dev = 2 * np.mean(np.where(yy > 0, yy * np.log(np.where(yy > 0, yy, 1) / p), 0) - (yy - p))
    return dict(RMSE=float(np.sqrt(np.mean((y - p) ** 2))), MAE=float(np.mean(np.abs(y - p))), PoisDev=float(dev),
                RMSLE=float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2))))


rows = []
for f in [None, 0, 1, 2]:
    S = P if f is None else P[P.fold == f]
    for a in arms:
        rows.append(dict(fold="pooled" if f is None else f, arm=a, **metrics(S.cnt.values, S[a].values)))
M = pd.DataFrame(rows)
M.to_csv("results/metrics.csv", index=False)

# ---------- block bootstrap over days (7-day blocks) ----------
days = np.sort(P.day.unique())
nb = int(np.ceil(len(days) / 7))
B = 2000
se = {a: (P.cnt.values - P[a].values) ** 2 for a in arms}
g = P.groupby("day")
dsum = {a: pd.Series(se[a]).groupby(P.day.values).sum().reindex(days).values for a in arms}
dn = g.size().reindex(days).values
starts = np.arange(len(days) - 6)
boot = {a: np.empty(B) for a in arms}
for b in range(B):
    st = rng.choice(starts, nb)
    idx = (st[:, None] + np.arange(7)).ravel()[:len(days)]
    for a in arms:
        boot[a][b] = np.sqrt(dsum[a][idx].sum() / dn[idx].sum())


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


res = {"recovery_test": rec, "fold_info": info, "rmse_ci": {}, "ratio_ci": {}}
pooled = M[M.fold == "pooled"].set_index("arm").RMSE
for a in arms:
    res["rmse_ci"][a] = dict(point=float(pooled[a]), ci95=ci(boot[a]))
best_gbt = min(["gbt_split", "gbt_total"], key=lambda a: pooled[a])
res["best_gbt"] = best_gbt
for a in arms:
    if a != best_gbt:
        res["ratio_ci"][f"{a}/{best_gbt}"] = dict(point=float(pooled[a] / pooled[best_gbt]), ci95=ci(boot[a] / boot[best_gbt]))
res["fold_ratio_glm_split_over_best_gbt"] = {
    int(f): float(M[(M.fold == f) & (M.arm == "glm_split")].RMSE.iloc[0] / M[(M.fold == f) & (M.arm == best_gbt)].RMSE.iloc[0])
    for f in range(3)}

# error by segment
P["peak"] = P.hr.isin([7, 8, 9, 17, 18, 19])
seg = []
for (wd, pk), S in P.groupby(["workingday", "peak"]):
    seg.append(dict(workingday=int(wd), peak=bool(pk), n=len(S), mean_cnt=float(S.cnt.mean()),
                    rmse_glm=float(np.sqrt(((S.cnt - S.glm_split) ** 2).mean())),
                    rmse_gbt=float(np.sqrt(((S.cnt - S[best_gbt]) ** 2).mean()))))
pd.DataFrame(seg).to_csv("results/segments.csv", index=False)

# ---------- uncertainty: coverage of GLM predictive intervals ----------
cal = {}
mu_ = P.glm_split.clip(lower=1e-6)
for lvl in (0.8, 0.95):
    lo = poisson.ppf((1 - lvl) / 2, mu_)
    hi = poisson.ppf(1 - (1 - lvl) / 2, mu_)
    cal[f"poisson_{lvl}"] = float(((P.cnt >= lo) & (P.cnt <= hi)).mean())
f0 = P[P.fold == 0]
m0 = f0.glm_split.clip(lower=1e-6)
phi = float((((f0.cnt - m0) ** 2 - m0) / m0 ** 2).mean())  # NB2 overdispersion, moment estimate from fold 0 (past-only for folds 1-2)
S = P[P.fold > 0]
ms = S.glm_split.clip(lower=1e-6)
n_ = 1 / phi
pr = n_ / (n_ + ms)
for lvl in (0.8, 0.95):
    lo = nbinom.ppf((1 - lvl) / 2, n_, pr)
    hi = nbinom.ppf(1 - (1 - lvl) / 2, n_, pr)
    cal[f"negbin_{lvl}_folds12"] = float(((S.cnt >= lo) & (S.cnt <= hi)).mean())
cal["phi_from_fold0"] = phi
res["calibration"] = cal
res["elapsed_s"] = time.time() - t0
json.dump(res, open("results/summary.json", "w"), indent=1)
print(M[M.fold == "pooled"].round(3).to_string())
print(json.dumps({k: res[k] for k in ["ratio_ci", "fold_ratio_glm_split_over_best_gbt", "calibration", "best_gbt", "elapsed_s"]}, indent=1))
print(pd.read_csv("results/segments.csv").round(1).to_string())
print(M[M.fold != "pooled"].round(2).to_string())
