"""All results: rolling-origin evaluation of Poisson GLM vs LightGBM on UCI Bike Sharing hourly data."""
import json, time, warnings
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf, lightgbm as lgb
from scipy.stats import nbinom
warnings.filterwarnings("ignore")
T0 = time.time(); RNG = np.random.default_rng(0)
df = pd.read_csv("data/hour.csv", parse_dates=["dteday"])
df["trend"] = df["instant"] / 24.0
df["ym"] = df["dteday"].dt.to_period("M")
FEATS = ["hr", "workingday", "holiday", "weekday", "season", "mnth", "weathersit", "temp", "atemp", "hum", "windspeed", "trend"]
NOTR = [f for f in FEATS if f != "trend"]
TYPES = ["casual", "registered"]
GLM_F = {
    "A": "C(hr)*workingday + holiday + C(season) + C(weathersit) + temp + I(temp**2) + hum + windspeed + trend",
    "B": "C(hr)*workingday + holiday + C(mnth) + C(weathersit) + temp + I(temp**2) + hum + windspeed + trend",
}
GLM_F["A_notrend"] = GLM_F["A"].replace(" + trend", "")
GLM_F["A_nointer"] = GLM_F["A"].replace("C(hr)*workingday", "C(hr) + workingday")
GRID = [dict(num_leaves=l, n_estimators=n) for l in (15, 31) for n in (300, 600)]


def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def mae(y, p): return float(np.mean(np.abs(y - p)))
def rmsle(y, p): return float(np.sqrt(np.mean((np.log1p(np.maximum(p, 0)) - np.log1p(y)) ** 2)))


def pdev(y, p):
    p = np.maximum(p, 1e-9)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0)
    return float(np.mean(2 * (t - (y - p))))


def metrics(y, p): return dict(rmse=rmse(y, p), mae=mae(y, p), rmsle=rmsle(y, p), pdev=pdev(y, p))


def fit_glm(tr, which):
    return {t: smf.glm(f"{t} ~ {GLM_F[which]}", tr, family=sm.families.Poisson()).fit() for t in TYPES}


def pred_glm(ms, te): return {t: np.asarray(ms[t].predict(te)) for t in TYPES}


def lgb_model(cfg):
    return lgb.LGBMRegressor(objective="poisson", learning_rate=0.05, min_child_samples=20, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, n_jobs=1, random_state=0, verbose=-1, **cfg)


def fit_pred_lgb(tr, te, cfg, feats=FEATS):
    return {t: lgb_model(cfg).fit(tr[feats], tr[t]).predict(te[feats]) for t in TYPES}


def seasonal_naive(tr, te):
    m = tr.groupby(["workingday", "hr"])[["casual", "registered"]].mean()
    j = te.join(m, on=["workingday", "hr"], rsuffix="_m")
    return dict(casual=j["casual_m"].values, registered=j["registered_m"].values)


def recovery():
    """Simulate Poisson counts from known coefficients on the GLM design; check the fit recovers them."""
    d = df.iloc[:6000].copy(); f = "C(hr)*workingday + temp + hum + trend"
    X = smf.glm(f"casual ~ {f}", d, family=sm.families.Poisson()).fit().model.exog
    beta = RNG.normal(0, 0.15, X.shape[1]); beta[0] = 1.5
    d["ysim"] = RNG.poisson(np.exp(X @ beta))
    est = smf.glm(f"ysim ~ {f}", d, family=sm.families.Poisson()).fit()
    err = np.abs(est.params.values - beta); z = (est.params.values - beta) / est.bse.values
    return dict(n_params=len(beta), max_abs_err=float(err.max()), mean_abs_err=float(err.mean()),
                frac_within_2se=float((np.abs(z) < 2).mean()))


rec = recovery(); print("recovery", rec)

# ---- tuning on data before 2012-07 only ----
fit_tr = df[df.yr == 0]; val = df[(df.yr == 1) & (df.mnth <= 6)]
tune = {}
for w in ("A", "B"):
    p = pred_glm(fit_glm(fit_tr, w), val); tune[f"glm_{w}"] = rmse(val.cnt.values, p["casual"] + p["registered"])
for i, cfg in enumerate(GRID):
    p = fit_pred_lgb(fit_tr, val, cfg); tune[f"lgb_{i}"] = rmse(val.cnt.values, p["casual"] + p["registered"])
print("tuning val RMSE", tune)
best_glm = min("AB", key=lambda w: tune[f"glm_{w}"])
best_cfg = GRID[int(np.argmin([tune[f"lgb_{i}"] for i in range(len(GRID))]))]
print("chosen", best_glm, best_cfg)

# ---- rolling origin over Jul-Dec 2012 ----
folds = [pd.Period(f"2012-{m:02d}", "M") for m in range(7, 13)]
arms = ["seasonal_naive", "glm", "glm_notrend", "glm_nointer", "lgb_poisson", "lgb_poisson_notrend", "lgb_cnt"]
out = {a: [] for a in arms}; test_parts = []; cover = []
for per in folds:
    tr = df[df.ym < per]; te = df[df.ym == per].copy(); test_parts.append(te)
    ms = fit_glm(tr, best_glm)
    P = dict(seasonal_naive=seasonal_naive(tr, te), glm=pred_glm(ms, te),
             glm_notrend=pred_glm(fit_glm(tr, "A_notrend"), te), glm_nointer=pred_glm(fit_glm(tr, "A_nointer"), te),
             lgb_poisson=fit_pred_lgb(tr, te, best_cfg), lgb_poisson_notrend=fit_pred_lgb(tr, te, best_cfg, NOTR))
    for a in arms[:-1]: out[a].append(P[a]["casual"] + P[a]["registered"])
    out["lgb_cnt"].append(lgb_model(best_cfg).fit(tr[FEATS], tr.cnt).predict(te[FEATS]))
    # 80% interval of the GLM on cnt: negative binomial, dispersion from training residuals; Poisson for contrast
    mu_tr = sum(np.asarray(ms[t].predict(tr)) for t in TYPES); mu = out["glm"][-1]
    alpha = max(float(np.sum((tr.cnt - mu_tr) ** 2 - mu_tr) / np.sum(mu_tr ** 2)), 1e-6)
    n = 1 / alpha

    def cov(n_, pr_):
        return float(((te.cnt >= nbinom.ppf(0.1, n_, pr_)) & (te.cnt <= nbinom.ppf(0.9, n_, pr_))).mean())

    cover.append(dict(month=str(per), alpha=alpha, coverage80_nb=cov(n, n / (n + mu)),
                      coverage80_poisson=cov(1e7, 1e7 / (1e7 + mu))))
    print(per, "done", round(time.time() - T0), "s")
te_all = pd.concat(test_parts); y = te_all.cnt.values
pred = {a: np.concatenate(out[a]) for a in arms}
pd.DataFrame(dict(instant=te_all.instant.values, hr=te_all.hr.values, y=y, **pred)).to_csv("results/predictions.csv", index=False)

# ---- metrics and paired day-block bootstrap ----
res = {a: metrics(y, pred[a]) for a in arms}
days = te_all.dteday.values; ud = np.unique(days); idx = {d: np.where(days == d)[0] for d in ud}


def boot(a, b, m, B=2000):
    f = dict(rmse=rmse, mae=mae)[m]; r = []
    for _ in range(B):
        ii = np.concatenate([idx[d] for d in RNG.choice(ud, len(ud))])
        r.append(f(y[ii], pred[a][ii]) / f(y[ii], pred[b][ii]))
    return dict(ratio=f(y, pred[a]) / f(y, pred[b]), lo=float(np.percentile(r, 2.5)), hi=float(np.percentile(r, 97.5)))


pairs = [("glm", "lgb_poisson"), ("glm", "lgb_cnt"), ("glm", "seasonal_naive"), ("lgb_poisson", "seasonal_naive"),
         ("glm_notrend", "glm"), ("glm_nointer", "glm"), ("lgb_poisson_notrend", "lgb_poisson")]
ratios = {f"{a}/{b}|{m}": boot(a, b, m) for a, b in pairs for m in ("rmse", "mae")}
blocks = {"night 0-5": range(0, 6), "am peak 7-9": range(7, 10), "midday 10-15": range(10, 16),
          "pm peak 16-19": range(16, 20), "evening 20-23": range(20, 24)}
hrs = te_all.hr.values
byhour = {k: {a: rmse(y[np.isin(hrs, list(v))], pred[a][np.isin(hrs, list(v))]) for a in ("glm", "lgb_poisson")}
          for k, v in blocks.items()}
byfold = {str(p): {a: rmse(te.cnt.values, out[a][i]) for a in ("glm", "lgb_poisson")}
          for i, (p, te) in enumerate(zip(folds, test_parts))}
nparams = dict(glm_per_type=int(len(fit_glm(df[df.ym < folds[0]], best_glm)["casual"].params)),
               lgb_leaves_x_trees_per_type=best_cfg["num_leaves"] * best_cfg["n_estimators"])
summary = dict(n_test_hours=int(len(y)), chosen_glm=best_glm, chosen_lgb=best_cfg, tuning=tune, metrics=res,
               ratios=ratios, by_hour_block_rmse=byhour, by_fold_rmse=byfold, interval_80=cover, recovery=rec,
               nparams=nparams, test_mean_cnt=float(y.mean()), compute_seconds=round(time.time() - T0, 1))
json.dump(summary, open("results/summary.json", "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("metrics", "ratios", "by_hour_block_rmse", "by_fold_rmse", "interval_80",
                                          "nparams", "compute_seconds")}, indent=1))
