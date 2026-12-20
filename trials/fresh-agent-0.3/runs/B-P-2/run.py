"""All results of the case. One thread. Usage: uv run python run.py"""
import itertools, json, time, warnings
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
warnings.filterwarnings("ignore")
T0 = time.time(); RNG = np.random.default_rng(0)
df = pd.read_csv("data/hour.csv", parse_dates=["dteday"])
df["t"] = (df.dteday - df.dteday.min()).dt.days.astype(float)
df["ym"] = df.dteday.dt.to_period("M")
FEATS = ["hr", "workingday", "weekday", "holiday", "season", "weathersit", "temp", "atemp", "hum", "windspeed", "t"]
FOLDS = [pd.Period("2012-%02d" % m) for m in range(7, 13)]
GLM_F = ("%s ~ C(hr):C(workingday) + C(weekday) + C(holiday) + C(season) + C(weathersit)"
         " + bs(temp, df=4, lower_bound=0, upper_bound=1)"
         " + bs(hum, df=3, lower_bound=0, upper_bound=1) + bs(windspeed, df=3, lower_bound=0, upper_bound=1) + t")
GLM_NOT = GLM_F.replace(" + t", "")

def glm(tr, te, y, f=GLM_F):
    m = smf.glm(f % y, tr, family=sm.families.Poisson()).fit()
    phi = float(((tr[y] - m.mu) ** 2 / m.mu).sum() / m.df_resid)
    return np.asarray(m.predict(te)), phi, len(m.params)

def gbt(tr, te, y, p):
    m = HGB(loss="poisson", random_state=0, **p).fit(tr[FEATS], tr[y])
    return m.predict(te[FEATS])

# --- GBT hyperparameters: grid on last 2 months of fold-1 train set only
tr1 = df[df.ym < FOLDS[0]]; cut = FOLDS[0] - 2
a, b = tr1[tr1.ym < cut], tr1[tr1.ym >= cut]
grid = [dict(learning_rate=lr, max_leaf_nodes=nl, max_iter=it, min_samples_leaf=20)
        for lr, nl, it in itertools.product([0.05, 0.1], [8, 31], [150, 400])]
rm = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
sc = [(rm(b.cnt, gbt(a, b, "casual", p) + gbt(a, b, "registered", p)), i) for i, p in enumerate(grid)]
BEST = grid[min(sc)[1]]
DEFAULT = dict(min_samples_leaf=20)  # sklearn defaults otherwise (lr .1, 31 leaves, 100 iters)
pd.DataFrame([{**p, "val_rmse_total": s} for (s, _), p in zip(sc, grid)]).to_csv("results/gbt_grid.csv", index=False)

preds, npar = [], {}
for f in FOLDS:
    tr, te = df[df.ym < f], df[df.ym == f]
    out = te[["instant", "dteday", "hr", "cnt", "casual", "registered"]].copy(); out["fold"] = str(f)
    pc, phc, k1 = glm(tr, te, "casual"); pr, phr, k2 = glm(tr, te, "registered")
    out["glm_sep"] = pc + pr; npar["glm_sep"] = k1 + k2
    out["glm_c"], out["glm_r"] = pc, pr
    pt, pht, k3 = glm(tr, te, "cnt"); out["glm_tot"] = pt; npar["glm_tot"] = k3
    nc, _, _ = glm(tr, te, "casual", GLM_NOT); nr, _, _ = glm(tr, te, "registered", GLM_NOT)
    out["glm_sep_notrend"] = nc + nr
    out["gbt_c"] = gbt(tr, te, "casual", BEST); out["gbt_r"] = gbt(tr, te, "registered", BEST)
    out["gbt_sep"] = out.gbt_c + out.gbt_r
    out["gbt_tot"] = gbt(tr, te, "cnt", BEST)
    out["gbt_default"] = gbt(tr, te, "casual", DEFAULT) + gbt(tr, te, "registered", DEFAULT)
    prof = tr.groupby(["hr", "workingday"]).cnt.mean().rename("p").reset_index()
    out["profile"] = te.merge(prof, on=["hr", "workingday"], how="left").p.values
    out["phi_c"], out["phi_r"] = phc, phr
    preds.append(out)
P = pd.concat(preds, ignore_index=True); P.to_csv("results/predictions.csv", index=False)
MODELS = ["glm_sep", "glm_tot", "glm_sep_notrend", "gbt_sep", "gbt_tot", "gbt_default", "profile"]

def dev(y, mu):
    mu = np.maximum(np.asarray(mu, float), 1e-6); y = np.asarray(y, float)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0)
    return float(np.mean(2 * (t - (y - mu))))
def metrics(d, m):
    y, p = d.cnt.values, d[m].values
    return dict(rmse=rm(y, p), mae=float(np.mean(np.abs(y - p))), poisson_deviance=dev(y, p),
                rmsle=float(np.sqrt(np.mean((np.log1p(y) - np.log1p(np.maximum(p, 0))) ** 2))))
M = pd.DataFrame({m: metrics(P, m) for m in MODELS}).T; M.to_csv("results/metrics_pooled.csv")
PF = pd.DataFrame([{"fold": f, "model": m, **metrics(g, m)} for f, g in P.groupby("fold") for m in MODELS])
PF.to_csv("results/metrics_by_fold.csv", index=False)

# --- day-block paired bootstrap of the test days
days = P.dteday.values; ud = np.unique(days); idx = {d: np.where(days == d)[0] for d in ud}
y = P.cnt.values; E = {m: (y - P[m].values) ** 2 for m in MODELS}
B = 2000; boot = {m: np.empty(B) for m in MODELS}
for i in range(B):
    ii = np.concatenate([idx[d] for d in RNG.choice(ud, len(ud))])
    for m in MODELS: boot[m][i] = np.sqrt(E[m][ii].mean())
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
R = {"rmse_ci95": {m: ci(boot[m]) for m in MODELS}, "ratio_rmse_vs_gbt_sep": {}}
for m in MODELS:
    R["ratio_rmse_vs_gbt_sep"][m] = dict(point=float(M.loc[m, "rmse"] / M.loc["gbt_sep", "rmse"]), ci95=ci(boot[m] / boot["gbt_sep"]))
R["glm_sep_vs_gbt_default"] = dict(point=float(M.loc["glm_sep", "rmse"] / M.loc["gbt_default", "rmse"]), ci95=ci(boot["glm_sep"] / boot["gbt_default"]))
pk = P.hr.isin([7, 8, 9, 16, 17, 18, 19]); R["rmse_peak_hours"] = {m: metrics(P[pk], m)["rmse"] for m in ["glm_sep", "gbt_sep"]}
R["rmse_offpeak_hours"] = {m: metrics(P[~pk], m)["rmse"] for m in ["glm_sep", "gbt_sep"]}
R["component_rmse"] = {"casual": {"glm": rm(P.casual, P.glm_c), "gbt": rm(P.casual, P.gbt_c)},
                       "registered": {"glm": rm(P.registered, P.glm_r), "gbt": rm(P.registered, P.gbt_r)}}
# nominal 90% intervals for cnt from GLM: Poisson vs overdispersed NB (var = phi*mu, phi = train Pearson)
mu = P.glm_sep.values; phi = (P.phi_c * P.glm_c + P.phi_r * P.glm_r).values / mu
R["coverage90_poisson"] = float(np.mean((y >= stats.poisson.ppf(0.05, mu)) & (y <= stats.poisson.ppf(0.95, mu))))
ph = np.maximum(phi, 1.0001); n = mu / (ph - 1); pp = n / (n + mu)
R["coverage90_negbin_phi_from_train"] = float(np.mean((y >= stats.nbinom.ppf(0.05, n, pp)) & (y <= stats.nbinom.ppf(0.95, n, pp))))
R["mean_train_phi_casual_registered"] = [float(P.phi_c.mean()), float(P.phi_r.mean())]
R["n_params"] = npar; R["gbt_best"] = BEST; R["n_test_hours"] = int(len(P)); R["n_test_days"] = int(len(ud))
R["runtime_s"] = time.time() - T0
json.dump(R, open("results/summary.json", "w"), indent=1)
print(M.round(3)); print(json.dumps(R, indent=1))
