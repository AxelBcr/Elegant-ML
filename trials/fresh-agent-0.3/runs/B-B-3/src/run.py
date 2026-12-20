"""Run all model comparisons. Usage: uv run python src/run.py data_raw
Writes results/*.csv|json. One CPU thread."""
import sys, time, json, warnings
from ast import literal_eval
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

warnings.filterwarnings("ignore")
T0 = time.time()
D = pd.read_csv(sys.argv[1] + "/hour.csv", parse_dates=["dteday"])
D["t"] = (D.dteday - pd.Timestamp("2011-01-01")).dt.days / 365.0
D["day"] = D.dteday.dt.strftime("%Y-%m-%d")
D["hr_wd"] = D.hr.astype(str) + "_" + D.workingday.astype(str)
D["hr_wd_s"] = D.hr_wd + "_" + D.season.astype(str)
D["week"] = (D.dteday - pd.Timestamp("2011-01-01")).dt.days // 7
D["hr_wk"] = D.hr.astype(str) + "_" + D.weekday.astype(str)
TARGETS = ["casual", "registered"]
GBM_FEATS = ["hr", "workingday", "weekday", "holiday", "season", "mnth", "weathersit",
             "temp", "atemp", "hum", "windspeed", "t"]

def pdev(y, mu):
    mu = np.maximum(mu, 1e-9)
    return float(np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))))

# ---------------- models ----------------
GLM_GRID = [dict(alpha=a, spline=s, dt=dt) for a in [0, 1e-4, 1e-3, 1e-2, 1e-1]
            for s in [False, True] for dt in ["hr_wd", "hr_wk"]]
rng = np.random.default_rng(42)
GBM_SPACE = dict(num_leaves=[8, 16, 31, 63], min_child_samples=[10, 20, 50], n_estimators=[150, 300, 500],
                 colsample_bytree=[0.7, 1.0], reg_lambda=[0, 1, 10])
GBM_GRID = [{k: v[rng.integers(len(v))] for k, v in GBM_SPACE.items()} for _ in range(20)]

def glm_fit(tr, y, cfg, trend=True):
    cats = [cfg["dt"], "season", "weathersit"]
    lin = ["hum", "windspeed"] + (["t"] if trend else [])
    parts = [("c", OneHotEncoder(handle_unknown="ignore"), cats), ("l", StandardScaler(), lin)]
    parts.append(("s", SplineTransformer(n_knots=4, degree=3), ["temp"]) if cfg["spline"]
                 else ("l2", StandardScaler(), ["temp"]))
    m = make_pipeline(ColumnTransformer(parts), PoissonRegressor(alpha=cfg["alpha"], max_iter=2000))
    return m.fit(tr, y)

def gbm_fit(tr, y, cfg, seed=0, trend=True, obj="poisson"):
    f = GBM_FEATS if trend else [c for c in GBM_FEATS if c != "t"]
    m = lgb.LGBMRegressor(objective=obj, learning_rate=0.08, subsample=0.8, subsample_freq=1,
                          n_jobs=1, random_state=seed, verbose=-1, **cfg)
    m.fit(tr[f], y)
    return lambda d: m.predict(d[f])

def glm_pred(m): return lambda d: m.predict(d)

def tune_and_fit(kind, tr, inner_tr, inner_val, trend=True):
    """Pick best of 20 configs on inner validation (Poisson deviance), refit on full tr. Returns preds fns, cfgs."""
    fns, cfgs = {}, {}
    grid = GLM_GRID if kind == "glm" else GBM_GRID
    for tg in TARGETS:
        best, bc = np.inf, None
        for cfg in grid:
            if kind == "glm":
                mu = glm_fit(inner_tr, inner_tr[tg], cfg, trend).predict(inner_val)
            else:
                mu = gbm_fit(inner_tr, inner_tr[tg], cfg, 0, trend)(inner_val)
            s = pdev(inner_val[tg].values, mu)
            if s < best: best, bc = s, cfg
        cfgs[tg] = bc
        fns[tg] = (glm_pred(glm_fit(tr, tr[tg], bc, trend)) if kind == "glm" else gbm_fit(tr, tr[tg], bc, 0, trend))
    return fns, cfgs

def trivial(tr, te):
    out = {}
    for tg in TARGETS:
        cell = tr.groupby("hr_wd")[tg].mean()
        out[tg] = te.hr_wd.map(cell).fillna(tr[tg].mean()).values
    return out

# ---------------- splits ----------------
def rolling_folds():
    blocks = [("2012-01-01", "2012-03-01"), ("2012-03-01", "2012-05-01"), ("2012-05-01", "2012-07-01"),
              ("2012-07-01", "2012-09-01"), ("2012-09-01", "2012-11-01"), ("2012-11-01", "2013-01-01")]
    for a, b in blocks:
        tr = D[D.dteday < a]; te = D[(D.dteday >= a) & (D.dteday < b)]
        cut = pd.Timestamp(a) - pd.DateOffset(months=3)
        yield tr, te, tr[tr.dteday < cut], tr[tr.dteday >= cut]

def random_folds(k=4):
    days = D.day.unique(); r = np.random.default_rng(0); r.shuffle(days)
    for i in range(k):
        te_days = set(days[i::k]); te = D[D.day.isin(te_days)]; tr = D[~D.day.isin(te_days)]
        trd = tr.day.unique(); r2 = np.random.default_rng(100 + i)
        val = set(r2.choice(trd, size=int(0.2 * len(trd)), replace=False))
        yield tr, te, tr[~tr.day.isin(val)], tr[tr.day.isin(val)]

def nb_alpha(y, mu):
    return max(float(np.sum((y - mu) ** 2 - mu) / np.sum(mu ** 2)), 1e-6)

def run_split(name, folds, with_extras):
    rows, extra = [], {"cfg": [], "coef": []}
    for fi, (tr, te, itr, iva) in enumerate(folds):
        base = te[["instant", "day", "week", "cnt", "casual", "registered"]].copy(); base["fold"] = fi
        preds = {}
        t1 = trivial(tr, te); preds["trivial_hr_workingday"] = t1
        preds["trivial_global"] = {tg: np.full(len(te), tr[tg].mean()) for tg in TARGETS}
        specs = {"glm_tuned": ("glm", True), "gbm_tuned": ("gbm", True)}
        if with_extras: specs.update({"glm_tuned_notrend": ("glm", False), "gbm_tuned_notrend": ("gbm", False)})
        for nm, (kind, trend) in specs.items():
            fns, cfgs = tune_and_fit(kind, tr, itr, iva, trend)
            preds[nm] = {tg: fns[tg](te) for tg in TARGETS}
            if nm in ("glm_tuned", "gbm_tuned"): extra["cfg"].append(dict(split=name, fold=fi, model=nm, **{tg: str(cfgs[tg]) for tg in TARGETS}))
            if nm == "glm_tuned" and with_extras:
                for tg in TARGETS:
                    pipe = fns[tg].__closure__[0].cell_contents  # fitted pipeline
                    names = pipe[0].get_feature_names_out(); co = pipe[1].coef_
                    extra["coef"].append(pd.DataFrame(dict(fold=fi, target=tg, name=names, coef=co)))
                # NB / Poisson intervals from the GLM
                for tg in TARGETS:
                    pipe = fns[tg].__closure__[0].cell_contents
                    a = nb_alpha(tr[tg].values, pipe.predict(tr))
                    extra.setdefault("alpha", []).append(dict(fold=fi, target=tg, nb_alpha=a))
        if with_extras:
            # as-specified (untuned) GLM
            spec = dict(alpha=0, spline=False, dt="hr_wd")
            preds["glm_asspecified"] = {tg: glm_fit(tr, tr[tg], spec).predict(te) for tg in TARGETS}
            # seeds for GBM spread: refit with tuned config, seeds 1,2
            preds["glm_inter"] = {tg: glm_fit(tr, tr[tg], dict(alpha=1e-3, spline=True, dt="hr_wd_s")).predict(te) for tg in TARGETS}
            cg = {c["model"]: c for c in extra["cfg"] if c["fold"] == fi and c["split"] == name}["gbm_tuned"]
            preds["gbm_l2"] = {tg: gbm_fit(tr, tr[tg], literal_eval(cg[tg]), 0, True, "regression")(te) for tg in TARGETS}
        for nm, p in preds.items():
            base[f"mu_casual__{nm}"] = p["casual"]; base[f"mu_registered__{nm}"] = p["registered"]
        rows.append(base)
        print(name, "fold", fi, f"{time.time()-T0:.0f}s", flush=True)
    return pd.concat(rows, ignore_index=True), extra

# ---------------- scoring ----------------
def metrics(y, mu_c, mu_r, yc, yr):
    mu = mu_c + mu_r
    return dict(RMSE=float(np.sqrt(np.mean((y - mu) ** 2))), MAE=float(np.mean(np.abs(y - mu))),
                RMSLE=float(np.sqrt(np.mean((np.log1p(y) - np.log1p(mu)) ** 2))),
                DEV=pdev(y, mu))

def model_names(P): return sorted({c.split("__")[1] for c in P.columns if c.startswith("mu_casual__")})

def score_table(P):
    out = []
    for nm in model_names(P):
        out.append(dict(model=nm, **metrics(P.cnt.values, P[f"mu_casual__{nm}"].values, P[f"mu_registered__{nm}"].values, P.casual.values, P.registered.values)))
    return pd.DataFrame(out)

def boot_ratio(P, a, b, B=2000, seed=7):
    """Day-block bootstrap of metric ratio a/b (paired)."""
    r = np.random.default_rng(seed)
    days, inv = np.unique(P.week.values, return_inverse=True)
    y = P.cnt.values
    ma = (P[f"mu_casual__{a}"] + P[f"mu_registered__{a}"]).values
    mb = (P[f"mu_casual__{b}"] + P[f"mu_registered__{b}"]).values
    nd = len(days)
    def stats_(w):  # w: per-day multiplicity
        wr = w[inv]; n = wr.sum()
        out = {}
        for nm, m in (("a", ma), ("b", mb)):
            e = y - m
            out[nm] = dict(RMSE=np.sqrt((wr * e ** 2).sum() / n), MAE=(wr * np.abs(e)).sum() / n,
                           RMSLE=np.sqrt((wr * (np.log1p(y) - np.log1p(m)) ** 2).sum() / n),
                           DEV=(wr * 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / np.maximum(m, 1e-9)), 0) - (y - m))).sum() / n)
        return {k: out["a"][k] / out["b"][k] for k in out["a"]}
    pt = stats_(np.ones(nd))
    bs = [stats_(np.bincount(r.integers(0, nd, nd), minlength=nd).astype(float)) for _ in range(B)]
    res = []
    for k in pt:
        v = np.array([s[k] for s in bs]); lo, hi = np.percentile(v, [2.5, 97.5])
        res.append(dict(a=a, b=b, metric=k, ratio=pt[k], lo=lo, hi=hi, contains_point=bool(lo <= pt[k] <= hi)))
    return res

def coverage(P, extra, level=0.9):
    """Coverage of central level interval for casual and registered separately, Poisson and NB (alpha from training)."""
    al = pd.DataFrame(extra["alpha"]); res = []
    for tg in TARGETS:
        mu = P[f"mu_{tg}__glm_tuned"].values; y = P[tg].values
        a = P.fold.map(al[al.target == tg].set_index("fold").nb_alpha).values
        q = [(1 - level) / 2, 1 - (1 - level) / 2]
        lo_p, hi_p = stats.poisson.ppf(q[0], mu), stats.poisson.ppf(q[1], mu)
        n = 1 / a; p = n / (n + mu)
        lo_n, hi_n = stats.nbinom.ppf(q[0], n, p), stats.nbinom.ppf(q[1], n, p)
        res.append(dict(target=tg, level=level, poisson_cov=float(np.mean((y >= lo_p) & (y <= hi_p))),
                        nb_cov=float(np.mean((y >= lo_n) & (y <= hi_n))),
                        mean_poisson_width=float(np.mean(hi_p - lo_p)), mean_nb_width=float(np.mean(hi_n - lo_n)),
                        median_nb_alpha=float(np.median(a))))
    return res

# ---------------- main ----------------
R = {}
P_roll, ex_roll = run_split("rolling", rolling_folds(), True)
P_roll.to_csv("results/predictions_rolling.csv", index=False)

# GBM seed spread: refit with tuned configs, seeds 1,2, over rolling folds
cfgs = pd.DataFrame(ex_roll["cfg"]); seed_rows = []
for sd in (0, 1, 2):
    parts = []
    for fi, (tr, te, itr, iva) in enumerate(rolling_folds()):
        c = cfgs[(cfgs.model == "gbm_tuned") & (cfgs.fold == fi)].iloc[0]
        parts.append(sum(gbm_fit(tr, tr[tg], literal_eval(c[tg]), sd)(te) for tg in TARGETS))
    mu = np.concatenate(parts)
    seed_rows.append(dict(seed=sd, RMSE=float(np.sqrt(np.mean((P_roll.cnt.values - mu) ** 2)))))
pd.DataFrame(seed_rows).to_csv("results/gbm_seed_spread_rolling.csv", index=False)

P_rand, ex_rand = run_split("random_day", random_folds(), False)
P_rand.to_csv("results/predictions_random.csv", index=False)

score_table(P_roll).to_csv("results/scores_rolling.csv", index=False)
score_table(P_rand).to_csv("results/scores_random.csv", index=False)
pd.DataFrame(ex_roll["cfg"] + ex_rand["cfg"]).to_csv("results/chosen_configs.csv", index=False)
pd.concat(ex_roll["coef"]).to_csv("results/glm_coefs_rolling.csv", index=False)
pd.DataFrame(ex_roll["alpha"]).to_csv("results/nb_alpha_rolling.csv", index=False)

comp = []
for sp, P in (("rolling", P_roll), ("random_day", P_rand)):
    for a, b in (("glm_tuned", "gbm_tuned"), ("glm_asspecified", "gbm_tuned"), ("gbm_tuned", "trivial_hr_workingday"),
                 ("glm_tuned", "trivial_hr_workingday"), ("glm_tuned_notrend", "gbm_tuned_notrend"), ("glm_inter", "gbm_tuned"), ("glm_tuned", "gbm_l2"), ("gbm_l2", "gbm_tuned")):
        if f"mu_casual__{a}" in P and f"mu_casual__{b}" in P:
            comp += [dict(split=sp, **r) for r in boot_ratio(P, a, b)]
    if sp == "rolling":
        comp += [dict(split="rolling_excl_fold0", **r) for r in boot_ratio(P[P.fold > 0].reset_index(drop=True), "glm_tuned", "gbm_tuned")]
pd.DataFrame(comp).to_csv("results/ratios_bootstrap.csv", index=False)

pf = []
for sp, P in (("rolling", P_roll), ("random_day", P_rand)):
    for f, g in P.groupby("fold"):
        s = score_table(g.reset_index(drop=True)).set_index("model")
        pf.append(dict(split=sp, fold=f, **{f"RMSE_{m}": s.loc[m, "RMSE"] for m in ("glm_tuned", "gbm_tuned")},
                       ratio_RMSE=s.loc["glm_tuned", "RMSE"] / s.loc["gbm_tuned", "RMSE"]))
pd.DataFrame(pf).to_csv("results/per_fold_ratio.csv", index=False)

pd.DataFrame(coverage(P_roll, ex_roll, 0.9) + coverage(P_roll, ex_roll, 0.8)).to_csv("results/interval_coverage_rolling.csv", index=False)

cf = pd.concat(ex_roll["coef"])
w = cf.pivot_table(index=["target", "name"], columns="fold", values="coef")
sign_stable = ((w > 0).all(axis=1) | (w < 0).all(axis=1) | (w.abs() < 1e-8).all(axis=1))
stab = dict(n_coef_per_target=int(len(w) // 2 + 0), n_coef_rows=int(len(w)),
            share_sign_stable=float(sign_stable.mean()),
            median_range_over_abs_mean=float(((w.max(axis=1) - w.min(axis=1)) / w.abs().mean(axis=1).clip(lower=1e-6)).median()))
stab["median_range_hr_wd_coefs"] = float((w.loc[w.index.get_level_values(1).str.contains("_")].pipe(
    lambda x: x.max(axis=1) - x.min(axis=1))).median())
json.dump(stab, open("results/glm_param_stability.json", "w"), indent=1)
json.dump(dict(total_cpu_seconds=time.time() - T0), open("results/compute.json", "w"))
print("done", time.time() - T0)
