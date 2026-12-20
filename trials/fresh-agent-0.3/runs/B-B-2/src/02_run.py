"""Run every model and metric of PLAN.md. Output goes to results/."""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import poisson, nbinom
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
t0 = time.time()

df = pd.read_csv(ROOT / "data" / "hour.csv", parse_dates=["dteday"])
df["hr_wd"] = (df.hr.astype(str) + "_" + df.workingday.astype(str))
df["day"] = df.dteday.dt.strftime("%Y-%m-%d")
TARGETS = ["casual", "registered"]
GBT_FEATS = ["hr", "workingday", "holiday", "weekday", "season", "mnth", "yr", "weathersit",
             "temp", "atemp", "hum", "windspeed"]

# ---------- model families ----------
GLM_CONFIGS = [dict(inter=i, spline=s, cal=c) for i in (0, 1) for s in (0, 1) for c in ("season", "mnth")]


HRWD = [f"{h}_{w}" for h in range(24) for w in (0, 1)]


def _inter(X):
    """hr_wd one-hot x temp and x bad-weather (weathersit>=3)."""
    hw = np.asarray(X["hr_wd"], dtype=object)
    oh = (hw[:, None] == np.array(HRWD, dtype=object)[None, :]).astype(float)
    return np.hstack([oh * np.asarray(X["temp"], float)[:, None], oh * (np.asarray(X["weathersit"]) >= 3)[:, None]])


def make_rich(cfg):
    cats = ["hr", "workingday", "holiday", "weathersit", cfg["cal"], "hr_wd"]
    tf = [("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cats),
          ("num", StandardScaler(), ["yr"]),
          ("spl", SplineTransformer(n_knots=4, degree=3, extrapolation="constant"), ["temp", "hum", "windspeed"]),
          ("int", FunctionTransformer(_inter, feature_names_out=lambda tf, n: np.array([f"int{i}" for i in range(2 * len(HRWD))], dtype=object)), ["hr_wd", "temp", "weathersit"])]
    return Pipeline([("tf", ColumnTransformer(tf)), ("m", PoissonRegressor(alpha=cfg["alpha"], max_iter=3000))])


def make_glm(cfg):
    if "alpha" in cfg:
        return make_rich(cfg)
    cats = ["hr", "workingday", "holiday", "weathersit", cfg["cal"]] + (["hr_wd"] if cfg["inter"] else [])
    nums = ["hum", "windspeed", "yr"] + ([] if cfg["spline"] else ["temp"])
    tf = [("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cats),
          ("num", StandardScaler(), nums)]
    if cfg["spline"]:
        tf.append(("spl", SplineTransformer(n_knots=4, degree=3, extrapolation="constant"), ["temp"]))
    return Pipeline([("tf", ColumnTransformer(tf)), ("m", PoissonRegressor(alpha=1e-6, max_iter=2000))])


rs = np.random.RandomState(42)
RICH_CONFIGS = [dict(cal=c, alpha=a) for c in ("season", "mnth") for a in (1e-6, 1e-2)]
GBT24 = [dict(num_leaves=int(rs.choice([8, 16, 31, 63])), learning_rate=float(rs.choice([0.03, 0.05, 0.1])),
              n_estimators=int(rs.choice([200, 400, 800])), min_child_samples=int(rs.choice([10, 20, 50])),
              colsample_bytree=float(rs.uniform(0.7, 1.0))) for _ in range(24)]
GBT_CONFIGS = GBT24[:8]
CONFIGS = {"glm": GLM_CONFIGS, "rich": RICH_CONFIGS, "gbt": GBT_CONFIGS, "gbt24": GBT24}


def make_gbt(cfg, seed=0):
    return lgb.LGBMRegressor(objective="poisson", n_jobs=1, random_state=seed, verbose=-1, **cfg)


def fit_pred(family, cfg, tr, te, target, seed=0):
    if family in ("glm", "rich"):
        m = make_glm(cfg).fit(tr, tr[target])
        return m, m.predict(te)
    m = make_gbt(cfg, seed).fit(tr[GBT_FEATS], tr[target])
    return m, m.predict(te[GBT_FEATS])


def pdev(y, mu):
    y = np.asarray(y, float); mu = np.clip(np.asarray(mu, float), 1e-6, None)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return 2 * (t - (y - mu))


def select(family, tr, val_mask, target):
    """Fit every config on tr[~val_mask], score Poisson deviance on tr[val_mask]; return best cfg, val preds."""
    a, b = tr[~val_mask], tr[val_mask]
    cfgs = CONFIGS[family]
    best = None
    for k, c in enumerate(cfgs):
        _, p = fit_pred(family, c, a, b, target)
        d = pdev(b[target], p).mean()
        if best is None or d < best[0]:
            best = (d, k, p)
    return best[1], best[2], b[target].values, best[0]


# ---------- designs ----------
def folds_A():
    out = []
    for start, end in [("2012-05-01", "2012-07-01"), ("2012-07-01", "2012-09-01"),
                       ("2012-09-01", "2012-11-01"), ("2012-11-01", "2013-01-01")]:
        tr = df.dteday < start
        te = (df.dteday >= start) & (df.dteday < end)
        val = tr & (df.dteday >= pd.Timestamp(start) - pd.DateOffset(months=2))
        out.append((f"A:{start}", tr, te, val))
    return out


def folds_B():
    dom = df.dteday.dt.day
    tr, te = dom <= 19, dom >= 20
    val = tr & (dom >= 14)
    return [("B:day20+", tr, te, val)]


pred_rows, sel_log, coef_log, calib_rows, seed_rows = [], [], [], [], []
for design, folds in [("A", folds_A()), ("B", folds_B())]:
    for fname, trm, tem, valm in folds:
        tr, te = df[trm].reset_index(drop=True), df[tem].reset_index(drop=True)
        valm_tr = valm[trm].values
        out = pd.DataFrame({"idx": df.index[tem], "design": design, "fold": fname, "day": te.day,
                            "cnt": te.cnt, "casual": te.casual, "registered": te.registered})
        for t in TARGETS:
            # trivial baselines
            prof = tr.groupby("hr_wd")[t].mean()
            out[f"T1_{t}"] = te.hr_wd.map(prof).fillna(tr[t].mean()).values
            out[f"T2_{t}"] = tr[t].mean()
            for fam in (("glm", "rich", "gbt", "gbt24") if design == "A" else ("glm", "rich", "gbt")):
                k, vp, vy, vd = select(fam, tr, valm_tr, t)
                cfg = CONFIGS[fam][k]
                m, p = fit_pred(fam, cfg, tr, te, t)
                out[f"{fam}_{t}"] = p
                alpha = max(0.0, float(((vy - vp) ** 2 - vp).sum() / (vp ** 2).sum()))  # NB2 dispersion from val
                sel_log.append(dict(design=design, fold=fname, target=t, family=fam, config_index=k, config=cfg,
                                    val_deviance=float(vd), nb_alpha=alpha))
                # 90% predictive interval coverage on held-out hours
                y = te[t].values
                lo, hi = poisson.ppf(0.05, p), poisson.ppf(0.95, p)
                cov_p = float(((y >= lo) & (y <= hi)).mean())
                if alpha > 0:
                    n_ = 1 / alpha; pr = n_ / (n_ + p)
                    lo2, hi2 = nbinom.ppf(0.05, n_, pr), nbinom.ppf(0.95, n_, pr)
                    cov_nb = float(((y >= lo2) & (y <= hi2)).mean())
                else:
                    cov_nb = cov_p
                calib_rows.append(dict(design=design, fold=fname, target=t, family=fam, n=len(y),
                                       cov90_poisson=cov_p, cov90_negbin=cov_nb))
                if fam in ("glm", "rich"):
                    names = m.named_steps["tf"].get_feature_names_out()
                    co = dict(zip(names, m.named_steps["m"].coef_))
                    coef_log.append(dict(design=design, fold=fname, target=t, family=fam, n_params=int(len(names) + 1),
                                         yr=float(co["num__yr"]), hum=float(co.get("num__hum", np.nan)),
                                         windspeed=float(co.get("num__windspeed", np.nan))))
                if fam == "gbt" and design == "A":
                    for s in range(5):
                        _, ps = fit_pred("gbt", cfg, tr, te, t, seed=s)
                        out[f"gbtseed{s}_{t}"] = ps
        pred_rows.append(out)
        print(fname, "done", round(time.time() - t0, 1), "s", flush=True)

P = pd.concat(pred_rows, ignore_index=True)
for m in ["T1", "T2", "glm", "rich", "gbt", "gbt24"] + [f"gbtseed{s}" for s in range(5)]:
    if f"{m}_casual" in P:
        P[f"{m}_cnt"] = P[f"{m}_casual"] + P[f"{m}_registered"]
P.to_csv(RES / "predictions.csv", index=False)
pd.DataFrame(sel_log).to_json(RES / "selection.json", orient="records", indent=1)
pd.DataFrame(coef_log).to_csv(RES / "glm_coef_stability.csv", index=False)
pd.DataFrame(calib_rows).to_csv(RES / "calibration.csv", index=False)

# ---------- metrics with day-block bootstrap ----------
def day_stats(Q, y, pcol):
    mu = Q[pcol].values
    g = pd.DataFrame({"day": Q.day.values, "n": 1.0, "sse": (y - mu) ** 2, "sae": np.abs(y - mu),
                      "dev": pdev(y, mu), "sle": (np.log1p(np.clip(mu, 0, None)) - np.log1p(y)) ** 2})
    return g.groupby("day").sum()


def metrics_from(S):
    n = S["n"].sum()
    return dict(rmse=np.sqrt(S.sse.sum() / n), mae=S.sae.sum() / n, deviance=S.dev.sum() / n, rmsle=np.sqrt(S.sle.sum() / n))


def boot(Q, y, a, b_list, B=2000, seed=1):
    """Return point metrics for model a, and ratio a/b for each b, with 95% day-bootstrap intervals."""
    sa = day_stats(Q, y, a)
    days = sa.index
    nb = int(np.ceil(len(days) / 7))  # blocks of 7 consecutive test days
    blk = np.arange(len(days)) // 7
    bi = np.random.RandomState(seed).randint(0, nb, size=(B, nb))
    res = {}
    def agg(S, idx_):
        Sb = S.loc[days].groupby(blk).sum().values  # nb x 5
        arr = Sb[idx_].sum(axis=1)  # B x 5 (n, sse, sae, dev, sle) in column order
        n = arr[:, 0]
        return {"rmse": np.sqrt(arr[:, 1] / n), "mae": arr[:, 2] / n, "deviance": arr[:, 3] / n, "rmsle": np.sqrt(arr[:, 4] / n)}
    A_b = agg(sa, bi)
    pa = metrics_from(sa)
    res[a] = {k: dict(point=float(pa[k]), lo=float(np.percentile(A_b[k], 2.5)), hi=float(np.percentile(A_b[k], 97.5))) for k in pa}
    for b in b_list:
        sb = day_stats(Q, y, b)
        B_b = agg(sb, bi)
        pb = metrics_from(sb)
        res[b] = {k: dict(point=float(pb[k]), lo=float(np.percentile(B_b[k], 2.5)), hi=float(np.percentile(B_b[k], 97.5))) for k in pb}
        for k in pa:
            r = A_b[k] / B_b[k]
            pt = pa[k] / pb[k]
            lo, hi = float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))
            assert lo <= pt <= hi, (a, b, k, lo, pt, hi)
            res[f"ratio_{a}_over_{b}"] = res.get(f"ratio_{a}_over_{b}", {})
            res[f"ratio_{a}_over_{b}"][k] = dict(point=float(pt), lo=lo, hi=hi)
    return res


M = {}
for design in ["A", "B"]:
    Q = P[P.design == design].reset_index(drop=True)
    M[design] = {"n_hours": int(len(Q)), "n_days": int(Q.day.nunique())}
    for tgt in ["cnt", "casual", "registered"]:
        M[design][tgt] = boot(Q, Q[tgt].values, f"glm_{tgt}", [f"gbt_{tgt}", f"rich_{tgt}", f"T1_{tgt}", f"T2_{tgt}"] + ([f"gbt24_{tgt}"] if design == "A" else []))
        # also the GBT against the trivial baseline, for context
        extra = [(f"gbt_{tgt}", [f"T1_{tgt}"]), (f"rich_{tgt}", [f"gbt_{tgt}"])]
        if design == "A":
            extra.append((f"rich_{tgt}", [f"gbt24_{tgt}"]))
        for a_, bl in extra:
            M[design][tgt].update({k: v for k, v in boot(Q, Q[tgt].values, a_, bl).items() if k.startswith("ratio_")})
# per fold point metrics (no interval; folds are 2 months each)
pf = []
for (d, f), Q in P.groupby(["design", "fold"]):
    for m in ["T1", "T2", "glm", "rich", "gbt"] + (["gbt24"] if d == "A" else []):
        S = day_stats(Q.reset_index(drop=True), Q["cnt"].values, f"{m}_cnt")
        pf.append(dict(design=d, fold=f, model=m, n=int(len(Q)), **metrics_from(S)))
pd.DataFrame(pf).to_csv(RES / "per_fold_metrics.csv", index=False)

# GBT seed spread, design A
Q = P[P.design == "A"]
sp = [float(np.sqrt(((Q.cnt - Q[f"gbtseed{s}_cnt"]) ** 2).mean())) for s in range(5)]
M["gbt_seed_rmse_designA"] = dict(values=sp, min=min(sp), max=max(sp), std=float(np.std(sp, ddof=1)))
M["runtime_seconds"] = round(time.time() - t0, 1)
json.dump(M, open(RES / "metrics.json", "w"), indent=1)
print(json.dumps({k: M["A"]["cnt"][k] for k in M["A"]["cnt"] if k.startswith("ratio_glm")}, indent=1))
print("runtime", M["runtime_seconds"])
