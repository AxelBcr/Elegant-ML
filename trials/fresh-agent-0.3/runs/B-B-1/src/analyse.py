import json
import numpy as np, pandas as pd
from scipy.stats import poisson

RES = "results/"
B = 2000
rng = np.random.default_rng(12345)
df0 = pd.read_csv("data/raw/hour.csv")
wk = ((pd.to_datetime(df0.dteday) - pd.to_datetime(df0.dteday).min()).dt.days // 7).rename("week")
week_of = dict(zip(df0.instant, wk))


def wide(P):
    P = P.copy(); P["week"] = P.instant.map(week_of)
    return P


def metric_parts(y, mu):
    """sufficient per-row terms; metrics are functions of their block sums."""
    mu = np.clip(mu, 1e-6, None)
    dev = 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
    return np.c_[(y - mu) ** 2, np.abs(y - mu), (np.log1p(y) - np.log1p(mu)) ** 2, dev]


def finish(S, n):  # S = sums of the 4 columns
    return {"RMSE": float(np.sqrt(S[0] / n)), "MAE": float(S[1] / n), "RMSLE": float(np.sqrt(S[2] / n)),
            "Poisson_deviance": float(S[3] / n)}


def analyse(P, tag, ref="GBT"):
    P = wide(P)
    models = list(P.model.unique())
    weeks = np.sort(P.week.unique())
    idx = {w: np.where(P[P.model == ref].week.values == w)[0] for w in weeks}
    # per-model arrays aligned on the same row order (same test rows per model)
    parts, n_w = {}, np.array([len(idx[w]) for w in weeks])
    for m in models:
        q = P[P.model == ref][["instant"]].merge(P[P.model == m], on="instant", how="left") if False else None
        d = P[P.model == m].reset_index(drop=True)
        d_ref = P[P.model == ref].reset_index(drop=True)
        assert (d.instant.values == d_ref.instant.values).all()
        mp = metric_parts(d.cnt.values.astype(float), d.mu.values)
        parts[m] = np.array([mp[idx[w]].sum(axis=0) for w in weeks])  # (nweeks, 4)
    out = {"n_hours": int(n_w.sum()), "n_weeks": len(weeks), "models": {}}
    draws = rng.integers(0, len(weeks), size=(B, len(weeks)))
    nb = n_w[draws].sum(axis=1)
    names = ["RMSE", "MAE", "RMSLE", "Poisson_deviance"]
    def val(S, n, k):
        f = finish(S, n); return f[names[k]]
    for m in models:
        S = parts[m].sum(axis=0); pt = finish(S, n_w.sum())
        boot = np.array([[val(parts[m][d].sum(axis=0), nb[i], k) for k in range(4)] for i, d in enumerate(draws)])
        out["models"][m] = {"point": pt, "ci95": {names[k]: [float(np.percentile(boot[:, k], 2.5)), float(np.percentile(boot[:, k], 97.5))] for k in range(4)}}
        # ratio vs ref
    for m in models:
        if m == ref: continue
        r = {}
        for k, nm in enumerate(names):
            pt = val(parts[m].sum(axis=0), n_w.sum(), k) / val(parts[ref].sum(axis=0), n_w.sum(), k)
            bs = np.array([val(parts[m][d].sum(axis=0), nb[i], k) / val(parts[ref][d].sum(axis=0), nb[i], k) for i, d in enumerate(draws)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            assert lo <= pt <= hi, (m, nm, lo, pt, hi)
            r[nm] = {"ratio": float(pt), "ci95": [float(lo), float(hi)]}
        out.setdefault("ratio_vs_" + ref, {})[m] = r
    # extra ratios: G-I vs GBT_S, and vs trivial baselines (RMSE only)
    def ratio(a, b):
        pt = val(parts[a].sum(axis=0), n_w.sum(), 0) / val(parts[b].sum(axis=0), n_w.sum(), 0)
        bs = np.array([val(parts[a][d].sum(axis=0), nb[i], 0) / val(parts[b][d].sum(axis=0), nb[i], 0) for i, d in enumerate(draws)])
        lo, hi = np.percentile(bs, [2.5, 97.5]); assert lo <= pt <= hi
        return {"ratio": float(pt), "ci95": [float(lo), float(hi)]}
    out["RMSE_ratio_pairs"] = {f"{a}/{b}": ratio(a, b) for a, b in [
        ("GLM_I", "GBT_S"), ("GLM_R", "GBT_S"), ("GLM_I", "B0_trivial"), ("GLM_I", "B2_trivial"), ("GLM_R", "B0_trivial"),
        ("GLM_R", "B2_trivial"), ("GBT", "B0_trivial"), ("GBT", "B2_trivial"), ("GLM_I", "GLM_R"), ("GBT_S", "GBT"), ("GBT_D", "GBT")]}
    # decision on tolerance for R(RMSE)
    dec = {}
    for m in ("GLM_I", "GLM_M", "GLM_R"):
        r = out["ratio_vs_" + ref][m]["RMSE"]
        dec[m] = {}
        for tol in (1.05, 1.10, 1.20):
            dec[m][str(tol)] = "held" if r["ci95"][1] <= tol else ("refuted" if r["ci95"][0] > tol else "not established")
    out["decision_by_tolerance"] = dec
    # calibration: central 90% Poisson interval for cnt
    cal = {}
    for m in ("GLM_I", "GLM_R", "GBT"):
        d = P[P.model == m]
        lo = poisson.ppf(0.05, d.mu); hi = poisson.ppf(0.95, d.mu)
        cal[m] = {"coverage90": float(((d.cnt >= lo) & (d.cnt <= hi)).mean()),
                  "mean_var_over_mu_pearson": float((((d.cnt - d.mu) ** 2) / d.mu).mean())}
    out["calibration"] = cal
    # per-fold RMSE (descriptive)
    out["per_fold_rmse"] = {f: {m: float(np.sqrt(((g.cnt - g.mu) ** 2).mean())) for m, g in P[P.fold == f].groupby("model")} for f in P.fold.unique()}
    json.dump(out, open(RES + f"analysis_{tag}.json", "w"), indent=1)
    return out


a1 = analyse(pd.read_csv(RES + "pred_forward.csv"), "forward")
a2 = analyse(pd.read_csv(RES + "pred_randomcv.csv"), "randomcv")

# parameter stability: GLM_I and GLM_R coefficient spread across the 3 forward folds
info = json.load(open(RES + "fit_info_forward.json"))
stab = {}
for mdl in ("GLM_I", "GLM_R", "GLM_M"):
    for t in ("casual", "registered"):
        co = pd.DataFrame({f.split("|")[0]: pd.Series(info[f][t]["coef"]) for f in info if f.endswith("|" + mdl)})
        stab[f"{mdl}|{t}"] = {"n_coef": int(len(co) + 1),
                              "alpha_per_fold": [info[f][t]["alpha"] for f in info if f.endswith("|" + mdl)],
                              "median_abs_coef": float(co.abs().median(axis=1).median()),
                              "median_sd_across_folds": float(co.std(axis=1).median()),
                              "max_sd_across_folds": float(co.std(axis=1).max()),
                              "yr_coef": co.loc["yr"].round(3).to_dict(), "temp_coef": co.loc["temp"].round(3).to_dict()}
json.dump(stab, open(RES + "glm_stability.json", "w"), indent=1)
gb = {k: v for k, v in info.items() if k.endswith("|GBT")}
json.dump(gb, open(RES + "gbt_chosen_configs.json", "w"), indent=1)

print(json.dumps({k: a1[k] for k in ("n_hours", "ratio_vs_GBT")}, indent=0)[:200])
for m, v in a1["models"].items():
    print(m, {k: round(x, 2) for k, x in v["point"].items()})
for m, v in a1["ratio_vs_GBT"].items():
    print("fwd", m, v["RMSE"])
for m, v in a2["ratio_vs_GBT"].items():
    print("rcv", m, v["RMSE"])
print(a1["decision_by_tolerance"]); print(a2["decision_by_tolerance"])
print(a1["calibration"]); print(a2["calibration"])
print(a1["RMSE_ratio_pairs"])
print(a1["per_fold_rmse"])
