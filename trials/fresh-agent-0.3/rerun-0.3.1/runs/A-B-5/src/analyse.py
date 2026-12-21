"""Metrics, cluster-bootstrap intervals, claim decisions. Reads results/*.csv, writes results/summary.json and tables."""
import json
import numpy as np, pandas as pd

df = pd.read_csv("data/concrete.csv")
df.columns = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age", "y"]
comp = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine"]
groups = df.groupby(comp).ngroup().to_numpy(); G = groups.max() + 1
y = df["y"].to_numpy(); age = df["age"].to_numpy()
oof = pd.read_csv("results/oof_predictions.csv")
MODELS = ["mean", "ridge", "lgbm", "lgbm_wca", "e1", "e2", "e3"]
B = 2000
rng = np.random.RandomState(123)
BOOT = rng.randint(0, G, size=(B, G))          # same resampled recipes for every statistic/model
W = np.stack([np.bincount(b, minlength=G) for b in BOOT]).astype(float)   # B x G recipe weights

def per_row(split):
    """Return dict model -> (pred averaged over repeats per row, squared error avg over repeats, abs error avg over repeats)."""
    o = oof[oof.split == split]; out = {}
    for m in MODELS:
        om = o[o.model == m].copy()
        om["se"] = (om.pred.to_numpy() - y[om.row.to_numpy()]) ** 2
        om["ae"] = np.abs(om.pred.to_numpy() - y[om.row.to_numpy()])
        a = om.groupby("row")[["se", "ae", "pred"]].mean().sort_index()
        assert len(a) == len(y)
        out[m] = a
    return out

def gsum(v, mask):
    return np.bincount(groups[mask], weights=v[mask], minlength=G), np.bincount(groups[mask], minlength=G).astype(float)

def rmse_boot(se, mask):
    s, n = gsum(se, mask)
    point = np.sqrt(s.sum() / n.sum())
    bs = np.sqrt((W @ s) / (W @ n))
    return point, bs

def ci(point, bs):
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "point_inside": bool(lo <= point <= hi)}

S = {}
for split in ["grouped", "random"]:
    R = per_row(split); S[split] = {}
    for sub_name, mask in [("all", np.ones(len(y), bool)), ("age28", age == 28),
                           ("age<=7", age <= 7), ("age14-28", (age >= 14) & (age <= 28)), ("age>=56", age >= 56)]:
        d = {"n_rows": int(mask.sum())}
        pts, bss = {}, {}
        for m in MODELS:
            se = R[m].se.to_numpy(); pts[m], bss[m] = rmse_boot(se, mask)
            ae = R[m].ae.to_numpy()
            d[m] = {"rmse": ci(pts[m], bss[m]), "mae": float(ae[mask].mean()),
                    "r2": float(1 - R[m].se.to_numpy()[mask].sum() / ((y[mask] - y[mask].mean()) ** 2).sum())}
        ratios = {}
        for m in MODELS:
            if m == "lgbm": continue
            ratios[f"{m}/lgbm"] = ci(pts[m] / pts["lgbm"], bss[m] / bss["lgbm"])
        for m in ["e1", "e2", "e3"]:
            ratios[f"{m}/lgbm_wca"] = ci(pts[m] / pts["lgbm_wca"], bss[m] / bss["lgbm_wca"])
            ratios[f"{m}-mean_diff_MPa"] = ci(pts[m] - pts["mean"], bss[m] - bss["mean"])
        ratios["lgbm_wca/lgbm"] = ci(pts["lgbm_wca"] / pts["lgbm"], bss["lgbm_wca"] / bss["lgbm"])
        d["ratios"] = ratios
        S[split][sub_name] = d

# tolerance table for headline (grouped, all rows) and 28-day subset
tol = {}
for sub in ["all", "age28"]:
    for num in ["e1", "e2", "e3", "ridge", "lgbm_wca"]:
        r = S["grouped"][sub]["ratios"][f"{num}/lgbm"]
        tol[f"{sub}:{num}/lgbm"] = {t: ("holds" if r["hi"] <= 1 + t else "fails" if r["lo"] > 1 + t else "undecided")
                                   for t in (0.05, 0.10, 0.25)} | {"ratio": r}
for num in ["e1", "e2", "e3"]:
    r = S["grouped"]["all"]["ratios"][f"{num}/lgbm_wca"]
    tol[f"all:{num}/lgbm_wca"] = {t: ("holds" if r["hi"] <= 1 + t else "fails" if r["lo"] > 1 + t else "undecided")
                                 for t in (0.05, 0.10, 0.25)} | {"ratio": r}
S["decisions"] = {k: {str(a): b for a, b in v.items()} for k, v in tol.items()}

# C5 parameter stability
fp = pd.read_csv("results/fold_params.csv"); fp = fp[fp.split == "grouped"]
names = {"e1": ["A", "B", "g"], "e2": ["A", "B", "tau"], "e3": ["A", "B", "tau", "kS", "kF"]}
stab = {}
for m, nm in names.items():
    sub = fp[fp.model == m]
    stab[m] = {n: {"mean": float(sub[f"p{i}"].mean()), "sd": float(sub[f"p{i}"].std()),
                   "cv": float(sub[f"p{i}"].std() / abs(sub[f"p{i}"].mean())), "min": float(sub[f"p{i}"].min()), "max": float(sub[f"p{i}"].max())}
               for i, n in enumerate(nm)}
    if m == "e3":   # bound hits
        stab[m]["kS_at_bound_share"] = float(((sub.p3 < 1e-6) | (sub.p3 > 2 - 1e-6)).mean())
        stab[m]["kF_at_bound_share"] = float(((sub.p4 < 1e-6) | (sub.p4 > 2 - 1e-6)).mean())
S["param_stability_grouped_15_refits"] = stab

# C6 coverage (fold level and age bins)
cov = pd.read_csv("results/interval_coverage.csv")
S["coverage"] = {}
for split in ["grouped", "random"]:
    c = cov[cov.split == split]; S["coverage"][split] = {}
    o = oof[oof.split == split].merge(c[["split", "rep", "fold", "model", "q90"]], on=["split", "rep", "fold", "model"])
    o["age"] = age[o.row.to_numpy()]; o["covered"] = np.abs(o.pred - y[o.row.to_numpy()]) <= o.q90
    for m in MODELS:
        om = o[o.model == m]
        S["coverage"][split][m] = {
            "mean_coverage": float(c[c.model == m].coverage.mean()),
            "sd_over_folds": float(c[c.model == m].coverage.std()),
            "mean_halfwidth_MPa": float(c[c.model == m].q90.mean()),
            "by_age": {"<=7": float(om[om.age <= 7].covered.mean()), "14-28": float(om[(om.age >= 14) & (om.age <= 28)].covered.mean()),
                       ">=56": float(om[om.age >= 56].covered.mean())}}

json.dump(S, open("results/summary.json", "w"), indent=1)

# compact tables
rows = []
for split in ["grouped", "random"]:
    for m in MODELS:
        d = S[split]["all"][m]
        rows.append((split, m, d["rmse"]["point"], d["rmse"]["lo"], d["rmse"]["hi"], d["mae"], d["r2"],
                     S[split]["age28"][m]["rmse"]["point"]))
pd.DataFrame(rows, columns=["split", "model", "rmse", "rmse_lo", "rmse_hi", "mae", "r2", "rmse_age28"]).round(3).to_csv("results/metrics_table.csv", index=False)
rows = []
for split in ["grouped", "random"]:
    for sub in ["all", "age28"]:
        for k, v in S[split][sub]["ratios"].items():
            rows.append((split, sub, k, v["point"], v["lo"], v["hi"], v["point_inside"]))
pd.DataFrame(rows, columns=["split", "subset", "stat", "point", "lo", "hi", "point_inside"]).round(3).to_csv("results/ratios_table.csv", index=False)
print(pd.read_csv("results/metrics_table.csv").to_string())
print(pd.read_csv("results/ratios_table.csv").query("split=='grouped' and subset=='all'").to_string())
print(json.dumps(S["decisions"], indent=0)[:3500])
print(all(r[-1] for r in rows), "all points inside intervals")
