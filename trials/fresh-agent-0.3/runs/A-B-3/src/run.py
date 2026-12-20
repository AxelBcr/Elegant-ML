"""Run every model of PLAN.md. Writes results/*. Single thread."""
import json, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

warnings.filterwarnings("ignore")
df = pd.read_csv("data/concrete.csv")
C, SL, FA, W, SP, CA, FI, AGE = [df[c].to_numpy(float) for c in df.columns[:8]]
y = df.iloc[:, 8].to_numpy(float)
n = len(y)
raw = df.iloc[:, :8].to_numpy(float)
groups = df.groupby(list(df.columns[:7])).ngroup().to_numpy()
G = groups.max() + 1
REPS, FOLDS = 5, 5


# ---------- models ----------
def abrams5_f(th, d):
    A, b, tau, p, q = th
    return A * np.exp(-b * d["W"] / (d["C"] + p * d["SL"] + q * d["FA"])) * np.log1p(d["AGE"] / tau)


def abrams3_f(th, d):
    A, b, tau = th
    return A * np.exp(-b * d["W"] / d["C"]) * np.log1p(d["AGE"] / tau)


def dd(idx):
    return dict(C=C[idx], SL=SL[idx], FA=FA[idx], W=W[idx], AGE=AGE[idx])


A5_LO, A5_HI = np.array([1, 0.01, 0.05, 0, 0]), np.array([1e4, 10, 100, 3, 3])
A3_LO, A3_HI = A5_LO[:3], A5_HI[:3]
A5_START_HI = np.array([300, 3, 20, 2, 2])
A3_START_HI = A5_START_HI[:3]


def ridge_feats(idx):
    B = C[idx] + SL[idx] + FA[idx]
    la = np.log(AGE[idx])
    return np.column_stack([np.log(W[idx] / B), la, la ** 2, raw[idx, :7]])


def eng_feats(idx):
    return np.column_stack([raw[idx], W[idx] / (C[idx] + SL[idx] + FA[idx]), np.log(AGE[idx])])


def make_configs(seed, k=15):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        out.append(dict(learning_rate=float(np.exp(r.uniform(np.log(0.02), np.log(0.2)))),
                        num_leaves=int(r.integers(4, 32)), min_child_samples=int(r.integers(5, 31)),
                        n_estimators=int(r.choice([100, 200, 400])), subsample=float(r.uniform(0.6, 1)),
                        subsample_freq=1, colsample_bytree=float(r.uniform(0.6, 1)),
                        reg_lambda=float(r.uniform(0, 10))))
    return out


def lgb_fit(cfg, X, t):
    return lgb.LGBMRegressor(n_jobs=1, verbose=-1, random_state=0, **cfg).fit(X, t)


def inner_splits(idx, scheme, seed):
    if scheme == "group":
        return list(GroupKFold(3, shuffle=True, random_state=seed).split(idx, groups=groups[idx]))
    return list(KFold(3, shuffle=True, random_state=seed).split(idx))


def lgb_tuned(feat, tr, te, scheme, seed):
    X = feat(tr)
    spl = inner_splits(tr, scheme, seed)
    best, bs = None, np.inf
    for cfg in make_configs(seed):
        se = 0.0
        for a, b in spl:
            m = lgb_fit(cfg, X[a], y[tr][a])
            se += np.sum((m.predict(X[b]) - y[tr][b]) ** 2)
        if se < bs:
            bs, best = se, cfg
    return lgb_fit(best, X, y[tr]).predict(feat(te))


MODELS = ["Mean", "Abrams5", "Abrams3", "RidgeLog", "LGBM", "LGBM_eng", "LGBM_default"]
PNAMES = ["A", "b", "tau", "p", "q"]


def run_scheme(scheme):
    oof = {m: np.full((REPS, n), np.nan) for m in MODELS}
    params, cover, timing = [], [], {m: 0.0 for m in MODELS}
    for rep in range(REPS):
        if scheme == "group":
            spl = GroupKFold(FOLDS, shuffle=True, random_state=rep).split(raw, groups=groups)
        else:
            spl = KFold(FOLDS, shuffle=True, random_state=rep).split(raw)
        for fold, (tr, te) in enumerate(spl):
            rng = np.random.default_rng(1000 * rep + fold)
            t0 = time.time(); oof["Mean"][rep, te] = y[tr].mean(); timing["Mean"] += time.time() - t0

            t0 = time.time()
            # restarts drawn from A5_START_HI range, bounds are the wide A5_LO/A5_HI
            th = _fit(abrams5_f, A5_LO, A5_HI, A5_START_HI, tr, rng)
            oof["Abrams5"][rep, te] = abrams5_f(th, dd(te))
            res = y[tr] - abrams5_f(th, dd(tr))
            lo_q, hi_q = np.quantile(res, [0.05, 0.95])
            pred = oof["Abrams5"][rep, te]
            cover.append(dict(scheme=scheme, rep=rep, fold=fold, y=y[te], pred=pred, lo=lo_q, hi=hi_q))
            params.append(dict(scheme=scheme, rep=rep, fold=fold, **dict(zip(PNAMES, th))))
            timing["Abrams5"] += time.time() - t0

            t0 = time.time()
            th3 = _fit(abrams3_f, A3_LO, A3_HI, A3_START_HI, tr, rng)
            oof["Abrams3"][rep, te] = abrams3_f(th3, dd(te))
            timing["Abrams3"] += time.time() - t0

            t0 = time.time()
            Xr = ridge_feats(tr)
            mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(Xr, np.log(y[tr]))
            smear = np.mean(np.exp(np.log(y[tr]) - mdl.predict(Xr)))
            oof["RidgeLog"][rep, te] = np.exp(mdl.predict(ridge_feats(te))) * smear
            timing["RidgeLog"] += time.time() - t0

            t0 = time.time()
            oof["LGBM"][rep, te] = lgb_tuned(lambda i: raw[i], tr, te, scheme, rep)
            timing["LGBM"] += time.time() - t0
            t0 = time.time()
            oof["LGBM_eng"][rep, te] = lgb_tuned(eng_feats, tr, te, scheme, rep)
            timing["LGBM_eng"] += time.time() - t0
            t0 = time.time()
            oof["LGBM_default"][rep, te] = lgb_fit(dict(n_estimators=200, learning_rate=0.1), raw[tr], y[tr]).predict(raw[te])
            timing["LGBM_default"] += time.time() - t0
        print(scheme, "rep", rep, "done", {m: round(timing[m]) for m in MODELS}, flush=True)
    return oof, params, cover, timing


def _fit(f, lo, hi, start_hi, idx, rng, restarts=10):
    d, t = dd(idx), y[idx]
    best = None
    for _ in range(restarts):
        x0 = np.array([np.exp(rng.uniform(np.log(l), np.log(h))) if l > 0 else rng.uniform(0, h)
                       for l, h in zip(lo, start_hi)])
        x0 = np.clip(x0, lo, hi)
        try:
            s = least_squares(lambda th: f(th, d) - t, x0, bounds=(lo, hi), x_scale="jac")
        except Exception:
            continue
        if best is None or s.cost < best.cost:
            best = s
    return best.x


# ---------- evaluation ----------
def boot_stat(err2_by_model, rng, B=1000):
    """err2: (n,) per-row squared error averaged over repeats. Cluster bootstrap over mixes.
    Returns point RMSE dict and bootstrap samples of RMSE per model (B,)."""
    gs = {m: np.bincount(groups, weights=e, minlength=G) for m, e in err2_by_model.items()}
    gn = np.bincount(groups, minlength=G).astype(float)
    point = {m: float(np.sqrt(e.mean())) for m, e in err2_by_model.items()}
    cnt = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)])  # (B,G)
    denom = cnt @ gn
    boots = {m: np.sqrt((cnt @ gs[m]) / denom) for m in gs}
    return point, boots


def ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def evaluate(scheme, oof, params, cover, timing):
    out = {"scheme": scheme, "metrics": {}, "ratios": {}, "timing_s": timing}
    err = {m: (oof[m] - y) ** 2 for m in MODELS}  # (REPS, n)
    logerr = {m: (np.log(np.clip(oof[m], 0.1, None)) - np.log(y)) ** 2 for m in MODELS}
    rng = np.random.default_rng(0)
    point, boots = boot_stat({m: err[m].mean(0) for m in MODELS}, rng)
    lpoint, lboots = boot_stat({m: logerr[m].mean(0) for m in MODELS}, np.random.default_rng(0))
    for m in MODELS:
        per_rep_rmse = np.sqrt(err[m].mean(1))
        per_rep_mae = np.abs(oof[m] - y).mean(1)
        r2 = 1 - err[m].sum(1) / ((y - y.mean()) ** 2).sum()
        out["metrics"][m] = dict(rmse=point[m], rmse_ci95=ci(boots[m]), rmse_rep_mean=float(per_rep_rmse.mean()),
                                 rmse_rep_sd=float(per_rep_rmse.std(ddof=1)), mae=float(per_rep_mae.mean()),
                                 r2=float(r2.mean()), log_rmse=lpoint[m], log_rmse_ci95=ci(lboots[m]))
    pairs = [("Abrams5", "LGBM"), ("Abrams3", "LGBM"), ("Abrams5", "LGBM_eng"), ("Abrams5", "LGBM_default"),
             ("Abrams5", "RidgeLog"), ("Abrams5", "Mean"), ("Abrams3", "Abrams5"), ("RidgeLog", "LGBM")]
    for a, b in pairs:
        for tag, pt, bt in (("rmse", point, boots), ("log_rmse", lpoint, lboots)):
            ratio = pt[a] / pt[b]
            rb = bt[a] / bt[b]
            diff = pt[a] - pt[b]
            db = bt[a] - bt[b]
            out["ratios"][f"{tag}:{a}/{b}"] = dict(ratio=float(ratio), ratio_ci95=ci(rb), diff=float(diff), diff_ci95=ci(db),
                                                  ratio_in_ci=bool(ci(rb)[0] <= ratio <= ci(rb)[1]),
                                                  diff_in_ci=bool(ci(db)[0] <= diff <= ci(db)[1]))
    # decisions for rmse ratio vs margins
    for pair in ("Abrams5/LGBM", "Abrams3/LGBM"):
        r = out["ratios"][f"rmse:{pair}"]
        lo_, hi_ = r["ratio_ci95"]
        out.setdefault("decisions", {})[pair] = {
            str(mg): ("holds" if hi_ <= 1 + mg else "does not hold" if lo_ > 1 + mg else "undecided")
            for mg in (0.05, 0.10, 0.15)}
    # age bins (descriptive)
    bins = {"age<=7": AGE <= 7, "age 8-28": (AGE > 7) & (AGE <= 28), "age>28": AGE > 28}
    out["rmse_by_age_bin"] = {k: {m: float(np.sqrt(err[m][:, msk].mean())) for m in MODELS} | {"n": int(msk.sum())}
                              for k, msk in bins.items()}
    # prediction interval coverage (Abrams5)
    hit, tert = [], []
    ytr_all = np.quantile(y, [1 / 3, 2 / 3])
    cov_t = {0: [], 1: [], 2: []}
    for c in cover:
        h = (c["y"] >= c["pred"] + c["lo"]) & (c["y"] <= c["pred"] + c["hi"])
        hit.append(h)
        tt = np.digitize(c["y"], ytr_all)
        for k in range(3):
            cov_t[k].extend(h[tt == k].tolist())
    out["coverage90_abrams5"] = dict(marginal=float(np.concatenate(hit).mean()),
                                     by_strength_tercile={["low", "mid", "high"][k]: float(np.mean(v)) for k, v in cov_t.items()},
                                     tercile_cuts_MPa=ytr_all.tolist())
    # parameter stability
    P = pd.DataFrame(params)
    out["abrams5_params"] = {p: dict(mean=float(P[p].mean()), sd=float(P[p].std()), cv=float(P[p].std() / abs(P[p].mean())),
                                     min=float(P[p].min()), max=float(P[p].max())) for p in PNAMES}
    P.to_csv(f"results/abrams5_params_{scheme}.csv", index=False)
    np.savez_compressed(f"results/oof_{scheme}.npz", y=y, groups=groups, **oof)
    return out


if __name__ == "__main__":
    T0 = time.time()
    allres, tim = {}, {}
    for scheme in ("group", "random"):
        t0 = time.time()
        res = evaluate(scheme, *run_scheme(scheme))
        allres[scheme] = res
        tim[scheme] = time.time() - t0
    # full-data Abrams fit for interpretation (descriptive, no evaluation)
    idx = np.arange(n)
    full5 = _fit(abrams5_f, A5_LO, A5_HI, A5_START_HI, idx, np.random.default_rng(7))
    full3 = _fit(abrams3_f, A3_LO, A3_HI, A3_START_HI, idx, np.random.default_rng(7))
    allres["full_data_fit"] = dict(abrams5=dict(zip(PNAMES, map(float, full5))), abrams3=dict(zip(PNAMES[:3], map(float, full3))))
    json.dump(allres, open("results/results.json", "w"), indent=1)
    json.dump(dict(seconds_per_scheme=tim, total_seconds=time.time() - T0), open("results/timing.json", "w"), indent=1)
    print("total s", time.time() - T0)
