"""All experiments for the case. Usage: uv run python run.py [n_repeats]  (default 5). Writes results/."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from xgboost import XGBRegressor

from models import Abrams, MeanModel, OLS, COLS, load

R = Path("results")
R.mkdir(exist_ok=True)
NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 5
LOG = R / "runs.jsonl"
T0 = time.time()


def log(**kw):
    kw["elapsed_s"] = round(time.time() - T0, 1)
    with open(LOG, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(kw, flush=True)


d = load()
y = d["strength"].to_numpy()
FEAT = COLS[:8]
rng_grid = np.random.default_rng(123)
GRID = [dict(max_depth=int(rng_grid.choice([3, 5, 7])), learning_rate=float(rng_grid.choice([0.05, 0.1])),
             subsample=float(rng_grid.choice([0.7, 1.0])), colsample_bytree=float(rng_grid.choice([0.7, 1.0])),
             min_child_weight=int(rng_grid.choice([1, 3]))) for _ in range(8)]


def xgb(**p):
    return XGBRegressor(n_estimators=500, n_jobs=1, random_state=0, tree_method="hist", **p)


def tune_xgb(Xtr, ytr, gtr):
    """Inner 3-fold grouped random search; returns best params."""
    best, bp = np.inf, None
    inner = list(GroupKFold(3, shuffle=True, random_state=0).split(Xtr, ytr, gtr))
    for p in GRID:
        se = 0.0
        for a, b in inner:
            m = xgb(**p).fit(Xtr.iloc[a][FEAT], ytr[a])
            se += np.sum((m.predict(Xtr.iloc[b][FEAT]) - ytr[b]) ** 2)
        if se < best:
            best, bp = se, p
    return bp


def make(name, Xtr, ytr, gtr, params=None):
    if name == "mean":
        return MeanModel().fit(Xtr, ytr)
    if name == "ols":
        return OLS().fit(Xtr, ytr)
    if name in ("A0", "A1", "A2"):
        return Abrams(name).fit(Xtr, ytr)
    if name == "xgb_default":
        return XGBRegressor(n_estimators=100, n_jobs=1, random_state=0).fit(Xtr[FEAT], ytr)
    if name == "xgb_tuned":
        return xgb(**params).fit(Xtr[FEAT], ytr)
    raise ValueError(name)


class W:  # uniform predict on a DataFrame for xgb (feature subset) and others
    def __init__(self, m, name):
        self.m, self.name = m, name

    def predict(self, X):
        return self.m.predict(X[FEAT]) if self.name.startswith("xgb") else self.m.predict(X)


MODELS = ["mean", "ols", "A0", "A1", "A2", "xgb_default", "xgb_tuned"]


def cv(scheme):
    t = time.time()
    rows, cover = [], []
    for rep in range(NREP):
        if scheme == "grouped":
            splits = GroupKFold(5, shuffle=True, random_state=rep).split(d, y, d.group)
        else:
            splits = KFold(5, shuffle=True, random_state=rep).split(d)
        for fold, (tr, te) in enumerate(splits):
            Xtr, ytr, gtr = d.iloc[tr], y[tr], d.group.to_numpy()[tr]
            Xte = d.iloc[te]
            params = tune_xgb(Xtr, ytr, gtr)
            preds = {}
            for name in MODELS:
                preds[name] = W(make(name, Xtr, ytr, gtr, params), name).predict(Xte)
            for i, idx in enumerate(te):
                rows.append(dict(row=idx, rep=rep, fold=fold, y=y[idx], **{k: v[i] for k, v in preds.items()}))
            if scheme == "grouped":  # 90% split-conformal, 25% of training groups as calibration
                rg = np.random.default_rng(1000 * rep + fold)
                ug = np.unique(gtr)
                cal_g = set(rg.choice(ug, size=len(ug) // 4, replace=False))
                cal = np.array([g in cal_g for g in gtr])
                for name in ("A0", "A2", "xgb_tuned"):
                    m = W(make(name, Xtr[~cal], ytr[~cal], gtr[~cal], params), name)
                    s = np.sort(np.abs(m.predict(Xtr[cal]) - ytr[cal]))
                    k = int(np.ceil((len(s) + 1) * 0.9)) - 1
                    q = s[min(k, len(s) - 1)]
                    p = m.predict(Xte)
                    cover.append(dict(model=name, rep=rep, fold=fold, coverage=float(np.mean(np.abs(p - y[te]) <= q)),
                                      halfwidth=float(q)))
    oof = pd.DataFrame(rows)
    oof.to_csv(R / f"oof_{scheme}.csv", index=False)
    if cover:
        pd.DataFrame(cover).to_csv(R / "conformal_grouped.csv", index=False)
    log(stage=f"cv_{scheme}", seconds=round(time.time() - t, 1), n_rep=NREP)
    return oof


def boot_summary(oof, scheme, B=2000, base="xgb_tuned", head="A0"):
    """Cluster bootstrap over recipes of per-row squared/abs error, averaged over repeats."""
    g = d.group.to_numpy()
    se = {m: ((oof[m] - oof.y) ** 2).groupby(oof.row).mean().sort_index().to_numpy() for m in MODELS}
    ae = {m: (oof[m] - oof.y).abs().groupby(oof.row).mean().sort_index().to_numpy() for m in MODELS}
    ug = np.unique(g)
    idx_by = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(7)
    samples = [np.concatenate([idx_by[u] for u in rng.choice(ug, len(ug))]) for _ in range(B)]
    rmse_b = {m: np.array([np.sqrt(se[m][s].mean()) for s in samples]) for m in MODELS}
    out = []
    vy = np.var(y)
    for m in MODELS:
        lo, hi = np.percentile(rmse_b[m], [2.5, 97.5])
        out.append(dict(scheme=scheme, model=m, rmse=np.sqrt(se[m].mean()), rmse_lo=lo, rmse_hi=hi,
                        mae=ae[m].mean(), r2=1 - se[m].mean() / vy,
                        n_params={"mean": 1, "ols": 8, "A0": 3, "A1": 3, "A2": 6}.get(m, np.nan)))
    ratios = []
    for m in MODELS:
        r = rmse_b[m] / rmse_b[base]
        ratios.append(dict(scheme=scheme, model=m, vs=base, ratio=np.sqrt(se[m].mean()) / np.sqrt(se[base].mean()),
                           lo=np.percentile(r, 2.5), hi=np.percentile(r, 97.5)))
    # per-repeat spread of pooled RMSE (split-sampling noise)
    spread = oof.assign(se=lambda x: (x.xgb_tuned - x.y) ** 2)
    return pd.DataFrame(out), pd.DataFrame(ratios)


def learning_curve():
    t = time.time()
    ug = d.group.unique()
    rows = []
    for rep in range(10):
        rg = np.random.default_rng(500 + rep)
        perm = rg.permutation(ug)
        test_g = set(perm[: len(ug) // 5])
        te = d.group.isin(test_g).to_numpy()
        pool = d[~te]
        pool_groups = rg.permutation(pool.group.unique())
        for n_rows in (30, 60, 120, 250, 500, 10**9):
            # take whole recipes until n_rows reached
            take, c = [], 0
            for gg in pool_groups:
                if c >= n_rows:
                    break
                take.append(gg)
                c += (pool.group == gg).sum()
            Xtr = pool[pool.group.isin(take)]
            ytr = Xtr.strength.to_numpy()
            Xte, yte = d[te], y[te]
            for name in ("A0", "A1", "A2", "ols", "xgb_default"):
                m = W(make(name, Xtr, ytr, None, None), name)
                rows.append(dict(rep=rep, n_train=len(Xtr), model=name,
                                 rmse=float(np.sqrt(np.mean((m.predict(Xte) - yte) ** 2)))))
    lc = pd.DataFrame(rows)
    lc["n_bin"] = lc.groupby(["rep", "model"]).n_train.rank(method="first").astype(int)
    lc.to_csv(R / "learning_curve.csv", index=False)
    log(stage="learning_curve", seconds=round(time.time() - t, 1))


def full_fit():
    out = {}
    for k in ("A0", "A1", "A2"):
        m = Abrams(k).fit(d, y)
        out[k] = dict(theta=[float(v) for v in m.theta_], train_rmse=float(np.sqrt(np.mean((m.predict(d) - y) ** 2))))
    json.dump(out, open(R / "abrams_full_fit.json", "w"), indent=1)


def breakdown(oof):
    """Grouped-CV RMSE by age band, A0 vs tuned XGB."""
    o = oof.groupby("row")[["A0", "A2", "xgb_tuned", "y"]].mean()  # mean over repeats of predictions is NOT used for RMSE below
    se = lambda m: ((oof[m] - oof.y) ** 2).groupby(oof.row).mean().sort_index()
    bands = pd.cut(d.age, [0, 7, 28, 91, 400], labels=["<=7d", "8-28d", "29-91d", ">91d"])
    df = pd.DataFrame({"band": bands, "A0": se("A0"), "A2": se("A2"), "xgb_tuned": se("xgb_tuned")})
    res = df.groupby("band", observed=True).agg(n=("A0", "size"), **{m: (m, lambda s: float(np.sqrt(s.mean())))
                                                                     for m in ("A0", "A2", "xgb_tuned")})
    res.to_csv(R / "grouped_rmse_by_age.csv")


if __name__ == "__main__":
    LOG.unlink(missing_ok=True)
    full_fit()
    learning_curve()
    summ, rat = [], []
    for scheme in ("grouped", "random"):
        oof = cv(scheme)
        a, b = boot_summary(oof, scheme)
        summ.append(a)
        rat.append(b)
        if scheme == "grouped":
            breakdown(oof)
    pd.concat(summ).to_csv(R / "summary.csv", index=False)
    pd.concat(rat).to_csv(R / "ratios_vs_xgb_tuned.csv", index=False)
    log(stage="total", seconds=round(time.time() - T0, 1))
