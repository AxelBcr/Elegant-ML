"""Run all models per PLAN.md. Writes results/oof_*.csv, results/fold_params.csv, results/run_log.json."""
import json, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
import lightgbm as lgb

warnings.filterwarnings("ignore")
t_start = time.process_time()
df = pd.read_csv("data/concrete.csv")
df.columns = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age", "y"]
y = df["y"].to_numpy()
comp = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine"]
groups = df.groupby(comp).ngroup().to_numpy()   # recipe id (7 components identical)
n_groups = groups.max() + 1

# ---------------- elegant models ----------------
def wc(d):
    return (d["water"] / d["cement"]).to_numpy()

class Elegant:
    """kind in e1, e2, e3. Fit by NLS in MPa."""
    def __init__(self, kind): self.kind = kind
    def _pred(self, p, d):
        age = d["age"].to_numpy(float)
        if self.kind == "e1":
            return p[0] * np.exp(-p[1] * wc(d)) * age ** p[2]
        if self.kind == "e2":
            return p[0] * np.exp(-p[1] * wc(d)) * age / (age + p[2])
        binder = d["cement"] + p[3] * d["slag"] + p[4] * d["flyash"]
        return p[0] * np.exp(-p[1] * (d["water"] / binder).to_numpy()) * age / (age + p[2])
    def fit(self, d, yy):
        x0, lo, hi = {
            "e1": ([100, 2, 0.2], [0, 0, -1], [1e4, 20, 2]),
            "e2": ([100, 2, 5], [0, 0, 1e-3], [1e4, 20, 1e3]),
            "e3": ([100, 2, 5, 0.5, 0.3], [0, 0, 1e-3, 0, 0], [1e4, 20, 1e3, 2, 2]),
        }[self.kind]
        r = least_squares(lambda p: self._pred(p, d) - yy, x0, bounds=(lo, hi), x_scale="jac")
        self.p = r.x
        return self
    def predict(self, d): return self._pred(self.p, d)

# ---------------- baselines ----------------
def ridge_feats(d):
    X = d[comp].copy()
    X["logage"] = np.log(d["age"]); X["wc"] = d["water"] / d["cement"]
    X["wc_logage"] = X["wc"] * X["logage"]
    return X.to_numpy()

def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

def inner_splits(g, k=3, seed=0):
    """Grouped k-fold with shuffled group order -> list of (train_idx, val_idx)."""
    ug = np.unique(g); rng = np.random.RandomState(seed); rng.shuffle(ug)
    fold_of = {gg: i % k for i, gg in enumerate(ug)}
    f = np.array([fold_of[x] for x in g])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]

def lgb_configs(seed, n=20):
    rng = np.random.RandomState(seed); out = []
    for _ in range(n):
        out.append(dict(n_estimators=int(rng.randint(100, 401)), learning_rate=float(np.exp(rng.uniform(np.log(.02), np.log(.2)))),
                        num_leaves=int(rng.randint(4, 32)), min_child_samples=int(rng.randint(5, 31)),
                        subsample=float(rng.uniform(.6, 1)), subsample_freq=1, colsample_bytree=float(rng.uniform(.6, 1)),
                        reg_lambda=float(rng.uniform(0, 10))))
    return out

def make_lgb(c): return lgb.LGBMRegressor(**c, random_state=0, n_jobs=1, verbose=-1)
def make_ridge(a): return make_pipeline(StandardScaler(), Ridge(alpha=a))

def tune(kind, dtr, ytr, gtr, seed):
    """Random search 20 configs, inner 3-fold grouped CV on training fold. Returns best config."""
    splits = inner_splits(gtr, 3, seed)
    cands = lgb_configs(seed) if kind in ("lgbm", "lgbm_wca") else [float(a) for a in np.logspace(-3, 3, 20)]
    best, best_s = None, 1e18
    for c in cands:
        s = 0.0
        for tr, va in splits:
            if kind in ("lgbm", "lgbm_wca"):
                m = make_lgb(c).fit(dtr.iloc[tr][feat_cols(kind)], ytr[tr]); p = m.predict(dtr.iloc[va][feat_cols(kind)])
            else:
                m = make_ridge(c).fit(ridge_feats(dtr.iloc[tr]), ytr[tr]); p = m.predict(ridge_feats(dtr.iloc[va]))
            s += np.sum((p - ytr[va]) ** 2)
        if s < best_s: best, best_s = c, s
    return best

WCA = ["cement", "water", "age"]
def feat_cols(kind): return WCA if kind == "lgbm_wca" else list(df.columns[:8])

def fit_predict(kind, cfg, dtr, ytr, dte):
    if kind == "mean": return np.full(len(dte), ytr.mean())
    if kind in ("e1", "e2", "e3"): return Elegant(kind).fit(dtr, ytr).predict(dte)
    if kind == "ridge": return make_ridge(cfg).fit(ridge_feats(dtr), ytr).predict(ridge_feats(dte))
    return make_lgb(cfg).fit(dtr[feat_cols(kind)], ytr).predict(dte[feat_cols(kind)])

def q90_resid(kind, cfg, dtr, ytr, gtr, seed):
    """90% quantile of |inner grouped-CV OOF residual| on the training fold (same recipe for all models)."""
    res = np.zeros(len(ytr))
    for tr, va in inner_splits(gtr, 5, seed + 77):
        res[va] = ytr[va] - fit_predict(kind, cfg, dtr.iloc[tr], ytr[tr], dtr.iloc[va])
    return float(np.quantile(np.abs(res), 0.9))

KINDS = ["mean", "ridge", "lgbm", "lgbm_wca", "e1", "e2", "e3"]

def run(split_name, folds_list):
    oof, par, hp, cov = [], [], [], []
    for rep, folds in enumerate(folds_list):
        for k, (tr, te) in enumerate(folds):
            dtr, dte, ytr, gtr = df.iloc[tr], df.iloc[te], y[tr], groups[tr]
            seed = 1000 + rep * 10 + k
            cfgs = {"mean": None, "e1": None, "e2": None, "e3": None,
                    "ridge": tune("ridge", dtr, ytr, gtr, seed), "lgbm": tune("lgbm", dtr, ytr, gtr, seed),
                    "lgbm_wca": tune("lgbm_wca", dtr, ytr, gtr, seed)}
            for kind in KINDS:
                p = fit_predict(kind, cfgs[kind], dtr, ytr, dte)
                q = q90_resid(kind, cfgs[kind], dtr, ytr, gtr, seed)
                for i, ti in enumerate(te):
                    oof.append((split_name, rep, k, int(ti), kind, float(p[i])))
                cov.append((split_name, rep, k, kind, q, float(np.mean(np.abs(y[te] - p) <= q))))
                if kind in ("e1", "e2", "e3"):
                    m = Elegant(kind).fit(dtr, ytr); par.append((split_name, rep, k, kind, *m.p, *([np.nan] * (5 - len(m.p)))))
            hp.append((split_name, rep, k, json.dumps(cfgs["lgbm"]), json.dumps(cfgs["lgbm_wca"]), cfgs["ridge"]))
            print(split_name, rep, k, f"{time.process_time() - t_start:.0f}s", flush=True)
    return oof, par, hp, cov

def grouped_folds(rep, k=5):
    ug = np.arange(n_groups); rng = np.random.RandomState(rep); rng.shuffle(ug)
    fold_of = np.empty(n_groups, int); fold_of[ug] = np.arange(n_groups) % k
    f = fold_of[groups]
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]

if __name__ == "__main__":
    all_oof, all_par, all_hp, all_cov = [], [], [], []
    timing = {}
    t0 = time.process_time()
    r = run("grouped", [grouped_folds(rep) for rep in range(3)])
    timing["grouped_cpu_s"] = time.process_time() - t0
    for a, b in zip((all_oof, all_par, all_hp, all_cov), r): a += b
    t0 = time.process_time()
    r = run("random", [list(KFold(5, shuffle=True, random_state=0).split(df))])
    timing["random_cpu_s"] = time.process_time() - t0
    for a, b in zip((all_oof, all_par, all_hp, all_cov), r): a += b
    pd.DataFrame(all_oof, columns=["split", "rep", "fold", "row", "model", "pred"]).to_csv("results/oof_predictions.csv", index=False)
    pd.DataFrame(all_par, columns=["split", "rep", "fold", "model", "p0", "p1", "p2", "p3", "p4"]).to_csv("results/fold_params.csv", index=False)
    pd.DataFrame(all_hp, columns=["split", "rep", "fold", "lgbm_cfg", "lgbm_wca_cfg", "ridge_alpha"]).to_csv("results/tuned_hyperparams.csv", index=False)
    pd.DataFrame(all_cov, columns=["split", "rep", "fold", "model", "q90", "coverage"]).to_csv("results/interval_coverage.csv", index=False)
    # full-data fits for the README (descriptive only, not used in any comparison)
    full = {k: Elegant(k).fit(df, y).p.tolist() for k in ("e1", "e2", "e3")}
    json.dump({**timing, "total_cpu_s": time.process_time() - t_start, "n_groups": int(n_groups), "full_data_params": full},
              open("results/run_log.json", "w"), indent=1)
