"""Run all models under split P and Q. Usage: python run.py data_raw/concrete.csv"""
import sys, time, json, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

warnings.filterwarnings("ignore")
T0 = time.time()
df = pd.read_csv(sys.argv[1])
df.columns = ["C", "S", "F", "W", "SP", "CA", "FA", "age", "y"]
y = df["y"].values
N = len(df)
MIXCOLS = ["C", "S", "F", "W", "SP", "CA", "FA"]
grp_P = df.groupby(["C", "S", "F", "W", "SP", "CA", "FA", "age"]).ngroup().values   # identical inputs
grp_Q = df.groupby(MIXCOLS).ngroup().values                                         # same mix, any age
REPEATS, K, INNER_K, NCFG = 3, 5, 3, 8


def group_folds(groups, k, seed):
    """Shuffle groups, greedily assign to the currently smallest fold (balanced by rows)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    sizes = {g: (groups == g).sum() for g in ug}
    fold_of, load = {}, np.zeros(k)
    for g in sorted(ug, key=lambda g: -sizes[g] + rng.random() * 0.1):
        f = int(np.argmin(load)); fold_of[g] = f; load[f] += sizes[g]
    return np.array([fold_of[g] for g in groups])


# ---------- models ----------
class Mean:
    def fit(self, X, y): self.m = y.mean(); return self
    def predict(self, X): return np.full(len(X), self.m)


class Abrams:
    """S = A exp(-B W/C') (age/28)^k ; C' = C (scm=False) or C + es*S + ef*F (scm=True)."""
    def __init__(self, scm=False, sat=False): self.scm, self.sat = scm, sat
    def _f(self, p, X):
        c = X["C"].values + (p[3] * X["S"].values + p[4] * X["F"].values if self.scm else 0)
        a = X["age"].values
        age = (a / (a + p[5])) / (28.0 / (28.0 + p[5])) if self.sat else (a / 28.0) ** p[2]
        return p[0] * np.exp(-p[1] * X["W"].values / c) * age
    def fit(self, X, y):
        p0 = [60, 1, 0.2] + ([0.5, 0.5] if self.scm else []) + ([10.0] if self.sat else [])
        lo = [1e-6, 0, 0] + ([0, 0] if self.scm else []) + ([0.1] if self.sat else [])
        hi = [500, 20, 1] + ([1.5, 1.5] if self.scm else []) + ([500.0] if self.sat else [])
        self.p = least_squares(lambda p: self._f(p, X) - y, p0, bounds=(lo, hi)).x
        return self
    def predict(self, X): return self._f(self.p, X)


def feats(X):
    Z = X[MIXCOLS + ["age"]].copy()
    Z["logage"] = np.log(X["age"]); Z["wc"] = X["W"] / X["C"]
    return Z.values


class SK:
    def __init__(self, make, params, ft=False): self.make, self.params, self.ft = make, params, ft
    def fit(self, X, y):
        self.m = self.make(**self.params); self.m.fit(feats(X) if self.ft else X[MIXCOLS + ["age"]].values, y); return self
    def predict(self, X): return self.m.predict(feats(X) if self.ft else X[MIXCOLS + ["age"]].values)


def ridge(alpha): return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
def ridge_poly(alpha): return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(alpha=alpha))


def sample_cfgs(name, seed):
    rng = np.random.default_rng(1000 + seed)
    if name in ("ridge", "ridge_poly"):
        return [dict(alpha=a) for a in np.logspace(-3, 3, NCFG)]
    if name == "rf":
        return [dict(n_estimators=150, max_features=float(rng.choice([0.4, 0.6, 0.8, 1.0])),
                     min_samples_leaf=int(rng.choice([1, 2, 4])), max_depth=[None, 10, 20][rng.integers(3)],
                     random_state=0) for _ in range(NCFG)]
    if name == "gbt":
        return [dict(n_estimators=int(rng.choice([100, 200, 300, 450, 600])), learning_rate=float(rng.choice([0.03, 0.06, 0.1, 0.2])),
                     max_depth=int(rng.choice([2, 3, 4, 5])), subsample=float(rng.choice([0.6, 0.8, 1.0])),
                     min_samples_leaf=int(rng.choice([1, 3, 5])), random_state=0) for _ in range(NCFG)]


MAKERS = {"ridge": (ridge, True), "ridge_poly": (ridge_poly, True), "rf": (RandomForestRegressor, False), "gbt": (GradientBoostingRegressor, False)}


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))


def tune(name, Xtr, ytr, gtr, seed):
    """Random search NCFG configs, INNER_K-fold grouped inner CV; return best params."""
    make, ft = MAKERS[name]
    inner = group_folds(gtr, INNER_K, seed + 77)
    best, bs = None, 1e9
    for p in sample_cfgs(name, seed):
        pr = np.zeros(len(ytr))
        for f in range(INNER_K):
            tr, te = inner != f, inner == f
            pr[te] = SK(make, p, ft).fit(Xtr[tr], ytr[tr]).predict(Xtr[te])
        s = rmse(pr, ytr)
        if s < bs: bs, best = s, p
    return best


def make_model(name, params=None):
    if name == "mean": return Mean()
    if name == "abrams": return Abrams(False)
    if name == "abrams_scm": return Abrams(True)
    if name == "abrams_scm_sat": return Abrams(True, True)
    if name == "gbt_default": return SK(GradientBoostingRegressor, dict(random_state=0), False)
    make, ft = MAKERS[name]
    return SK(make, params, ft)


MODELS = ["mean", "abrams", "abrams_scm", "abrams_scm_sat", "ridge", "ridge_poly", "rf", "gbt", "gbt_default"]
Q90 = 0.9


def run_split(tag, groups):
    oof = {m: np.zeros((REPEATS, N)) for m in MODELS}
    conf_cov = {m: [] for m in ["abrams", "gbt"]}
    conf_ter = {m: [] for m in ["abrams", "gbt"]}
    conf_w = {m: [] for m in ["abrams", "gbt"]}
    params_log, chosen = [], []
    for r in range(REPEATS):
        folds = group_folds(groups, K, r)
        for f in range(K):
            tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
            Xtr, ytr, gtr = df.iloc[tr], y[tr], groups[tr]
            Xte = df.iloc[te]
            hp = {n: tune(n, Xtr, ytr, gtr, r * 10 + f) for n in ["ridge", "ridge_poly", "rf", "gbt"]}
            chosen.append({"repeat": r, "fold": f, **{n: hp[n] for n in hp}})
            for m in MODELS:
                mod = make_model(m, hp.get(m)).fit(Xtr, ytr)
                oof[m][r, te] = mod.predict(Xte)
                if m == "abrams": params_log.append({"repeat": r, "fold": f, "A": mod.p[0], "B": mod.p[1], "k": mod.p[2]})
            # split-conformal 90% intervals: fit on 75% of train groups, calibrate on remaining 25%
            cf = group_folds(gtr, 4, 500 + r * 10 + f)
            fit_i, cal_i = cf != 0, cf == 0
            for m in ["abrams", "gbt"]:
                mod = make_model(m, hp.get(m)).fit(Xtr[fit_i], ytr[fit_i])
                res = np.abs(ytr[cal_i] - mod.predict(Xtr[cal_i]))
                n = len(res); q = np.sort(res)[min(n - 1, int(np.ceil((n + 1) * Q90)) - 1)]
                p = mod.predict(Xte)
                hit = np.abs(y[te] - p) <= q
                t1, t2 = np.percentile(y, [33.3, 66.7]); yt = y[te]
                lo_, mid_, hi_ = yt <= t1, (yt > t1) & (yt <= t2), yt > t2
                conf_ter[m].append([hit[lo_].sum(), lo_.sum(), hit[mid_].sum(), mid_.sum(), hit[hi_].sum(), hi_.sum()])
                conf_cov[m].append(float(np.mean(hit))); conf_w[m].append(float(2 * q))
        print(tag, "repeat", r, "done", round(time.time() - T0), "s", flush=True)
    return oof, params_log, chosen, conf_cov, conf_w, conf_ter


def boot_ratio(oof, groups, a, b, nb=2000, seed=0):
    """Group bootstrap of RMSE(a)/RMSE(b) and RMSE(a)-RMSE(b); per-row squared error averaged over repeats."""
    sa, sb = ((oof[a] - y) ** 2).mean(0), ((oof[b] - y) ** 2).mean(0)
    ug, inv = np.unique(groups, return_inverse=True)
    cnt = np.bincount(inv); SA = np.bincount(inv, sa); SB = np.bincount(inv, sb)
    rng = np.random.default_rng(seed)
    rat, dif = [], []
    for _ in range(nb):
        i = rng.integers(0, len(ug), len(ug))
        n = cnt[i].sum(); ra, rb = np.sqrt(SA[i].sum() / n), np.sqrt(SB[i].sum() / n)
        rat.append(ra / rb); dif.append(ra - rb)
    pt = (np.sqrt(sa.mean()), np.sqrt(sb.mean()))
    return {"point_ratio": pt[0] / pt[1], "ratio_ci95": np.percentile(rat, [2.5, 97.5]).tolist(),
            "point_diff": pt[0] - pt[1], "diff_ci95": np.percentile(dif, [2.5, 97.5]).tolist()}


results = {}
for tag, groups in [("P", grp_P), ("Q", grp_Q)]:
    oof, plog, chosen, cc, cw, ct = run_split(tag, groups)
    summ = {}
    for m in MODELS:
        per_rep = [rmse(oof[m][r], y) for r in range(REPEATS)]
        mae = float(np.mean([np.mean(np.abs(oof[m][r] - y)) for r in range(REPEATS)]))
        r2 = float(np.mean([1 - np.sum((oof[m][r] - y) ** 2) / np.sum((y - y.mean()) ** 2) for r in range(REPEATS)]))
        summ[m] = {"rmse_mean_over_repeats": float(np.mean(per_rep)), "rmse_per_repeat": per_rep, "mae": mae, "r2": r2,
                   "rmse_pooled_mean_sqerr": float(np.sqrt(((oof[m] - y) ** 2).mean())),
                   "rmse_repeat_sd": float(np.std(per_rep, ddof=1)),
                   "mape_percent": float(100 * np.mean(np.abs(oof[m] - y) / y)),
                   "rmse_log": float(np.mean([np.sqrt(np.mean((np.log(np.clip(oof[m][r], 0.5, None)) - np.log(y)) ** 2)) for r in range(REPEATS)]))}
    comps = {f"{a}_vs_{b}": boot_ratio(oof, grp_Q, a, b) for a, b in
             [("abrams", "gbt"), ("abrams_scm", "gbt"), ("abrams_scm_sat", "gbt"), ("abrams", "ridge"), ("abrams", "ridge_poly"), ("abrams", "mean"), ("rf", "gbt"), ("ridge_poly", "gbt"), ("gbt_default", "gbt")]}
    pl = pd.DataFrame(plog)
    bound_hits = {c: int(((pl[c] < 1e-3) | (pl[c] > 0.999)).sum()) if c == "k" else int((pl[c] < 1e-3).sum()) for c in ["A", "B", "k"]}
    stab = {c: {"mean": float(pl[c].mean()), "sd": float(pl[c].std()), "cv_percent": float(100 * pl[c].std() / abs(pl[c].mean()))} for c in ["A", "B", "k"]}
    results[tag] = {"models": summ, "comparisons": comps, "abrams_param_stability": stab, "abrams_fits_at_bound": bound_hits,
                    "conformal90": {m: {"coverage_mean": float(np.mean(cc[m])), "coverage_min_fold": float(np.min(cc[m])),
                                        "coverage_max_fold": float(np.max(cc[m])), "mean_width_MPa": float(np.mean(cw[m])),
                                        "coverage_by_strength_tercile_low_mid_high": [float(a / b) for a, b in zip(np.array(ct[m]).sum(0)[0::2], np.array(ct[m]).sum(0)[1::2])],
                                        "binomial_se_overall": float(np.sqrt(0.9 * 0.1 / N))} for m in cc}}
    pl.to_csv(f"results/abrams_params_{tag}.csv", index=False)
    json.dump(chosen, open(f"results/chosen_hyperparams_{tag}.json", "w"), default=str, indent=1)
    np.savez(f"results/oof_{tag}.npz", y=y, groups=groups, **{m: oof[m] for m in MODELS})
    # fit Abrams once on all data for the readable formula (descriptive only)
    if tag == "P":
        for nm, mod in [("abrams", Abrams(False)), ("abrams_scm", Abrams(True)), ("abrams_scm_sat", Abrams(True, True))]:
            mod.fit(df, y); results["full_fit_" + nm] = [float(v) for v in mod.p]

results["elapsed_seconds"] = time.time() - T0
json.dump(results, open("results/results.json", "w"), indent=1)
print("elapsed", round(results["elapsed_seconds"]), "s")
