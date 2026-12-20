"""Runs every model comparison in PLAN.md. usage: run.py data/data.csv results/"""
import sys, json, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")
T0 = time.time()
df = pd.read_csv(sys.argv[1])
OUT = sys.argv[2]
df.columns = ["cement", "slag", "flyash", "water", "sp", "coarse", "fine", "age", "strength"]
X = df.drop(columns="strength").reset_index(drop=True)
y = df.strength.values
n = len(df)
key = ((X[["cement", "slag", "flyash", "water"]] / 5).round() * 5).astype(int).astype(str).agg("|".join, axis=1)
groups = pd.factorize(key)[0]
N_REPEATS, K = 5, 5


# ---------------- models ----------------
class Abrams:
    """s = A * exp(-B * W/(C + ks*slag + kf*flyash)) * ln(1 + age/tau). binder=False -> ks=kf=0 (3 params)."""
    def __init__(self, binder=False):
        self.binder = binder

    def _f(self, p, X):
        A, B, tau = p[:3]
        ks, kf = (p[3], p[4]) if self.binder else (0.0, 0.0)
        wc = X.water.values / (X.cement.values + ks * X.slag.values + kf * X.flyash.values)
        return A * np.exp(-B * wc) * np.log1p(X.age.values / tau)

    def fit(self, X, y):
        lo = [1, 0, 0.01] + ([0, 0] if self.binder else [])
        hi = [1e4, 10, 100] + ([2, 2] if self.binder else [])
        best = None
        for A0, B0, t0 in [(60, 1, 1), (100, 2, 3), (30, 0.5, 0.5), (200, 3, 10), (80, 1.5, 5)]:
            p0 = [A0, B0, t0] + ([0.5, 0.5] if self.binder else [])
            r = least_squares(lambda p: self._f(p, X) - y, p0, bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
        self.p = best.x
        return self

    def predict(self, X):
        return self._f(self.p, X)


class Lin:
    """OLS s ~ ln(age) + W/C (3 parameters)."""
    def _F(self, X):
        return np.column_stack([np.ones(len(X)), np.log(X.age.values), (X.water / X.cement).values])

    def fit(self, X, y):
        self.p = np.linalg.lstsq(self._F(X), y, rcond=None)[0]; return self

    def predict(self, X):
        return self._F(X) @ self.p


class Mean:
    def fit(self, X, y):
        self.m = y.mean(); return self

    def predict(self, X):
        return np.full(len(X), self.m)


def feats(X):
    F = X.copy()
    F["lnage"] = np.log(F.age); F["wc"] = F.water / F.cement
    return F.drop(columns="age").values


def inner_folds(idx, seed, grouped):
    rng = np.random.default_rng(seed)
    if grouped:
        ug = rng.permutation(np.unique(groups[idx]))
        fmap = {g: i % 3 for i, g in enumerate(ug)}
        f = np.array([fmap[g] for g in groups[idx]])
    else:
        f = rng.permutation(len(idx)) % 3
    return f


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


class Ridge2:
    ALPHAS = np.logspace(-3, 2, 10)

    def __init__(self, seed, grouped):
        self.seed, self.grouped = seed, grouped

    def _mk(self, a):
        return make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=a))

    def fit(self, X, y, idx=None):
        F = feats(X); f = inner_folds(idx, self.seed, self.grouped)
        sc = [np.mean([rmse(self._mk(a).fit(F[f != k], y[f != k]).predict(F[f == k]), y[f == k]) for k in range(3)])
              for a in self.ALPHAS]
        self.alpha = self.ALPHAS[int(np.argmin(sc))]
        self.m = self._mk(self.alpha).fit(F, y); return self

    def predict(self, X):
        return self.m.predict(feats(X))


class GBT:
    def __init__(self, seed, grouped):
        self.seed, self.grouped = seed, grouped

    def fit(self, X, y, idx=None):
        rng = np.random.default_rng(self.seed)
        cfgs = [dict(learning_rate=float(10 ** rng.uniform(-2, -0.5)), max_iter=int(rng.integers(100, 601)),
                     max_leaf_nodes=int(rng.integers(4, 33)), min_samples_leaf=int(rng.integers(2, 21)),
                     l2_regularization=float(10 ** rng.uniform(-3, 1))) for _ in range(16)]
        F = X.values; f = inner_folds(idx, self.seed, self.grouped)
        mk = lambda c: HistGradientBoostingRegressor(random_state=0, early_stopping=False, **c)
        sc = [np.mean([rmse(mk(c).fit(F[f != k], y[f != k]).predict(F[f == k]), y[f == k]) for k in range(3)])
              for c in cfgs]
        self.cfg = cfgs[int(np.argmin(sc))]
        self.m = mk(self.cfg).fit(F, y); return self

    def predict(self, X):
        return self.m.predict(X.values)


def make(name, seed, grouped):
    return {"T": lambda: Mean(), "E1": lambda: Abrams(False), "E2": lambda: Abrams(True), "L": lambda: Lin(),
            "R": lambda: Ridge2(seed, grouped), "G": lambda: GBT(seed, grouped)}[name]()


def fit_model(name, seed, grouped, tr):
    m = make(name, seed, grouped)
    if name in ("R", "G"):
        return m.fit(X.iloc[tr], y[tr], idx=tr)
    return m.fit(X.iloc[tr], y[tr])


def outer_folds(seed, grouped):
    rng = np.random.default_rng(seed)
    if grouped:
        ug = rng.permutation(np.unique(groups))
        fmap = {g: i % K for i, g in enumerate(ug)}
        return np.array([fmap[g] for g in groups])
    return rng.permutation(n) % K


# ---------------- run ----------------
MODELS = ["T", "L", "E1", "E2", "R", "G"]
res = {}          # (split, model) -> array repeats x n of out-of-fold predictions
params, cover = [], []
ter = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))  # tercile of true strength
for split, grouped in [("P", True), ("S", False)]:
    for m in MODELS:
        res[(split, m)] = np.zeros((N_REPEATS, n))
    for rep in range(N_REPEATS):
        seed = rep
        fo = outer_folds(seed, grouped)
        for k in range(K):
            tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
            # calibration split inside the training fold (grouped for P, random for S)
            rng = np.random.default_rng(1000 + 10 * rep + k)
            if grouped:
                ug = rng.permutation(np.unique(groups[tr])); cal_g = set(ug[: len(ug) // 4])
                is_cal = np.array([g in cal_g for g in groups[tr]])
            else:
                is_cal = rng.permutation(len(tr)) < len(tr) // 4
            fit_idx, cal_idx = tr[~is_cal], tr[is_cal]
            for m in MODELS:
                mod = fit_model(m, 100 + rep, grouped, tr)
                res[(split, m)][rep, te] = mod.predict(X.iloc[te])
                if split == "P" and m in ("E1", "E2"):
                    params.append(dict(model=m, rep=rep, fold=k, **{f"p{i}": float(v) for i, v in enumerate(mod.p)}))
                # split-conformal 90% interval: refit on 75%, calibrate on 25%, test on held-out fold
                mc = fit_model(m, 100 + rep, grouped, fit_idx)
                r = np.abs(y[cal_idx] - mc.predict(X.iloc[cal_idx]))
                q = np.quantile(r, min(1.0, np.ceil((len(r) + 1) * 0.9) / len(r)))
                p = mc.predict(X.iloc[te])
                cover.append(dict(split=split, model=m, rep=rep, fold=k, coverage=float(np.mean(np.abs(y[te] - p) <= q)),
                                  **{f"cov_t{t}": float(np.mean((np.abs(y[te] - p) <= q)[ter[te] == t])) for t in range(3)},
                                  halfwidth=float(q)))
        print(split, "rep", rep, "done", round(time.time() - T0), "s", flush=True)

# ---------------- summaries ----------------
rng = np.random.default_rng(7)
ug = np.unique(groups)
members = [np.where(groups == g)[0] for g in ug]
B = 2000
boot_idx = [np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))]) for _ in range(B)]


def se_row(split, m):  # squared error per row averaged over repeats
    return ((res[(split, m)] - y) ** 2).mean(axis=0)


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


summary = {"n_groups": int(len(ug)), "runtime_seconds_total_before_summary": time.time() - T0}
for split in ("P", "S"):
    se = {m: se_row(split, m) for m in MODELS}
    for m in MODELS:
        pr = res[(split, m)]
        per_rep = [rmse(pr[r], y) for r in range(N_REPEATS)]
        bs = [np.sqrt(se[m][b].mean()) for b in boot_idx]
        summary[f"{split}/{m}"] = dict(
            rmse=float(np.sqrt(se[m].mean())), rmse_ci95=ci(bs), rmse_rep_mean=float(np.mean(per_rep)),
            rmse_rep_sd=float(np.std(per_rep, ddof=1)),
            mae=float(np.mean([np.abs(pr[r] - y).mean() for r in range(N_REPEATS)])),
            r2=float(np.mean([1 - ((pr[r] - y) ** 2).sum() / ((y - y.mean()) ** 2).sum() for r in range(N_REPEATS)])))
    for a, b in [("E1", "G"), ("E2", "G"), ("R", "G"), ("E1", "T"), ("E2", "E1"), ("E1", "L"), ("E1", "R")]:
        pt = float(np.sqrt(se[a].mean() / se[b].mean()))
        bs = [np.sqrt(se[a][i].mean() / se[b][i].mean()) for i in boot_idx]
        summary[f"{split}/ratio_{a}_over_{b}"] = dict(point=pt, ci95=ci(bs), contains_point=bool(ci(bs)[0] <= pt <= ci(bs)[1]))
    for m in MODELS:
        s = summary[f"{split}/{m}"]
        s["rmse_ci_contains_point"] = bool(s["rmse_ci95"][0] <= s["rmse"] <= s["rmse_ci95"][1])

pdf = pd.DataFrame(params)
names = {"E1": ["A", "B", "tau"], "E2": ["A", "B", "tau", "ks", "kf"]}
stab = {}
for m in ("E1", "E2"):
    d = pdf[pdf.model == m]
    for i, nm in enumerate(names[m]):
        v = d[f"p{i}"].values
        stab[f"{m}/{nm}"] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), cv=float(v.std(ddof=1) / abs(v.mean())),
                                 min=float(v.min()), max=float(v.max()))
summary["param_stability_P"] = stab
# full-data fits for the write-up
full = {}
for m in ("E1", "E2"):
    mod = Abrams(m == "E2").fit(X, y); full[m] = dict(zip(names[m], map(float, mod.p)))
    full[m]["in_sample_rmse"] = rmse(mod.predict(X), y)
summary["full_data_fit"] = full
cdf = pd.DataFrame(cover)
summary["conformal90"] = {f"{s}/{m}": dict(coverage_mean=float(g.coverage.mean()), coverage_fold_sd=float(g.coverage.std(ddof=1)),
                                           halfwidth_mean=float(g.halfwidth.mean()),
                                           **{f"cov_t{t}": float(g[f"cov_t{t}"].mean()) for t in range(3)})
                          for (s, m), g in cdf.groupby(["split", "model"])}
summary["runtime_seconds_total"] = time.time() - T0
pcorr = {m: pdf[pdf.model == m][[c for c in pdf.columns if c.startswith("p")]].corr().round(3).values.tolist() for m in ("E1", "E2")}
summary["param_corr_P"] = pcorr
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
pdf.to_csv(f"{OUT}/params_by_fold.csv", index=False)
cdf.to_csv(f"{OUT}/conformal_by_fold.csv", index=False)
for (s, m), a in res.items():
    pd.DataFrame(a.T, columns=[f"rep{r}" for r in range(N_REPEATS)]).assign(y=y, group=groups).to_csv(
        f"{OUT}/oof_{s}_{m}.csv", index=False)
print("done", round(time.time() - T0), "s")
