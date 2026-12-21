"""Repeated grouped 5-fold CV (5 repeats) with nested tuning, per PLAN.md. Writes results/*.csv|json."""
import hashlib, json, pathlib, sys, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
root = pathlib.Path(__file__).resolve().parent.parent
res = root / "results"
res.mkdir(exist_ok=True)
df = pd.read_csv(root / "data" / "concrete.csv")
FEAT = list(df.columns[:-1])
X, y = df[FEAT], df["strength"].to_numpy()
# groups of identical-feature rows (duplicate guard)
SPLIT = sys.argv[1]  # "mix" (primary: group by the 7 non-age features) or "row" (secondary: identical rows)
gcols = [c for c in FEAT if c != "age"] if SPLIT == "mix" else FEAT
gid = df.groupby(gcols, sort=False).ngroup().to_numpy()
N_REP = 5 if SPLIT == "mix" else 1
N_FOLD, N_CFG, N_INNER = 5, 12, 3
res = res / SPLIT
res.mkdir(exist_ok=True)


class Parametric(BaseEstimator, RegressorMixin):
    """Abrams-type models fit by least squares on the MPa scale. kind in {age, sat, binder}."""
    def __init__(self, kind="age", n_starts=10, seed=0):
        self.kind, self.n_starts, self.seed = kind, n_starts, seed

    def _f(self, p, X):
        w, c = X["water"].to_numpy(), X["cement"].to_numpy()
        age = X["age"].to_numpy()
        if self.kind == "age":   # A exp(-B w/c) age^n
            return p[0] * np.exp(-p[1] * w / c) * age ** p[2]
        if self.kind == "sat":   # A exp(-B w/c) log(1+age/tau)
            return p[0] * np.exp(-p[1] * w / c) * np.log1p(age / p[2])
        b = c + X["slag"].to_numpy() + X["flyash"].to_numpy()  # binder
        return p[0] * np.exp(-p[1] * w / b + p[3] * X["sp"].to_numpy() / b) * age ** p[2]

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        lo = {"age": [0, 0, 0], "sat": [0, 0, 0.01], "binder": [0, 0, 0, -50]}[self.kind]
        hi = {"age": [1e4, 10, 1.5], "sat": [1e4, 10, 500], "binder": [1e4, 10, 1.5, 50]}[self.kind]
        best = None
        for _ in range(self.n_starts):
            p0 = [rng.uniform(20, 150), rng.uniform(0.5, 3), rng.uniform(0.05, 0.4)]
            if self.kind == "sat":
                p0[2] = rng.uniform(0.5, 20)
            if self.kind == "binder":
                p0.append(0.0)
            r = least_squares(lambda p: self._f(p, X) - y, p0, bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
        self.params_ = best.x
        return self

    def predict(self, X):
        return self._f(self.params_, X)


def folds(groups, seed, k=N_FOLD):
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ug)
    fold_of = {g: i % k for i, g in enumerate(perm)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def cfgs(kind, n=N_CFG):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        if kind == "gbr":
            out.append(dict(n_estimators=int(rng.choice([200, 400])), learning_rate=float(rng.choice([0.03, 0.06, 0.1])),
                            max_depth=int(rng.choice([2, 3, 4, 5])), subsample=float(rng.choice([0.7, 1.0])),
                            min_samples_leaf=int(rng.choice([1, 3, 5]))))
        else:
            md = rng.choice([0, 10, 20])
            out.append(dict(n_estimators=300, max_features=float(rng.choice([0.33, 0.5, 0.8, 1.0])),
                            min_samples_leaf=int(rng.choice([1, 2, 3, 5])), max_depth=None if md == 0 else int(md)))
    return out


def make(kind, cfg):
    cls = GradientBoostingRegressor if kind == "gbr" else RandomForestRegressor
    return cls(random_state=0, **cfg)


def tune(kind, Xtr, ytr, gtr, seed):
    best, bs = None, np.inf
    inner = folds(gtr, 1000 + seed, N_INNER)
    for cfg in cfgs(kind):
        err = []
        for a, b in inner:
            m = make(kind, cfg).fit(Xtr.iloc[a], ytr[a])
            err.append(np.mean((m.predict(Xtr.iloc[b]) - ytr[b]) ** 2))
        s = np.sqrt(np.mean(err))
        if s < bs:
            best, bs = cfg, s
    return best


class LinAge:
    def fit(self, X, y):
        self.m = LinearRegression().fit(self._t(X), y); return self
    @staticmethod
    def _t(X):
        Z = X.copy(); Z["age"] = np.log(Z["age"]); return Z
    def predict(self, X):
        return self.m.predict(self._t(X))


MODELS = ["M0_mean", "M1_abrams_age", "M2_abrams_sat", "M3_abrams_binder", "M4_linear", "M5_rf", "M6_gbr", "M7_gbr_default"]
t0 = time.time()
oof = {m: np.zeros((N_REP, len(y))) for m in MODELS}
fold_rows, param_rows, cov_rows, cfg_rows = [], [], [], []
CACHED = (res / "oof_predictions.npz").exists()
for rep in range(0 if CACHED else N_REP):
    for fi, (tr, te) in enumerate(folds(gid, rep)):
        Xtr, ytr, Xte = X.iloc[tr], y[tr], X.iloc[te]
        fitted = {
            "M0_mean": DummyRegressor().fit(Xtr, ytr),
            "M1_abrams_age": Parametric("age").fit(Xtr, ytr),
            "M2_abrams_sat": Parametric("sat").fit(Xtr, ytr),
            "M3_abrams_binder": Parametric("binder").fit(Xtr, ytr),
            "M4_linear": LinAge().fit(Xtr, ytr),
        }
        cg, cr = tune("gbr", Xtr, ytr, gid[tr], rep), tune("rf", Xtr, ytr, gid[tr], rep)
        cfg_rows.append(dict(rep=rep, fold=fi, gbr=json.dumps(cg), rf=json.dumps(cr)))
        fitted["M5_rf"] = make("rf", cr).fit(Xtr, ytr)
        fitted["M6_gbr"] = make("gbr", cg).fit(Xtr, ytr)
        fitted["M7_gbr_default"] = GradientBoostingRegressor(random_state=0).fit(Xtr, ytr)
        for m, mod in fitted.items():
            p = mod.predict(Xte)
            oof[m][rep, te] = p
            e = p - y[te]
            fold_rows.append(dict(rep=rep, fold=fi, model=m, rmse=float(np.sqrt(np.mean(e ** 2))),
                                  mae=float(np.mean(np.abs(e))), n=len(te)))
        for m in ["M1_abrams_age", "M2_abrams_sat", "M3_abrams_binder"]:
            param_rows.append(dict(rep=rep, fold=fi, model=m, **{f"p{i}": v for i, v in enumerate(fitted[m].params_)}))
        # split-conformal 90% intervals: 80% proper-train / 20% calibration inside the training fold
        ug = np.unique(gid[tr]); rng = np.random.default_rng(500 + rep * 10 + fi)
        calg = set(rng.choice(ug, size=int(0.2 * len(ug)), replace=False))
        cal = np.array([g in calg for g in gid[tr]])
        for m, mk in [("M1_abrams_age", lambda: Parametric("age")), ("M6_gbr", lambda: make("gbr", cg))]:
            mod = mk().fit(Xtr[~cal], ytr[~cal])
            r = np.abs(mod.predict(Xtr[cal]) - ytr[cal])
            k = int(np.ceil((len(r) + 1) * 0.9)); q = np.sort(r)[min(k, len(r)) - 1]
            pt = mod.predict(Xte)
            cov_rows.append(dict(rep=rep, fold=fi, model=m, coverage=float(np.mean(np.abs(pt - y[te]) <= q)),
                                 width=float(2 * q), n=len(te)))
    print(f"rep {rep} done {time.time() - t0:.0f}s", flush=True)

if CACHED:  # re-analyse the saved out-of-fold predictions without refitting (a json bug stopped the first pass)
    z = np.load(res / "oof_predictions.npz")
    oof = {m: z[m] for m in MODELS}
    fold_rows = pd.read_csv(res / "fold_metrics.csv").to_dict("records")
    param_rows = pd.read_csv(res / "abrams_params_per_fold.csv").to_dict("records")
    cov_rows = pd.read_csv(res / "conformal_coverage.csv").to_dict("records")
else:
    pd.DataFrame(fold_rows).to_csv(res / "fold_metrics.csv", index=False)
    pd.DataFrame(param_rows).to_csv(res / "abrams_params_per_fold.csv", index=False)
    pd.DataFrame(cov_rows).to_csv(res / "conformal_coverage.csv", index=False)
    pd.DataFrame(cfg_rows).to_csv(res / "selected_configs.csv", index=False)
    np.savez_compressed(res / "oof_predictions.npz", y=y, age=df.age.to_numpy(), gid=gid, **oof)

# bootstrap over groups on per-row squared errors averaged over repeats
mse_row = {m: ((oof[m] - y) ** 2).mean(0) for m in MODELS}
ug = np.unique(gid)
idx_by_g = [np.where(gid == g)[0] for g in ug]
rng = np.random.default_rng(123)
B = 2000
samples = [np.concatenate([idx_by_g[i] for i in rng.integers(0, len(ug), len(ug))]) for _ in range(B)]


def rmse_of(m, idx):
    return float(np.sqrt(mse_row[m][idx].mean()))


mae_row = {m: np.abs(oof[m] - y).mean(0) for m in MODELS}


allidx = np.arange(len(y))
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {"time_s": time.time() - t0, "models": {}, "comparisons": {}}
for m in MODELS:
    b = [rmse_of(m, s) for s in samples]
    pr = np.concatenate([oof[m][r] for r in range(N_REP)])
    mae = float(np.mean(np.abs(oof[m] - y)))
    ssr = ((oof[m] - y) ** 2).mean(); r2 = float(1 - ssr / np.mean((y - y.mean()) ** 2))
    out["models"][m] = dict(rmse=rmse_of(m, allidx), rmse_ci=ci(b), mae=mae, r2=r2)
pairs = [("M1_abrams_age", "M6_gbr"), ("M2_abrams_sat", "M6_gbr"), ("M3_abrams_binder", "M6_gbr"),
         ("M4_linear", "M6_gbr"), ("M5_rf", "M6_gbr"), ("M0_mean", "M1_abrams_age"), ("M1_abrams_age", "M4_linear"),
         ("M3_abrams_binder", "M5_rf"), ("M7_gbr_default", "M6_gbr"), ("M2_abrams_sat", "M1_abrams_age")]
for a, b_ in pairs:
    ratio = [rmse_of(a, s) / rmse_of(b_, s) for s in samples]
    diff = [rmse_of(a, s) - rmse_of(b_, s) for s in samples]
    pt_r = rmse_of(a, allidx) / rmse_of(b_, allidx); pt_d = rmse_of(a, allidx) - rmse_of(b_, allidx)
    mr = [mae_row[a][s].mean() / mae_row[b_][s].mean() for s in samples]
    pt_m = mae_row[a].mean() / mae_row[b_].mean()
    c = dict(ratio=pt_r, ratio_ci=ci(ratio), diff=pt_d, diff_ci=ci(diff), mae_ratio=float(pt_m), mae_ratio_ci=ci(mr))
    c["mae_ratio_ci_contains_point"] = bool(c["mae_ratio_ci"][0] <= pt_m <= c["mae_ratio_ci"][1])
    c["verdict_by_margin"] = {str(mg): ("equivalent" if c["ratio_ci"][1] <= 1 + mg else
                                        "not_equivalent" if c["ratio_ci"][0] > 1 + mg else "undecided")
                              for mg in (0.10, 0.25, 0.50)}
    c["ratio_ci_contains_point"] = bool(c["ratio_ci"][0] <= pt_r <= c["ratio_ci"][1])
    c["diff_ci_contains_point"] = bool(c["diff_ci"][0] <= pt_d <= c["diff_ci"][1])
    out["comparisons"][f"{a}_vs_{b_}"] = c
# by age band
age = df.age.to_numpy()
bands = {"age<=7": age <= 7, "age==28": age == 28, "age>28": age > 28}
out["age_band_rmse"] = {bn: {m: float(np.sqrt(mse_row[m][mk].mean())) for m in MODELS} | {"n": int(mk.sum())}
                        for bn, mk in bands.items()}
# per-fold summaries
fm = pd.DataFrame(fold_rows)
out["fold_rmse_mean_sd"] = {m: [float(g.rmse.mean()), float(g.rmse.std())] for m, g in fm.groupby("model")}
pm = pd.DataFrame(param_rows)
out["abrams_param_stability"] = {}
for m, g in pm.groupby("model"):
    cols = [c for c in g.columns if c.startswith("p")]
    out["abrams_param_stability"][m] = {c: dict(mean=float(g[c].mean()), sd=float(g[c].std()),
                                               cv=float(g[c].std() / abs(g[c].mean()))) for c in cols}
cv = pd.DataFrame(cov_rows)
out["conformal_90"] = {m: dict(coverage_pooled=float((g.coverage * g.n).sum() / g.n.sum()),
                               fold_coverage_sd=float(g.coverage.std()), width_mean=float(g.width.mean()))
                       for m, g in cv.groupby("model")}
out["top5pct_rows_share_of_sq_error"] = {}
for m in MODELS:
    s = np.sort(mse_row[m])[::-1]
    out["top5pct_rows_share_of_sq_error"][m] = float(s[: int(0.05 * len(s))].sum() / s.sum())
out["n_groups"] = int(len(ug))
out["split"] = SPLIT
out["sha256"] = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in ["PLAN.md", "PLAN_REVIEW.md"]}
(res / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
