"""Reproduce the red-wine ordinal-logit-vs-SVM/RF case. Usage: uv run python run_case.py [all|unique]"""
import json, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.svm import SVC
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
LV = np.arange(3, 9)  # grades 3..8
REPEATS, FOLDS, NBOOT = 5, 5, 2000
LOGCOLS = ["residual sugar", "chlorides", "free sulfur dioxide", "total sulfur dioxide", "sulphates"]

df = pd.read_csv("data_raw/winequality-red.csv", sep=";")
feat = [c for c in df.columns if c != "quality"]
if MODE == "unique":
    df = df.drop_duplicates().reset_index(drop=True)
X = df[feat].to_numpy(float)
y = df["quality"].to_numpy(int)
groups = pd.factorize(df[feat].round(6).astype(str).agg("|".join, axis=1))[0]
n = len(df)
logidx = [feat.index(c) for c in LOGCOLS]


def logt(A):
    A = A.copy()
    A[:, logidx] = np.log(A[:, logidx] + 1.0)
    return A


def full_proba(classes, P):
    out = np.zeros((P.shape[0], len(LV)))
    for j, c in enumerate(classes):
        out[:, c - 3] = P[:, j]
    return out


class Majority:
    def fit(self, X, y, g): self.p = np.bincount(y, minlength=9)[3:9] / len(y); return self
    def proba(self, X): return np.tile(self.p, (len(X), 1))


class OL:
    def __init__(self, log=False): self.log = log
    def _t(self, X): return logt(X) if self.log else X
    def fit(self, X, y, g):
        Xt = self._t(X); self.sc = StandardScaler().fit(Xt)
        yy = pd.Series(pd.Categorical(y, categories=LV, ordered=True))
        self.m = OrderedModel(yy, self.sc.transform(Xt), distr="logit")
        self.r = self.m.fit(method="bfgs", disp=False, maxiter=500)
        return self
    def proba(self, X): return np.asarray(self.m.predict(self.r.params, exog=self.sc.transform(self._t(X))))


class Skl:
    def __init__(self, est, point=False): self.est, self.point = est, point
    def fit(self, X, y, g): self.e = clone(self.est).fit(X, y); return self
    def proba(self, X):
        if self.point:
            r = np.clip(np.rint(self.e.predict(X)), 3, 8).astype(int)
            return np.eye(6)[r - 3]
        return full_proba(self.e.classes_, self.e.predict_proba(X))


class Tuned:
    """Grid search with grouped inner 3-fold CV on accuracy, refit with final estimator."""
    def __init__(self, make, grid, make_final=None): self.make, self.grid, self.mf = make, grid, make_final
    def fit(self, X, y, g):
        cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X, y, g))
        best, bs = None, -1
        for p in self.grid:
            s = np.mean([(clone(self.make(**p)).fit(X[a], y[a]).predict(X[b]) == y[b]).mean() for a, b in cv])
            if s > bs: best, bs = p, s
        self.best = best
        self.e = (self.mf or self.make)(**best).fit(X, y)
        return self
    def proba(self, X): return full_proba(self.e.classes_, self.e.predict_proba(X))


svm = lambda probability=False, **p: make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=probability, random_state=0, **p))
rf = lambda n_estimators=100, **p: RandomForestClassifier(n_estimators=n_estimators, random_state=0, n_jobs=1, **p)
MODELS = {
    "majority": lambda: Majority(),
    "ordinal_logit": lambda: OL(),
    "ordinal_logit_logx": lambda: OL(log=True),
    "multinomial_logit": lambda: Skl(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))),
    "linear_regression_rounded": lambda: Skl(make_pipeline(StandardScaler(), LinearRegression()), point=True),
    "svm_rbf": lambda: Tuned(svm, [dict(C=C, gamma=g) for C in (1, 10) for g in (0.03, 0.1, 0.3)],
                              lambda **p: svm(probability=True, **p)),
    "random_forest": lambda: Tuned(rf, [dict(min_samples_leaf=m) for m in (1, 2, 4)],
                                    lambda **p: rf(n_estimators=300, **p)),
    "hist_gradient_boosting": lambda: Skl(HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4,
                                                                          early_stopping=False, random_state=0)),
}


def median_class(P): return LV[(np.cumsum(P, 1) >= 0.5).argmax(1)]


# ---- cross-validation: oof[model] = list over repeats of (n,6) probability arrays
oof = {m: [] for m in MODELS}
tcpu = {m: 0.0 for m in MODELS}
for rep in range(REPEATS):
    folds = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=rep).split(X, y, groups))
    for m, mk in MODELS.items():
        P = np.zeros((n, 6)); t0 = time.process_time()
        for tr, te in folds:
            P[te] = mk().fit(X[tr], y[tr], groups[tr]).proba(X[te])
        tcpu[m] += time.process_time() - t0
        oof[m].append(P)
    print("repeat", rep, {m: round(t, 1) for m, t in tcpu.items()}, flush=True)

# ---- metrics. Rows = repeats stacked; weights = bootstrap multiplicity of the wine's duplicate group
Y = np.tile(y, REPEATS)
G = np.tile(groups, REPEATS)
cum_true = (Y[:, None] <= LV[None, :]).astype(float)


def per_row(P):
    P = np.vstack(P)
    mode, med = LV[P.argmax(1)], median_class(P)
    rps = ((np.cumsum(P, 1) - cum_true) ** 2).sum(1) / 5
    ll = -np.log(np.clip(P[np.arange(len(Y)), Y - 3], 1e-12, None))
    return dict(acc=(mode == Y).astype(float), within1=(np.abs(mode - Y) <= 1).astype(float),
                mae=np.abs(med - Y).astype(float), rps=rps, logloss=ll), mode, med


def qwk(a, b, w):
    O = np.zeros((6, 6)); np.add.at(O, (a - 3, b - 3), w)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = (np.arange(6)[:, None] - np.arange(6)[None, :]) ** 2
    return 1 - (W * O).sum() / (W * E).sum()


rows, modes, meds = {}, {}, {}
for m in MODELS:
    rows[m], modes[m], meds[m] = per_row(oof[m])
point = {m not in ("linear_regression_rounded",) for m in MODELS}
rng = np.random.default_rng(123)
ug = np.unique(groups)
W = np.stack([np.bincount(rng.choice(ug, len(ug)), minlength=groups.max() + 1)[groups] for _ in range(NBOOT)])  # (B,n)
Wt = np.tile(W, (1, REPEATS)).astype(float)  # (B, REPEATS*n)
W1 = np.ones((1, len(Y)))


def stats(m, w):  # w: (B,N) -> dict name->(B,)
    out = {k: (w @ v) / w.sum(1) for k, v in rows[m].items()}
    out["qwk"] = np.array([qwk(Y, meds[m], wi) for wi in w])
    return out


res = {}
for m in MODELS:
    s_pt = stats(m, W1); s_bt = stats(m, Wt)
    probabilistic = m not in ("linear_regression_rounded",)
    res[m] = {k: dict(est=float(s_pt[k][0]), lo=float(np.percentile(s_bt[k], 2.5)), hi=float(np.percentile(s_bt[k], 97.5)))
              for k in s_pt if probabilistic or k not in ("rps", "logloss")}
    res[m]["cpu_seconds_total"] = tcpu[m]
    # spread across the 5 CV repeats (accuracy)
    res[m]["acc_by_repeat"] = [float((oof[m][r].argmax(1) + 3 == y).mean()) for r in range(REPEATS)]

# paired differences vs ordinal logit (comparator - OL); positive acc diff = comparator better, positive mae diff = comparator worse
base_b = stats("ordinal_logit", Wt); base_p = stats("ordinal_logit", W1)
diffs = {}
for m in MODELS:
    if m == "ordinal_logit": continue
    sb, sp = stats(m, Wt), stats(m, W1)
    diffs[m] = {k: dict(est=float(sp[k][0] - base_p[k][0]), lo=float(np.percentile(sb[k] - base_b[k], 2.5)),
                        hi=float(np.percentile(sb[k] - base_b[k], 97.5)))
                for k in ("acc", "within1", "mae", "qwk") + (("rps", "logloss") if m != "linear_regression_rounded" else ())}

# non-inferiority per pre-registered rule
noninf = {}
# rule is on how much BETTER the comparator is: acc: (comparator - OL) < +0.02; MAE: (OL - comparator) < +0.02
for m in ("svm_rbf", "random_forest", "hist_gradient_boosting"):
    mae_gap_hi = float(np.percentile(base_b["mae"] - stats(m, Wt)["mae"], 97.5))
    noninf[m] = dict(acc_gap_hi=diffs[m]["acc"]["hi"], acc_ok=bool(diffs[m]["acc"]["hi"] < 0.02),
                     mae_gap_hi=mae_gap_hi, mae_ok=bool(mae_gap_hi < 0.02))

# OL coefficients on all data + calibration of P(grade >= 6) by decile of OOF (repeat 0..4 pooled)
ol = OL().fit(X, y, groups)
k = len(feat)
cov = np.asarray(ol.r.cov_params()); se = np.sqrt(np.diag(cov))[:k]
coef = pd.DataFrame(dict(feature=feat, coef_per_sd=np.asarray(ol.r.params)[:k], se=se))
coef["odds_ratio_per_sd"] = np.exp(coef.coef_per_sd)
coef.to_csv(f"results/ol_coefficients_{MODE}.csv", index=False)
cal = {}
for m in ("ordinal_logit", "random_forest", "svm_rbf"):
    p6 = np.vstack(oof[m])[:, 3:].sum(1); yy = (Y >= 6).astype(float)
    q = pd.qcut(p6, 10, labels=False, duplicates="drop")
    cal[m] = pd.DataFrame(dict(pred=p6, obs=yy, bin=q)).groupby("bin").mean().round(4).to_dict("list")

cm = {m: pd.crosstab(pd.Series(Y, name="true"), pd.Series(modes[m], name="pred")).to_dict() for m in ("ordinal_logit", "svm_rbf", "random_forest")}
out = dict(mode=MODE, n=int(n), n_groups=int(len(ug)), class_counts={int(a): int(b) for a, b in zip(*np.unique(y, return_counts=True))},
           metrics=res, diffs_vs_ordinal_logit=diffs, noninferiority=noninf, calibration_p_ge6=cal, confusion=cm,
           total_cpu_seconds=float(sum(tcpu.values())), n_ol_params=int(len(ol.r.params)))
json.dump(out, open(f"results/results_{MODE}.json", "w"), indent=1, default=str)
with open("results/runs.jsonl", "a") as f:
    f.write(json.dumps(dict(mode=MODE, cpu_seconds=tcpu, total=out["total_cpu_seconds"])) + "\n")
tab = pd.DataFrame({m: {k: f"{v['est']:.3f} [{v['lo']:.3f},{v['hi']:.3f}]" for k, v in r.items() if isinstance(v, dict)} for m, r in res.items()}).T
tab.to_csv(f"results/metrics_table_{MODE}.csv")
print(tab.to_string()); print(json.dumps(noninf, indent=1)); print("total cpu", out["total_cpu_seconds"])
