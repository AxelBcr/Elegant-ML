"""Nested repeated CV for all models. Usage: run_cv.py {grouped|ungrouped|dedup} [repeats] [max_outer_folds]
Writes results/<mode>/oof.npz, folds, best params, OLR coefficients, runtime."""
import json, pathlib, sys, time, warnings
import numpy as np, pandas as pd
from scipy.stats import skew
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parent.parent
OLR_FAILS = []
MODE = sys.argv[1] if len(sys.argv) > 1 else "grouped"
REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
MAXF = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
K, INNER_K, N_CONF = 5, 3, 12
CLASSES = np.arange(3, 9)

df = pd.read_csv(ROOT / "data" / "winequality-red.csv", sep=";")
if MODE == "dedup":
    df = df.drop_duplicates().reset_index(drop=True)
FEATS = [c for c in df.columns if c != "quality"]
X = df[FEATS].to_numpy(float)
y = df["quality"].to_numpy(int)
n = len(y)
groups = pd.factorize(pd.Series([tuple(r) for r in X]))[0]
if MODE in ("ungrouped", "dedup"):
    groups = np.arange(n)


def fold_ids(idx_groups, yy, k, seed):
    """Shuffled stratified (on grade) group k-fold; returns fold index per row."""
    f = np.zeros(len(yy), int)
    sg = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for i, (_, te) in enumerate(sg.split(np.zeros(len(yy)), yy, idx_groups)):
        f[te] = i
    return f


# ---------- model fit/predict: return dict(cls, pt, proba or None) ----------
def full_proba(p, seen):
    out = np.zeros((p.shape[0], len(CLASSES)))
    for j, c in enumerate(seen):
        out[:, c - 3] = p[:, j]
    return out


def from_proba(P):
    cls = CLASSES[P.argmax(1)]
    pt = CLASSES[(np.cumsum(P, 1) >= 0.5).argmax(1)]  # median of predictive distribution
    return cls, pt


def olr_features(Xtr, Xte, log):
    if log:
        cols = [j for j in range(Xtr.shape[1]) if skew(Xtr[:, j]) > 1]
        Xtr, Xte = Xtr.copy(), Xte.copy()
        Xtr[:, cols] = np.log1p(Xtr[:, cols]); Xte[:, cols] = np.log1p(Xte[:, cols])
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def fit_olr(Xtr, ytr, Xte, cfg):
    A, B = olr_features(Xtr, Xte, cfg.get("log", False))
    try:
        m = OrderedModel(ytr, A, distr="logit")
        r = m.fit(method="bfgs", maxiter=2000, disp=False)
        if not r.mle_retvals.get("converged", True):
            raise RuntimeError("not converged")
        seen = np.unique(ytr)
        P = full_proba(m.predict(r.params, exog=B), seen)
        cls, pt = from_proba(P)
        return dict(cls=cls, pt=pt, proba=P, coef=np.asarray(r.params)[: A.shape[1]])
    except Exception as e:  # counted and reported; falls back to majority grade
        OLR_FAILS.append(str(e))
        c = np.bincount(ytr).argmax()
        P = np.zeros((len(Xte), 6)); P[:, c - 3] = 1
        return dict(cls=np.full(len(Xte), c), pt=np.full(len(Xte), c), proba=P, coef=np.full(A.shape[1], np.nan))


def fit_majority(Xtr, ytr, Xte, cfg):
    c = np.bincount(ytr).argmax()
    return dict(cls=np.full(len(Xte), c), pt=np.full(len(Xte), c), proba=None)


def rounded(pred):
    return np.clip(np.rint(pred), 3, 8).astype(int)


def fit_sk(make, regress):
    def f(Xtr, ytr, Xte, cfg):
        m = make(cfg).fit(Xtr, ytr)
        p = m.predict(Xte)
        if regress:
            p = rounded(p)
        out = dict(cls=p, pt=p, proba=None)
        if (not regress) and hasattr(m, "predict_proba"):
            out["proba"] = full_proba(m.predict_proba(Xte), m.classes_)
        return out
    return f


mk_lin = lambda c: LinearRegression()
mk_svr = lambda c: make_pipeline(StandardScaler(), SVR(C=c["C"], gamma=c["gamma"], epsilon=c["eps"]))
mk_svc = lambda c: make_pipeline(StandardScaler(), SVC(C=c["C"], gamma=c["gamma"]))
rf_kw = lambda c: dict(n_estimators=300 if c.get("final") else 100, max_features=c["mf"], min_samples_leaf=c["msl"],
                       max_depth=c["md"], random_state=0, n_jobs=1)
mk_rfr = lambda c: RandomForestRegressor(**rf_kw(c))
mk_rfc = lambda c: RandomForestClassifier(**rf_kw(c))

crng = np.random.default_rng(11)
def svm_cfgs(eps):
    return [dict(C=float(10 ** crng.uniform(-1, 2)), gamma=float(10 ** crng.uniform(-3, 0)),
                 eps=float(crng.uniform(0.05, 0.5)) if eps else 0.0) for _ in range(N_CONF)]
def rf_cfgs():
    return [dict(mf=float(crng.choice([0.2, 0.33, 0.5, 0.8, 1.0])), msl=int(crng.choice([1, 2, 3, 5, 8])),
                 md=[None, 8, 12, 20][int(crng.integers(4))]) for _ in range(N_CONF)]

# name -> (fit fn, config list, inner metric)
MODELS = {
    "MAJORITY": (fit_majority, [{}], "mae"),
    "OLR": (fit_olr, [{"log": False}], "mae"),
    "OLR-log": (fit_olr, [{"log": False}, {"log": True}], "mae"),
    "LINREG-round": (fit_sk(mk_lin, True), [{}], "mae"),
    "SVM-R": (fit_sk(mk_svr, True), svm_cfgs(True), "mae"),
    "SVM-C": (fit_sk(mk_svc, False), svm_cfgs(False), "acc"),
    "RF-R": (fit_sk(mk_rfr, True), rf_cfgs(), "mae"),
    "RF-C": (fit_sk(mk_rfc, False), rf_cfgs(), "acc"),
}


def score(res, yt, metric):
    return -np.abs(res["pt"] - yt).mean() if metric == "mae" else (res["cls"] == yt).mean()


def tune(fit, cfgs, metric, Xtr, ytr, gtr):
    if len(cfgs) == 1:
        return cfgs[0]
    f = fold_ids(gtr, ytr, INNER_K, 7)
    sc = []
    for cfg in cfgs:
        s = []
        for k in range(INNER_K):
            tr, va = f != k, f == k
            s.append(score(fit(Xtr[tr], ytr[tr], Xtr[va], cfg), ytr[va], metric))
        sc.append(np.mean(s))
    return cfgs[int(np.argmax(sc))]


out_dir = ROOT / "results" / MODE
out_dir.mkdir(parents=True, exist_ok=True)
oof = {m: {k: np.zeros((REPEATS, n), int) for k in ("cls", "pt")} for m in MODELS}
proba = {m: np.zeros((REPEATS, n, 6)) for m in ("OLR", "RF-C")}
folds = np.zeros((REPEATS, n), int)
best, coefs, runtime = [], [], {m: 0.0 for m in MODELS}
done = 0
t0 = time.time()
for r in range(REPEATS):
    folds[r] = fold_ids(groups, y, K, 1000 + r)
    for k in range(K):
        if done >= MAXF:
            break
        tr, te = folds[r] != k, folds[r] == k
        for name, (fit, cfgs, metric) in MODELS.items():
            t = time.time()
            cfg = tune(fit, cfgs, metric, X[tr], y[tr], groups[tr])
            res = fit(X[tr], y[tr], X[te], dict(cfg, final=True))
            runtime[name] += time.time() - t
            oof[name]["cls"][r, te] = res["cls"]; oof[name]["pt"][r, te] = res["pt"]
            if name in proba:
                proba[name][r, te] = res["proba"]
            best.append(dict(repeat=r, fold=k, model=name, cfg=cfg))
            if name == "OLR":
                coefs.append(dict(repeat=r, fold=k, **dict(zip(FEATS, map(float, res["coef"])))))
        done += 1
        print(f"repeat {r} fold {k} done, elapsed {time.time() - t0:.0f}s", flush=True)

np.savez_compressed(out_dir / "oof.npz", y=y, groups=groups, folds=folds,
                    **{f"{m}__{k}": v for m, d in oof.items() for k, v in d.items()},
                    **{f"{m}__proba": v for m, v in proba.items()})
pd.DataFrame(coefs).to_csv(out_dir / "olr_coefficients_per_fold.csv", index=False)
(out_dir / "best_params.json").write_text(json.dumps(best, indent=1))
(out_dir / "runtime.json").write_text(json.dumps(
    dict(total_seconds=time.time() - t0, olr_fit_failures=len(OLR_FAILS), olr_failure_msgs=OLR_FAILS[:5], per_model_seconds=runtime, outer_folds_run=done), indent=1))
print("total", time.time() - t0)
