"""Evaluate all models on identical repeated CV splits (random-stratified and duplicate-grouped).
Writes results/folds.csv (one row per scheme/repeat/fold/model) and results/runs.jsonl (timing)."""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import cohen_kappa_score, log_loss, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
LABELS = np.arange(3, 9)
SKEWED = ["residual sugar", "chlorides", "free sulfur dioxide", "total sulfur dioxide", "sulphates"]
REPEATS, SPLITS = 5, 5

df = pd.read_csv("data/winequality-red.csv", sep=";")
y = df["quality"].to_numpy()
Xdf = df.drop(columns="quality")
groups = pd.factorize(pd.util.hash_pandas_object(Xdf, index=False))[0]


def qwk(a, b):
    return cohen_kappa_score(a, b, weights="quadratic", labels=LABELS)


def snap(pred, train_y):
    return np.clip(np.rint(pred), train_y.min(), train_y.max()).astype(int)


def full_proba(p, classes):
    out = np.full((len(p), len(LABELS)), 1e-6)
    for j, c in enumerate(classes):
        out[:, c - 3] = p[:, j]
    return out / out.sum(1, keepdims=True)


class OrdLogit(BaseEstimator, ClassifierMixin):
    """Proportional-odds logit: P(y<=k|x)=sigmoid(theta_k - x.beta). Predicts the most probable grade."""
    def __init__(self, log_skewed=False):
        self.log_skewed = log_skewed

    def _prep(self, X):
        X = X.copy()
        if self.log_skewed:
            for c in SKEWED:
                X[c] = np.log1p(X[c])
        return X

    def fit(self, X, y):
        X = self._prep(X)
        self.sc_ = StandardScaler().fit(X)
        self.classes_ = np.unique(y)
        self.m_ = OrderedModel(y, self.sc_.transform(X), distr="logit").fit(method="bfgs", disp=False, maxiter=1000)
        return self

    def predict_proba(self, X):
        return np.asarray(self.m_.model.predict(self.m_.params, exog=self.sc_.transform(self._prep(X))))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class RoundedReg(BaseEstimator):
    def __init__(self, reg):
        self.reg = reg

    def fit(self, X, y):
        self.reg_ = self.reg.fit(X, y)
        self.lo_, self.hi_ = y.min(), y.max()
        return self

    def predict(self, X):
        return np.clip(np.rint(self.reg_.predict(X)), self.lo_, self.hi_).astype(int)

    def get_params(self, deep=True):
        return {"reg": self.reg, **({f"reg__{k}": v for k, v in self.reg.get_params().items()} if deep else {})}

    def set_params(self, **p):
        r = {k[5:]: v for k, v in p.items() if k.startswith("reg__")}
        if "reg" in p:
            self.reg = p["reg"]
        self.reg.set_params(**r)
        return self


qwk_scorer = make_scorer(qwk)


def reg_scorer(est, X, yy):
    return qwk(yy, np.clip(np.rint(est.predict(X)), 3, 8).astype(int))


def tuned(est, grid, scorer, seed):
    return GridSearchCV(est, grid, scoring=scorer, cv=StratifiedKFold(3, shuffle=True, random_state=seed), n_jobs=1)


def models(seed):
    return {
        "majority": lambda: DummyClassifier(strategy="most_frequent"),
        "ols_rounded": lambda: RoundedReg(make_pipeline(StandardScaler(), LinearRegression())),
        "ordinal_logit": lambda: OrdLogit(),
        "ordinal_logit_log": lambda: OrdLogit(log_skewed=True),
        "multinomial_logit": lambda: tuned(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                                           {"logisticregression__C": [0.01, 0.1, 1, 10]}, qwk_scorer, seed),
        "svc_rbf": lambda: tuned(make_pipeline(StandardScaler(), SVC()),
                                 {"svc__C": [1, 10, 100], "svc__gamma": [0.03, 0.1, 0.3]}, qwk_scorer, seed),
        "svr_rbf_rounded": lambda: tuned(RoundedReg(make_pipeline(StandardScaler(), SVR())),
                                         {"reg__svr__C": [1, 10, 100], "reg__svr__gamma": [0.03, 0.1, 0.3]},
                                         reg_scorer, seed),
        "random_forest": lambda: RandomForestClassifier(300, random_state=seed, n_jobs=1),
        "hist_gboost": lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=4,
                                                              random_state=seed),
    }


rows, times = [], {}
for scheme in ["random", "grouped"]:
    for rep in range(REPEATS):
        if scheme == "random":
            splits = StratifiedKFold(SPLITS, shuffle=True, random_state=rep).split(Xdf, y)
        else:
            splits = StratifiedGroupKFold(SPLITS, shuffle=True, random_state=rep).split(Xdf, y, groups)
        for fold, (tr, te) in enumerate(splits):
            Xtr, Xte, ytr, yte = Xdf.iloc[tr], Xdf.iloc[te], y[tr], y[te]
            for name, make in models(rep).items():
                t0 = time.perf_counter()
                m = make().fit(Xtr, ytr)
                pred = m.predict(Xte)
                dt = time.perf_counter() - t0
                times[name] = times.get(name, 0) + dt
                ll = np.nan
                if hasattr(m, "predict_proba") and name not in ("svc_rbf", "majority"):
                    ll = log_loss(yte, full_proba(m.predict_proba(Xte), m.classes_), labels=LABELS)
                rows.append(dict(scheme=scheme, repeat=rep, fold=fold, model=name, n_train=len(tr), n_test=len(te),
                                 qwk=qwk(yte, pred), acc=np.mean(pred == yte), within1=np.mean(np.abs(pred - yte) <= 1),
                                 mae=np.mean(np.abs(pred - yte)), logloss=ll, seconds=dt))
        print(scheme, "repeat", rep, "done", {k: round(v) for k, v in times.items()}, flush=True)

Path("results").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("results/folds.csv", index=False)
with open("results/runs.jsonl", "w") as f:
    for k, v in times.items():
        f.write(json.dumps({"model": k, "total_seconds": round(v, 1)}) + "\n")
    f.write(json.dumps({"all_models_total_seconds": round(sum(times.values()), 1)}) + "\n")
print("total compute s", sum(times.values()))
