import time, json, warnings, numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, log_loss, mean_absolute_error
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
t0 = time.time()
df = pd.read_csv("data/winequality-red.csv", sep=";")
X = df.drop(columns="quality").values.astype(float)
y = df.quality.values
classes = np.unique(y)
K = len(classes)
groups = pd.factorize(df.apply(lambda r: tuple(r.values), axis=1))[0]
print("rows", len(df), "unique", groups.max() + 1, "classes", dict(zip(*np.unique(y, return_counts=True))))


class OrdLogit:
    def __init__(self, quad=False):
        self.quad = quad

    def _f(self, X):
        Z = self.sc.transform(X)
        return np.hstack([Z, Z ** 2]) if self.quad else Z

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.m = OrderedModel(y, self._f(X), distr="logit").fit(method="bfgs", disp=False, maxiter=1000)
        return self

    def predict_proba(self, X):
        return self.m.model.predict(self.m.params, exog=self._f(X))


class Wrap:
    def __init__(self, est):
        self.est = est

    def fit(self, X, y):
        self.est.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(X)


class Maj:
    def fit(self, X, y):
        self.p = np.array([(y == c).mean() for c in classes])
        return self

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


def inner():
    return StratifiedKFold(3, shuffle=True, random_state=0)


def svm():
    return GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=0)),
                        {"svc__C": [1, 10], "svc__gamma": [0.03, 0.1]}, cv=inner(), n_jobs=1)


def rf():
    return GridSearchCV(RandomForestClassifier(300, random_state=0, n_jobs=1),
                        {"max_features": ["sqrt", 0.5]}, cv=inner(), n_jobs=1)


models = {
    "majority": Maj,
    "ordinal_logit": lambda: OrdLogit(),
    "ordinal_logit_quad": lambda: OrdLogit(quad=True),
    "multinomial_lr": lambda: Wrap(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))),
    "svm_rbf": lambda: Wrap(svm()),
    "random_forest": lambda: Wrap(rf()),
}
rows = []
timing = {m: 0.0 for m in models}
for rep in range(4):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
    for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
        assert set(np.unique(y[tr])) == set(classes)
        for name, mk in models.items():
            s = time.time()
            m = mk().fit(X[tr], y[tr])
            P = m.predict_proba(X[te])
            assert P.shape[1] == K
            pred = classes[P.argmax(1)]
            rows.append(dict(rep=rep, fold=fold, model=name, n=len(te),
                             acc=accuracy_score(y[te], pred),
                             qwk=cohen_kappa_score(y[te], pred, weights="quadratic"),
                             mae=mean_absolute_error(y[te], pred),
                             macro_f1=f1_score(y[te], pred, average="macro"),
                             logloss=log_loss(y[te], np.clip(P, 1e-9, 1), labels=classes)))
            timing[name] += time.time() - s
    print("rep", rep, "done", round(time.time() - t0), "s", flush=True)

R = pd.DataFrame(rows)
R.to_csv("results/fold_metrics.csv", index=False)
summ = R.groupby("model")[["acc", "qwk", "mae", "macro_f1", "logloss"]].agg(["mean", "std"]).round(4)
summ.to_csv("results/summary.csv")
print(summ.to_string())

out = []
piv = {mt: R.pivot_table(index=["rep", "fold"], columns="model", values=mt) for mt in ["acc", "qwk", "mae", "logloss"]}
for ref in ["svm_rbf", "random_forest", "multinomial_lr", "ordinal_logit_quad"]:
    for mt, P in piv.items():
        d = (P["ordinal_logit"] - P[ref]).values
        n = len(d)
        se = np.sqrt((1 / n + 0.25) * d.var(ddof=1))
        t = stats.t.ppf(0.975, n - 1)
        better = (d < 0) if mt in ("mae", "logloss") else (d > 0)
        out.append(dict(metric=mt, ordinal_logit_minus=ref, mean_diff=d.mean(), ci_lo=d.mean() - t * se,
                        ci_hi=d.mean() + t * se, frac_folds_ordinal_better=float(better.mean())))
C = pd.DataFrame(out).round(4)
C.to_csv("results/paired_vs_ordinal_logit.csv", index=False)
print(C.to_string())

ol = OrdLogit().fit(X, y)
names = list(df.columns[:-1]) + [f"cut_raw{i}" for i in range(K - 1)]
pd.Series(np.asarray(ol.m.params), index=names).to_csv("results/ordinal_logit_full_fit_params.csv")
json.dump({"seconds_total": time.time() - t0, "seconds_by_model": timing, "n_params_ordinal": len(ol.m.params)},
          open("results/runtime.json", "w"), indent=1)
print(timing, time.time() - t0)
