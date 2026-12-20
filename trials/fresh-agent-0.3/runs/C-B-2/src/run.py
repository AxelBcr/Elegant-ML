"""Nested repeated grouped CV: majority, OLR, multinomial LR, SVM, RF. Writes results/*."""
import json, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
d = pd.read_csv("data/raw/winequality-red.csv", sep=";")
feats = [c for c in d.columns if c != "quality"]
X = d[feats].to_numpy(float)
y = d.quality.to_numpy(int)
classes = np.arange(3, 9)
yi = y - 3
groups = pd.util.hash_pandas_object(d[feats], index=False).to_numpy()  # identical feature rows share a group
groups = pd.factorize(groups)[0]
N = len(y)

rng = np.random.default_rng(0)
SVM_CFG = [(10 ** rng.uniform(-1, 2), 10 ** rng.uniform(np.log10(0.003), np.log10(0.3))) for _ in range(8)]
RF_ALL = [(a, b) for a in (2, 3, 4, 6) for b in (1, 2, 3, 5)]
RF_CFG = [RF_ALL[i] for i in rng.choice(16, 8, replace=False)]
LR_C = list(10.0 ** np.arange(-3, 1.01, 4 / 7))[:8]


def full_proba(model_proba, model_classes):
    P = np.zeros((len(model_proba), 6))
    P[:, model_classes] = model_proba
    return P


class Majority:
    def fit(self, X, y):
        self.p = np.bincount(y, minlength=6) / len(y); return self
    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


LOGCOLS = [feats.index(c) for c in ["residual sugar", "chlorides", "free sulfur dioxide", "total sulfur dioxide", "sulphates"]]


class OLR:
    log = False
    def tf(self, X):
        X = X.copy()
        if self.log: X[:, LOGCOLS] = np.log1p(X[:, LOGCOLS])
        return X
    def fit(self, X, y):
        X = self.tf(X)
        self.sc = StandardScaler().fit(X)
        assert len(np.unique(y)) == 6
        m = OrderedModel(y, self.sc.transform(X), distr="logit")
        self.r = m.fit(method="bfgs", disp=False, maxiter=500)
        self.coef = np.asarray(self.r.params)[:X.shape[1]]
        return self
    def predict_proba(self, X):
        return np.asarray(self.r.model.predict(self.r.params, exog=self.sc.transform(self.tf(X))))


class OLRLog(OLR):
    log = True


class Sk:
    def __init__(self, est):
        self.est = est
    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.est.fit(self.sc.transform(X), y); return self
    def predict_proba(self, X):
        return full_proba(self.est.predict_proba(self.sc.transform(X)), self.est.classes_)


def make(kind, cfg):
    if kind == "majority": return Majority()
    if kind == "olr": return OLR()
    if kind == "olrlog": return OLRLog()
    if kind == "mlr": return Sk(LogisticRegression(C=cfg, max_iter=2000))
    if kind == "svm": return Sk(SVC(C=cfg[0], gamma=cfg[1], probability=True, random_state=0))
    if kind == "rf": return Sk(RandomForestClassifier(n_estimators=250, max_features=cfg[0], min_samples_leaf=cfg[1],
                                                       random_state=0, n_jobs=1))


GRIDS = {"mlr": LR_C, "svm": SVM_CFG, "rf": RF_CFG}


def tune(kind, Xtr, ytr, gtr, seed):
    inner = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    best, bacc = None, -1
    for cfg in GRIDS[kind]:
        accs = []
        for a, b in inner.split(Xtr, ytr, gtr):
            if kind == "svm":  # no probabilities needed for selection; keep identical estimator otherwise
                m = Sk(SVC(C=cfg[0], gamma=cfg[1], random_state=0)); m.sc = StandardScaler().fit(Xtr[a])
                m.est.fit(m.sc.transform(Xtr[a]), ytr[a]); pr = m.est.predict(m.sc.transform(Xtr[b]))
            else:
                pr = make(kind, cfg).fit(Xtr[a], ytr[a]).predict_proba(Xtr[b]).argmax(1)
            accs.append((pr == ytr[b]).mean())
        if np.mean(accs) > bacc: bacc, best = np.mean(accs), cfg
    return best


def ece(P, yt, bins=10):
    conf, pred = P.max(1), P.argmax(1)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == yt[m]).mean() - conf[m].mean())
    return e


def metrics(P, yt):
    pred = P.argmax(1)
    Y = np.eye(6)[yt]
    return dict(acc=(pred == yt).mean(), qwk=cohen_kappa_score(yt, pred, weights="quadratic"),
                mae=np.abs(pred - yt).mean(), within1=(np.abs(pred - yt) <= 1).mean(),
                logloss=-np.log(np.clip(P[np.arange(len(yt)), yt], 1e-12, None)).mean(),
                brier=((P - Y) ** 2).sum(1).mean(), ece=ece(P, yt))


KINDS = ["majority", "olr", "olrlog", "mlr", "svm", "rf"]
rows, preds, coefs, chosen = [], {k: np.zeros((5, N, 6)) for k in KINDS}, [], []
t0 = time.time()
for rep in range(5):
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
    for fold, (tr, te) in enumerate(outer.split(X, yi, groups)):
        for k in KINDS:
            cfg = tune(k, X[tr], yi[tr], groups[tr], rep * 10 + fold) if k in GRIDS else None
            m = make(k, cfg).fit(X[tr], yi[tr])
            P = m.predict_proba(X[te]); preds[k][rep, te] = P
            r = dict(model=k, rep=rep, fold=fold, n_test=len(te), cfg=str(cfg), **metrics(P, yi[te]))
            rows.append(r)
            if k == "olr": coefs.append(m.coef)
    print("rep", rep, "done", round(time.time() - t0), "s", flush=True)

pd.DataFrame(rows).to_csv("results/fold_metrics.csv", index=False)
np.savez_compressed("results/oof_probs.npz", y=yi, groups=groups, **{k: v.astype(np.float32) for k, v in preds.items()})
pd.DataFrame(coefs, columns=feats).to_csv("results/olr_coefs_per_fold.csv", index=False)
json.dump({"compute_seconds": time.time() - t0, "svm_cfgs": SVM_CFG, "rf_cfgs": RF_CFG, "lr_C": LR_C},
          open("results/run_info.json", "w"), indent=1)
print("total s", time.time() - t0)
