"""Nested, grouped, repeated CV for all models. Usage: run_cv.py <mode: grouped|random> <n_repeats>
Saves out-of-fold class probabilities to results/oof_<mode>.npz and chosen configs to results/configs_<mode>.csv."""
import sys, time, json
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
import mord

mode, n_rep = sys.argv[1], int(sys.argv[2])
d = pd.read_csv("data/winequality-red.csv", sep=";")
X = d.drop(columns="quality").to_numpy(float)
y = d.quality.to_numpy() - 3          # 0..5
n, K = len(y), 6
# group = identical feature rows (duplicates would otherwise straddle train/test)
grp = d.drop(columns="quality").apply(tuple, axis=1).factorize()[0] if mode == "grouped" else np.arange(n)


def folds(groups, k, seed):
    rng = np.random.default_rng(seed)
    u = np.unique(groups)
    f = np.empty(u.max() + 1, int)
    f[rng.permutation(u)] = np.arange(len(u)) % k
    return f[groups]


class Ord:  # mord wrapper: pipeline + aligned probabilities
    def __init__(self, alpha): self.alpha = alpha
    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.m = mord.LogisticAT(alpha=self.alpha, max_iter=2000).fit(self.sc.transform(X), y)
        return self
    def predict_proba(self, X): return self.m.predict_proba(self.sc.transform(X))
    def predict(self, X): return self.predict_proba(X).argmax(1)


rs = np.random.default_rng(7)
svm_cfg = [dict(C=2 ** rs.uniform(-2, 8), gamma=2 ** rs.uniform(-10, -1)) for _ in range(8)]
rf_cfg = [dict(max_features=int(rs.choice([2, 3, 4, 6, 8, 11])), min_samples_leaf=int(rs.choice([1, 2, 3, 5, 8]))) for _ in range(8)]
MODELS = {
    "majority": ([{}], lambda c, prob: DummyClassifier(strategy="prior")),
    "multinom": ([dict(C=c) for c in 10.0 ** np.linspace(-3, 2, 8)],
                 lambda c, prob: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **c))),
    "olr": ([dict(alpha=a) for a in 10.0 ** np.linspace(-3, 2, 8)], lambda c, prob: Ord(**c)),
    "svm": (svm_cfg, lambda c, prob: make_pipeline(StandardScaler(), SVC(probability=prob, random_state=0, **c))),
    "rf": (rf_cfg, lambda c, prob: RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1, **c)),
}


def align(m, Xte, cls):
    p = np.zeros((len(Xte), K)); p[:, cls] = m.predict_proba(Xte); return p


oof = {m: np.zeros((n_rep, n, K)) for m in MODELS}
rows, t0, times = [], time.time(), {m: 0.0 for m in MODELS}
for r in range(n_rep):
    fo = folds(grp, 5, r)
    for k in range(5):
        tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
        fi = folds(grp[tr], 3, 1000 + 10 * r + k)   # same inner folds for every model
        assert len(np.unique(y[tr])) == K
        for name, (cfgs, mk) in MODELS.items():
            t1 = time.time()
            best, bi = -1, 0
            if len(cfgs) > 1:
                for ci, c in enumerate(cfgs):
                    acc = np.mean([(mk(c, False).fit(X[tr][fi != j], y[tr][fi != j]).predict(X[tr][fi == j]) == y[tr][fi == j]).mean() for j in range(3)])
                    if acc > best: best, bi = acc, ci
            m = mk(cfgs[bi], True).fit(X[tr], y[tr])
            oof[name][r, te] = align(m, X[te], np.unique(y[tr]))
            times[name] += time.time() - t1
            rows.append(dict(repeat=r, fold=k, model=name, cfg=json.dumps(cfgs[bi]), inner_acc=best))
        print(f"rep {r} fold {k} elapsed {time.time()-t0:.0f}s", flush=True)
np.savez_compressed(f"results/oof_{mode}.npz", y=y, groups=grp, **oof)
pd.DataFrame(rows).to_csv(f"results/configs_{mode}.csv", index=False)
json.dump(dict(total_s=time.time() - t0, per_model_s=times), open(f"results/timing_{mode}.json", "w"), indent=1)
