"""Summaries, paired intervals, decisions, OLR coefficient checks. Reads results/*, writes results/*."""
import json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.miscmodels.ordinal_model import OrderedModel
from sklearn.preprocessing import StandardScaler

z = np.load("results/oof_probs.npz")
y, g = z["y"], z["groups"]
KINDS = ["majority", "olr", "olrlog", "mlr", "svm", "rf"]
P = {k: z[k].astype(float) for k in KINDS}  # (rep, N, 6)
fm = pd.read_csv("results/fold_metrics.csv")
MET = ["acc", "qwk", "mae", "within1", "logloss", "brier", "ece"]

# ---- fold-level summary
summ = fm.groupby("model")[MET].agg(["mean", "std"]).round(4)
summ.to_csv("results/summary_fold_means.csv")


# ---- per-wine pooled scores (mean over repeats), for the group bootstrap
def pred(Pk, rule):
    if rule == "argmax": return Pk.argmax(-1)
    return np.clip(np.rint((Pk * np.arange(6)).sum(-1)), 0, 5).astype(int)  # expected-grade rounding


def wine_scores(k, rule="argmax"):
    pr = pred(P[k], rule)  # (rep, N)
    pl = -np.log(np.clip(P[k][:, np.arange(len(y)), y], 1e-12, None))
    return dict(acc=(pr == y).mean(0), within1=(np.abs(pr - y) <= 1).mean(0), mae=np.abs(pr - y).mean(0),
                logloss=pl.mean(0), brier=((P[k] - np.eye(6)[y]) ** 2).sum(-1).mean(0), pr=pr)


S = {(k, r): wine_scores(k, r) for k in KINDS for r in ("argmax", "round")}
ug = np.unique(g)
gi = [np.where(g == u)[0] for u in ug]
rng = np.random.default_rng(123)
B = 2000
boot_idx = [np.concatenate([gi[j] for j in rng.integers(0, len(gi), len(gi))]) for _ in range(B)]


def qwk_pooled(k, rule, idx):  # QWK over pooled predictions of all repeats, resampled wines
    pr = S[(k, rule)]["pr"][:, idx].ravel()
    return cohen_kappa_score(np.tile(y[idx], pr.size // len(idx)), pr, weights="quadratic")


def ece_pooled(k, idx, bins=10):
    Pk = P[k][:, idx].reshape(-1, 6); yt = np.tile(y[idx], P[k].shape[0])
    conf, pr = Pk.max(1), Pk.argmax(1)
    edges = np.linspace(0, 1, bins + 1); cells = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): cells.append([m.sum(), (pr[m] == yt[m]).sum(), conf[m].sum()])
    out, carry = 0.0, np.zeros(3)
    for c in cells:  # pool sparse bins (<20 obs) into next bin
        carry += c
        if carry[0] >= 20: out += carry[0] * abs(carry[1] / carry[0] - carry[2] / carry[0]); carry = np.zeros(3)
    if carry[0] > 0: out += carry[0] * abs(carry[1] / carry[0] - carry[2] / carry[0])
    return out / len(yt)


def stat(k, m, rule, idx):
    if m == "qwk": return qwk_pooled(k, rule, idx)
    if m == "ece": return ece_pooled(k, idx)
    return S[(k, rule)][m][idx].mean()


allidx = np.arange(len(y))
# fold-based N-B interval for argmax metrics from fold_metrics.csv
piv = {m: fm.pivot_table(index=["rep", "fold"], columns="model", values=m) for m in MET}


def nb(a, b, m, conf):
    dlt = (piv[m][a] - piv[m][b]).to_numpy(); k = len(dlt)
    se = np.sqrt(dlt.var(ddof=1) * (1 / k + 1 / 4))
    t = stats.t.ppf(0.5 + conf / 2, k - 1)
    return dlt.mean() - t * se, dlt.mean() + t * se


MARG = {"acc": 0.02, "qwk": 0.02, "within1": 0.02, "mae": 0.03}
rows = []


def compare(a, b, m, rule="argmax"):
    pt = stat(a, m, rule, allidx) - stat(b, m, rule, allidx)
    bs = np.array([stat(a, m, rule, ix) - stat(b, m, rule, ix) for ix in boot_idx])
    r = dict(a=a, b=b, metric=m, rule=rule, point=pt)
    for conf in (0.90, 0.95):
        lo, hi = np.quantile(bs, [(1 - conf) / 2, 1 - (1 - conf) / 2]); tag = int(conf * 100)
        r[f"boot{tag}_lo"], r[f"boot{tag}_hi"] = lo, hi
        if rule == "argmax" and m in MET:
            r[f"nb{tag}_lo"], r[f"nb{tag}_hi"] = nb(a, b, m, conf)
    r["wide90_lo"] = min(r["boot90_lo"], r.get("nb90_lo", np.inf)); r["wide90_hi"] = max(r["boot90_hi"], r.get("nb90_hi", -np.inf))
    r["boot_contains_point"] = bool(r["boot95_lo"] <= pt <= r["boot95_hi"])
    if "nb95_lo" in r: r["nb_contains_fold_mean"] = bool(r["nb95_lo"] <= (piv[m][a] - piv[m][b]).mean() <= r["nb95_hi"])
    if m in MARG:
        r["noninferior"] = bool(r["wide90_hi"] <= MARG[m]) if m == "mae" else bool(r["wide90_lo"] >= -MARG[m])
        if m == "mae": r["noninferior"] = bool(r["wide90_hi"] <= 0.03)
    rows.append(r)


for rule in ("argmax", "round"):
    for b in ("svm", "rf"):
        for m in ("acc", "qwk", "within1", "mae"):
            compare("olr", b, m, rule)
    compare("olr", "majority", "acc", rule)
for b in ("svm", "rf"):  # sensitivity: OLR with log inputs, tuned MLR; calibration diffs
    for m in ("acc", "qwk", "within1", "mae"):
        compare("olrlog", b, m); compare("mlr", b, m)
    for m in ("logloss", "brier", "ece"):
        compare("olr", b, m)
for m in ("acc", "qwk"): compare("olrlog", "olr", m)
cmp = pd.DataFrame(rows)
cmp.to_csv("results/comparisons.csv", index=False)

# pooled point metrics with bootstrap CI per model and rule
pm = []
for k in KINDS:
    for rule in ("argmax", "round"):
        for m in ("acc", "qwk", "within1", "mae", "logloss", "brier", "ece"):
            if rule == "round" and m in ("logloss", "brier", "ece"): continue
            bs = np.array([stat(k, m, rule, ix) for ix in boot_idx[:500]])
            pt = stat(k, m, rule, allidx)
            lo, hi = np.quantile(bs, [.025, .975])
            pm.append(dict(model=k, rule=rule, metric=m, point=pt, lo95=lo, hi95=hi, contains=bool(lo <= pt <= hi)))
pd.DataFrame(pm).to_csv("results/pooled_metrics.csv", index=False)

# ---- verdict
c = cmp[(cmp.rule == "argmax") & (cmp.a == "olr")]
def ok(b, m): return bool(c[(c.b == b) & (c.metric == m)].noninferior.iloc[0])
V = {b: {m: ok(b, m) for m in ("acc", "qwk", "within1", "mae")} for b in ("svm", "rf")}
strict = all(V[b][m] for b in V for m in ("acc", "qwk"))
tolerant = all(V[b][m] for b in V for m in ("within1", "mae"))
svm_only = all(V["svm"][m] for m in ("acc", "qwk")) and not strict
verdict = "holds" if strict else ("holds only under conditions" if (tolerant or svm_only) else "does not hold")
c1 = cmp[(cmp.b == "majority") & (cmp.rule == "argmax")].iloc[0]

# ---- C5: coefficient signs vs full-data fit, VIF
d = pd.read_csv("data/raw/winequality-red.csv", sep=";")
feats = [c_ for c_ in d.columns if c_ != "quality"]
Xs = StandardScaler().fit_transform(d[feats].to_numpy(float))
full = OrderedModel(d.quality.to_numpy() - 3, Xs, distr="logit").fit(method="bfgs", disp=False, maxiter=500)
beta = np.asarray(full.params)[:11]
fc = pd.read_csv("results/olr_coefs_per_fold.csv")
c5 = pd.DataFrame({"feature": feats, "full_coef_std": beta,
                   "sign_agree_frac": [(np.sign(fc[f]) == np.sign(b)).mean() for f, b in zip(feats, beta)],
                   "fold_coef_sd": fc.std().to_numpy(),
                   "vif": [variance_inflation_factor(Xs, i) for i in range(11)]})
c5.to_csv("results/olr_coef_stability.csv", index=False)

# proportional odds check: OLR vs multinomial LR in-sample log-lik / AIC on full data (descriptive)
from sklearn.linear_model import LogisticRegression
mn = LogisticRegression(C=1e6, max_iter=5000).fit(Xs, d.quality)
ll_m = -np.sum(-np.log(mn.predict_proba(Xs)[np.arange(len(d)), np.searchsorted(mn.classes_, d.quality)]))
ll_m = -(-np.log(mn.predict_proba(Xs)[np.arange(len(d)), np.searchsorted(mn.classes_, d.quality)])).sum()
po = dict(olr_loglik=float(full.llf), olr_k=11 + 5, mnl_loglik=float(ll_m), mnl_k=5 * 11 + 5)
po["olr_aic"] = 2 * po["olr_k"] - 2 * po["olr_loglik"]; po["mnl_aic"] = 2 * po["mnl_k"] - 2 * po["mnl_loglik"]

# class-wise recall (argmax) for OLR/SVM/RF, pooled
rec = {k: {int(q + 3): float((S[(k, "argmax")]["pr"][:, y == q] == q).mean()) for q in range(6)} for k in ("olr", "svm", "rf")}
ri = json.load(open("results/run_info.json"))
out = dict(verdict=verdict, noninferiority=V, C1_lift_ci95=[c1.boot95_lo, c1.boot95_hi], C1_point=c1.point,
           C1_pass=bool(c1.boot95_lo > 0.05), strict=strict, tolerant=tolerant, proportional_odds_check=po,
           recall_by_grade=rec, compute_seconds=ri["compute_seconds"])
json.dump(out, open("results/verdict.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
print(summ.to_string())
print(cmp[["a", "b", "metric", "rule", "point", "boot90_lo", "boot90_hi", "nb90_lo", "nb90_hi", "noninferior"]].round(4).to_string())
print(c5.round(3).to_string())
