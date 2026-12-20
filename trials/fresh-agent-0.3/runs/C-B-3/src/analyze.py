"""Metrics + grouped bootstrap intervals from out-of-fold probabilities. Usage: analyze.py <mode>"""
import sys, json
import numpy as np, pandas as pd

mode = sys.argv[1]
z = np.load(f"results/oof_{mode}.npz")
y, grp = z["y"], z["groups"]
MODELS = ["majority", "multinom", "olr", "svm", "rf"]
P = {m: z[m] for m in MODELS}                       # (rep, n, K)
R, n, K = P["rf"].shape


def olr_median(p):  # sensitivity decision rule: median of predictive distribution
    return (np.cumsum(p, -1) >= 0.5).argmax(-1)


PRED = {m: P[m].argmax(-1) for m in MODELS}
PRED["olr_median"] = olr_median(P["olr"]); P["olr_median"] = P["olr"]
NAMES = list(PRED)


def qwk(yt, yp):
    O = np.zeros((K, K)); np.add.at(O, (yt, yp), 1)
    W = (np.arange(K)[:, None] - np.arange(K)[None]) ** 2 / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def ece(p, yt, bins=10):
    conf, ok = p.max(-1), (p.argmax(-1) == yt)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(ok[b == i].mean() - conf[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any())


def metrics(m, idx):
    """Metrics pooled over repeats on wines idx (with multiplicity)."""
    p = P[m][:, idx].reshape(-1, K); pr = PRED[m][:, idx].reshape(-1); yt = np.tile(y[idx], R)
    oh = np.eye(K)[yt]
    return dict(acc=(pr == yt).mean(), mae=np.abs(pr - yt).mean(), within1=(np.abs(pr - yt) <= 1).mean(),
                qwk=qwk(yt, pr), logloss=-np.log(np.clip(p[np.arange(len(yt)), yt], 1e-12, None)).mean(),
                brier=((p - oh) ** 2).sum(1).mean(), ece=ece(p, yt))


ug = np.unique(grp); members = {g: np.where(grp == g)[0] for g in ug}
rng = np.random.default_rng(123)
B = 2000
draws = [np.concatenate([members[g] for g in rng.choice(ug, len(ug))]) for _ in range(B)]
allidx = np.arange(n)
pt = {m: metrics(m, allidx) for m in NAMES}
bs = {m: pd.DataFrame([metrics(m, ix) for ix in draws]) for m in NAMES}

rows = []
for m in NAMES:
    for k, v in pt[m].items():
        lo, hi = np.percentile(bs[m][k], [2.5, 97.5])
        rows.append(dict(model=m, metric=k, estimate=v, lo=lo, hi=hi, contains=lo <= v <= hi))
pd.DataFrame(rows).to_csv(f"results/metrics_{mode}.csv", index=False)

# paired differences; sign convention: positive = OLR better for acc/within1/qwk; for mae/logloss we report OLR - other (negative = OLR better)
best_pt = max(["svm", "rf"], key=lambda m: pt[m]["acc"])
drows = []
for k in ["acc", "mae", "within1", "qwk", "logloss"]:
    pairs = [("olr", "majority"), ("olr", "multinom"), ("olr", "svm"), ("olr", "rf"), ("olr", "olr_median")]
    for a, b in pairs:
        est = pt[a][k] - pt[b][k]; bsd = bs[a][k] - bs[b][k]
        drows.append(dict(metric=k, contrast=f"{a} - {b}", estimate=est, lo=np.percentile(bsd, 2.5), hi=np.percentile(bsd, 97.5)))
    # max-of-two comparator chosen per resample (best = higher acc for acc; for the other metrics the better of the two)
    sign = -1 if k in ("mae", "logloss") else 1
    better = (lambda s, r: np.maximum(s, r)) if sign == 1 else (lambda s, r: np.minimum(s, r))
    est = pt["olr"][k] - better(pt["svm"][k], pt["rf"][k])
    bsd = bs["olr"][k] - better(bs["svm"][k], bs["rf"][k])
    drows.append(dict(metric=k, contrast="olr - best_of(svm,rf) [per-resample]", estimate=est, lo=np.percentile(bsd, 2.5), hi=np.percentile(bsd, 97.5)))
dd = pd.DataFrame(drows)
dd["contains"] = (dd.lo <= dd.estimate) & (dd.estimate <= dd.hi)
dd.to_csv(f"results/differences_{mode}.csv", index=False)

# decision for C1 / C2 on accuracy with tolerance 0.02
def band(lo, hi, tol=-0.02):
    return "holds" if lo > tol else ("fails" if hi < tol else "not established")
dec = {}
for c in ["olr - best_of(svm,rf) [per-resample]", "olr - svm", "olr - rf"]:
    r = dd[(dd.metric == "acc") & (dd.contrast == c)].iloc[0]
    dec[c] = dict(estimate=r.estimate, lo=r.lo, hi=r.hi, decision=band(r.lo, r.hi))
dec["best_of_svm_rf_by_point_accuracy"] = best_pt
# tolerance at which C1 would flip: the lower bound of d1 (claim holds when -tol >= -lo)
r = dd[(dd.metric == "acc") & (dd.contrast.str.startswith("olr - best_of"))].iloc[0]
dec["tolerance_needed_for_C1_to_hold"] = float(-r.lo)
json.dump(dec, open(f"results/decision_{mode}.json", "w"), indent=1)

# reliability table (pooled over repeats) for calibration
cal = []
for m in ["multinom", "olr", "svm", "rf"]:
    p = P[m].reshape(-1, K); yt = np.tile(y, R)
    conf, ok = p.max(-1), p.argmax(-1) == yt
    b = np.minimum((conf * 10).astype(int), 9)
    for i in range(10):
        if (b == i).any(): cal.append(dict(model=m, bin=i, n=int((b == i).sum()), mean_conf=conf[b == i].mean(), accuracy=ok[b == i].mean()))
pd.DataFrame(cal).to_csv(f"results/calibration_{mode}.csv", index=False)
print(pd.DataFrame(rows).query("metric in ['acc','mae','qwk','logloss','ece']").round(4).to_string())
print(dd.round(4).to_string()); print(json.dumps(dec, indent=1))
