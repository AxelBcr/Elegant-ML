"""Metrics, paired cluster-bootstrap CIs, decision cells, calibration, coefficient stability.
Usage: 03_analyze.py {grouped|ungrouped|dedup}"""
import json, pathlib, sys, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parent.parent
MODE = sys.argv[1] if len(sys.argv) > 1 else "grouped"
D = ROOT / "results" / MODE
z = np.load(D / "oof.npz")
y, groups, folds = z["y"], z["groups"], z["folds"]
R, n = folds.shape
MODELS = ["MAJORITY", "OLR", "OLR-log", "LINREG-round", "SVM-R", "SVM-C", "RF-R", "RF-C"]
CLASSES = np.arange(3, 9)
B, SEED = 2000, 42
MARGINS = [0.01, 0.03, 0.05]

_, gidx = np.unique(groups, return_inverse=True)
G = gidx.max() + 1
rng = np.random.default_rng(SEED)
W = np.stack([np.bincount(rng.integers(G, size=G), minlength=G) for _ in range(B)])  # B x G group counts
Wrow = W[:, gidx]  # B x n multiplicity of every wine in each resample (wines in a group share the count)


def qwk(yt, yp, w=None):
    w = np.ones(len(yt)) if w is None else w
    O = np.bincount((yt - 3) * 6 + (yp - 3), weights=w, minlength=36).reshape(6, 6)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    i = np.arange(6)
    Wt = (i[:, None] - i[None, :]) ** 2
    return 1 - (Wt * O).sum() / (Wt * E).sum()


err = {m: (z[f"{m}__cls"] != y).astype(float) for m in MODELS}      # R x n, 0/1 error of class prediction
ae = {m: np.abs(z[f"{m}__pt"] - y).astype(float) for m in MODELS}    # R x n, absolute grade error of point prediction
cls = {m: z[f"{m}__cls"] for m in MODELS}


def boot_mean(v):  # v: per-wine loss averaged over repeats -> point, boot distribution
    return v.mean(), (Wrow @ v) / Wrow.sum(1)


# ---- per-model metrics with CI ----
rows = []
for m in MODELS:
    pa, ba = boot_mean(err[m].mean(0)); pm, bm = boot_mean(ae[m].mean(0))
    q_pt = np.mean([qwk(y, cls[m][r]) for r in range(R)])
    q_b = np.mean([[qwk(y, cls[m][r], Wrow[b]) for r in range(R)] for b in range(B // 4)], axis=1)
    w1 = np.mean([(np.abs(cls[m][r] - y) <= 1).mean() for r in range(R)])
    fold_acc = [1 - err[m][r][folds[r] == k].mean() for r in range(R) for k in range(5)]
    fold_mae = [ae[m][r][folds[r] == k].mean() for r in range(R) for k in range(5)]
    ci = lambda b: np.percentile(b, [2.5, 97.5])
    rows.append(dict(model=m,
                     accuracy=1 - pa, acc_lo=1 - ci(ba)[1], acc_hi=1 - ci(ba)[0], acc_fold_sd=np.std(fold_acc, ddof=1),
                     mae=pm, mae_lo=ci(bm)[0], mae_hi=ci(bm)[1], mae_fold_sd=np.std(fold_mae, ddof=1),
                     qwk=q_pt, qwk_lo=ci(q_b)[0], qwk_hi=ci(q_b)[1], within1=w1))
met = pd.DataFrame(rows)
met["ci_contains_point"] = ((met.acc_lo <= met.accuracy) & (met.accuracy <= met.acc_hi) &
                            (met.mae_lo <= met.mae) & (met.mae <= met.mae_hi) &
                            (met.qwk_lo <= met.qwk) & (met.qwk <= met.qwk_hi))
met.round(4).to_csv(D / "metrics.csv", index=False)

# ---- paired comparisons; diff = loss(first) - loss(second), positive = first worse ----
def status(lo, hi, d, margin):
    if hi < margin:
        return "NON-INFERIOR"
    if lo > 0 and d > margin:
        return "INFERIOR"
    return "UNESTABLISHED"


def compare(a, b, kind, label, primary):
    L = err if kind == "accuracy" else ae
    d = L[a].mean(0) - L[b].mean(0)
    p, bd = boot_mean(d)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    r = dict(comparison=label, olr_variant=a, comparator=b, metric=kind, primary=primary, diff_loss=p, lo=lo, hi=hi,
             ci_contains_point=bool(lo <= p <= hi))
    for mg in MARGINS:
        r[f"status_margin_{mg}"] = status(lo, hi, p, mg)
    return r


cmp_rows = []
for k, (sv, rf) in {"accuracy": ("SVM-C", "RF-C"), "mae": ("SVM-R", "RF-R")}.items():
    cmp_rows += [compare("OLR", sv, k, f"OLR vs {sv}", True), compare("OLR", rf, k, f"OLR vs {rf}", True)]
for k in ("accuracy", "mae"):  # secondary
    for other in ("SVM-R", "SVM-C", "RF-R", "RF-C", "LINREG-round", "MAJORITY"):
        if not any(r["comparator"] == other and r["metric"] == k and r["olr_variant"] == "OLR" for r in cmp_rows):
            cmp_rows.append(compare("OLR", other, k, f"OLR vs {other}", False))
    for other in ("SVM-R", "SVM-C", "RF-R", "RF-C"):
        cmp_rows.append(compare("OLR-log", other, k, f"OLR-log vs {other}", False))
    # conservative secondary: better of the two SVMs / RFs by outer-test mean
    for fam, ms in (("SVM", ("SVM-R", "SVM-C")), ("RF", ("RF-R", "RF-C"))):
        L = err if k == "accuracy" else ae
        best = min(ms, key=lambda m: L[m].mean())
        cmp_rows.append(compare("OLR", best, k, f"OLR vs best-of-{fam} ({best})", False))
cmp = pd.DataFrame(cmp_rows)
cmp.round(4).to_csv(D / "comparisons.csv", index=False)

prim = cmp[cmp.primary]
def verdict(mg):
    s = prim[f"status_margin_{mg}"].tolist()
    comp = {}
    for _, r in prim.iterrows():
        comp.setdefault("SVM" if r.comparator.startswith("SVM") else "RF", []).append(r[f"status_margin_{mg}"])
    if all(x == "NON-INFERIOR" for x in s):
        return "holds"
    for c, v in comp.items():
        if all(x == "INFERIOR" for x in v) or (any(x == "INFERIOR" for x in v) and not any(x == "NON-INFERIOR" for x in v)):
            return "does not hold"
    return "holds only under conditions"
summary = {"mode": MODE, "n_wines": int(n), "repeats": int(R), "bootstrap_resamples": B,
           "c0_verdict_by_margin": {str(mg): verdict(mg) for mg in MARGINS},
           "all_cis_contain_point": bool(met.ci_contains_point.all() and cmp.ci_contains_point.all())}

if MODE == "grouped":
    # ---- calibration / probabilistic quality (pooled over repeats) ----
    def ll_brier_conf(P):
        pi = P[np.arange(R)[:, None], np.arange(n)[None, :], (y - 3)[None, :]]  # R x n prob of true class
        ll = -np.log(np.clip(pi, 1e-15, None)).mean(0)
        oh = np.eye(6)[y - 3]
        br = ((P - oh[None]) ** 2).sum(2).mean(0)
        top = P.max(2); hit = (P.argmax(2) == (y - 3)[None]).astype(float)
        return ll, br, top.mean(0), hit.mean(0)

    def ece(conf, hit, w, bins=10):
        e, idx = 0.0, np.minimum((conf * bins).astype(int), bins - 1)
        for b in range(bins):
            wb = w[idx == b]
            if wb.sum() > 0:
                e += wb.sum() / w.sum() * abs(np.average(hit[idx == b], weights=wb) - np.average(conf[idx == b], weights=wb))
        return e

    cal = {}
    stats = {}
    for m in ("OLR", "RF-C"):
        P = z[f"{m}__proba"]
        ll, br, conf, hit = ll_brier_conf(P)
        stats[m] = (ll, br, conf, hit)
        # nominal 80% prediction set coverage, per repeat averaged
        cov, size = [], []
        for r in range(R):
            o = np.argsort(-P[r], 1)
            sp = np.take_along_axis(P[r], o, 1)
            k = (np.cumsum(sp, 1) < 0.8).sum(1) + 1
            inset = np.array([(y[i] - 3) in o[i, :k[i]] for i in range(n)])
            cov.append(inset.mean()); size.append(k.mean())
        pl, bl = boot_mean(ll); pb, bb = boot_mean(br)
        e_pt = ece(conf, hit, np.ones(n))
        e_b = np.array([ece(conf, hit, Wrow[b].astype(float)) for b in range(B // 4)])
        cal[m] = dict(logloss=pl, logloss_ci=np.percentile(bl, [2.5, 97.5]).tolist(), brier=pb,
                      brier_ci=np.percentile(bb, [2.5, 97.5]).tolist(), ece10=e_pt,
                      ece10_ci=np.percentile(e_b, [2.5, 97.5]).tolist(), mean_top_prob=float(conf.mean()),
                      top_class_hit_rate=float(hit.mean()), set80_coverage=float(np.mean(cov)),
                      set80_mean_size=float(np.mean(size)))
    for nm, i in (("logloss", 0), ("brier", 1)):
        d = stats["OLR"][i] - stats["RF-C"][i]
        p, bd = boot_mean(d)
        cal[f"{nm}_diff_OLR_minus_RFC"] = dict(point=p, ci=np.percentile(bd, [2.5, 97.5]).tolist())
    # reliability table for OLR
    conf, hit = stats["OLR"][2], stats["OLR"][3]
    bins = np.minimum((conf * 10).astype(int), 9)
    pd.DataFrame([dict(bin=b / 10, n=int((bins == b).sum()), mean_conf=conf[bins == b].mean(),
                       hit_rate=hit[bins == b].mean()) for b in range(10) if (bins == b).any()]).round(4).to_csv(
        D / "olr_reliability.csv", index=False)
    summary["calibration"] = cal

    # ---- coefficient stability across the 15 outer refits ----
    X = pd.read_csv(ROOT / "data" / "winequality-red.csv", sep=";")
    feats = [c for c in X.columns if c != "quality"]
    coef = pd.read_csv(D / "olr_coefficients_per_fold.csv")[feats]
    Xs = StandardScaler().fit_transform(X[feats])
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    full = OrderedModel(X.quality.to_numpy(), Xs, distr="logit").fit(method="bfgs", maxiter=2000, disp=False)
    p = len(feats)
    fit = pd.DataFrame(dict(feature=feats, coef_per_sd=np.asarray(full.params)[:p], se=np.asarray(full.bse)[:p],
                            p_value=np.asarray(full.pvalues)[:p]))
    fit["odds_ratio_per_sd"] = np.exp(fit.coef_per_sd)
    fit["fold_mean"] = coef.mean().to_numpy(); fit["fold_sd"] = coef.std(ddof=1).to_numpy()
    fit["sign_consistency"] = [(np.sign(coef[f]) == np.sign(coef[f].mean())).mean() for f in feats]
    fit["significant"] = fit.p_value < 0.05
    fit["sd_lt_half_abs_mean"] = fit.fold_sd < 0.5 * fit.fold_mean.abs()
    fit.round(4).to_csv(D / "olr_full_fit_and_stability.csv", index=False)
    sig = fit[fit.significant]
    summary["params"] = dict(n_parameters=int(p + 5), significant_features=sig.feature.tolist(),
                             significant_all_stable=bool(sig.sd_lt_half_abs_mean.all()),
                             unstable_significant=sig[~sig.sd_lt_half_abs_mean].feature.tolist())
    # ---- proportional-odds check: slope of binary logit y>=k, standardised, k = 4..7 ----
    po = {"feature": feats}
    for k in (4, 5, 6, 7):
        r_ = sm.Logit((X.quality.to_numpy() >= k).astype(int), sm.add_constant(Xs)).fit(disp=False)
        po[f"y>={k}"] = np.asarray(r_.params)[1:]
    pod = pd.DataFrame(po)
    pod["ordinal_logit_slope"] = fit.coef_per_sd.to_numpy()
    pod["range_across_thresholds"] = pod[[f"y>={k}" for k in (4, 5, 6, 7)]].max(1) - pod[[f"y>={k}" for k in (4, 5, 6, 7)]].min(1)
    pod.round(3).to_csv(D / "proportional_odds_check.csv", index=False)
    summary["proportional_odds_max_range_feature"] = pod.sort_values("range_across_thresholds").iloc[-1][["feature", "range_across_thresholds"]].to_dict()

    # selected hyper-parameter spread
    bp = pd.DataFrame(json.load(open(D / "best_params.json")))
    bp = bp[bp.model.isin(["SVM-R", "SVM-C", "RF-R", "RF-C", "OLR-log"])]
    bp["cfg"] = bp.cfg.map(lambda c: json.dumps(c, sort_keys=True))
    bp.groupby(["model", "cfg"]).size().rename("times_selected").reset_index().to_csv(D / "selected_configs.csv", index=False)
    summary["olr_log_chosen_fraction"] = float((bp[bp.model == "OLR-log"].cfg.str.contains("true")).mean())

(D / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(met.round(3).to_string()); print(cmp.round(4).to_string()); print(json.dumps(summary, indent=1, default=float))
