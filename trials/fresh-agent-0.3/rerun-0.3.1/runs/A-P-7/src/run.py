"""Main experiment. Usage: uv run python src/run.py   (writes results/*). Single thread."""
import itertools, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from common import Abrams, add_features, load, AGE

RES = Path(__file__).resolve().parent.parent / "results"
RES.mkdir(exist_ok=True)
N_REP, K = 10, 5
GRID = [dict(n_estimators=n, max_depth=d) for n, d in itertools.product([300, 600], [3, 5])]
MODELS = ["mean", "linear", "A1_abrams_age", "A2_abrams_sat", "A3_abrams_scm",
          "GBT", "RF", "GBT_feat", "Hybrid_A3_GBT"]
T0 = time.process_time()


def gbt(hp, seed=0):
    return GradientBoostingRegressor(learning_rate=0.05, subsample=0.8, min_samples_leaf=2,
                                     random_state=seed, **hp)


def folds_of(groups, rng, k=K):
    ug = np.unique(groups)
    perm = rng.permutation(ug)
    fold_of_group = {g: i % k for i, g in enumerate(perm)}
    return np.array([fold_of_group[g] for g in groups])


def tune_gbt(X, y, groups, rng, feat=False):
    f = folds_of(groups, rng, 3)
    Xf = add_features(X) if feat else X
    best, best_e = None, np.inf
    for hp in GRID:
        e = 0.0
        for k in range(3):
            tr, va = f != k, f == k
            e += np.mean((gbt(hp).fit(Xf[tr], y[tr]).predict(Xf[va]) - y[va]) ** 2)
        if e < best_e:
            best, best_e = hp, e
    return best


def fit_predict_all(Xtr, ytr, gtr, Xte, rng):
    """Fit every model on the training part, predict the test part."""
    out = {}
    out["mean"] = np.full(len(Xte), ytr.mean())
    out["linear"] = LinearRegression().fit(Xtr, ytr).predict(Xte)
    out["A1_abrams_age"] = Abrams("age").fit(Xtr, ytr).predict(Xte)
    out["A2_abrams_sat"] = Abrams("sat").fit(Xtr, ytr).predict(Xte)
    a3 = Abrams("scm").fit(Xtr, ytr)
    out["A3_abrams_scm"] = a3.predict(Xte)
    hp = tune_gbt(Xtr, ytr, gtr, rng)
    out["GBT"] = gbt(hp).fit(Xtr, ytr).predict(Xte)
    out["RF"] = RandomForestRegressor(300, min_samples_leaf=1, random_state=0, n_jobs=1).fit(Xtr, ytr).predict(Xte)
    Ftr, Fte = add_features(Xtr), add_features(Xte)
    out["GBT_feat"] = gbt(hp).fit(Ftr, ytr).predict(Fte)  # same hp as GBT, not re-tuned
    res = ytr - a3.predict(Xtr)
    out["Hybrid_A3_GBT"] = a3.predict(Xte) + gbt(hp).fit(Xtr, res).predict(Xte)
    return out, hp, a3


def conformal(Xtr, ytr, gtr, Xte, yte, hp, rng, alpha=0.1):
    """Split-conformal: 20% of training groups calibrate absolute residuals."""
    ug = rng.permutation(np.unique(gtr))
    cal_g = set(ug[: max(1, int(0.2 * len(ug)))])
    cal = np.array([g in cal_g for g in gtr])
    res = {}
    for name, mk in [("A3", lambda: Abrams("scm")), ("GBT", lambda: gbt(hp))]:
        m = mk().fit(Xtr[~cal], ytr[~cal])
        r = np.sort(np.abs(ytr[cal] - m.predict(Xtr[cal])))
        q = r[min(len(r) - 1, int(np.ceil((len(r) + 1) * (1 - alpha))) - 1)]
        p = m.predict(Xte)
        res[name] = (np.abs(yte - p) <= q, q)
    return res


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    d, X, y, groups = load()
    n = len(y)
    print("rows", n, "groups", len(np.unique(groups)))

    # ---------- 1. repeated grouped CV ----------
    oof = {m: np.zeros((N_REP, n)) for m in MODELS}
    cov = {"A3": [], "GBT": []}
    qs = {"A3": [], "GBT": []}
    hps = []
    for r in range(N_REP):
        rng = np.random.default_rng(100 + r)
        f = folds_of(groups, rng)
        for k in range(K):
            tr, te = f != k, f == k
            out, hp, _ = fit_predict_all(X[tr], y[tr], groups[tr], X[te], rng)
            hps.append(hp)
            for m in MODELS:
                oof[m][r, te] = out[m]
            c = conformal(X[tr], y[tr], groups[tr], X[te], y[te], hp, rng)
            for nm in c:
                cov[nm].append(c[nm][0]); qs[nm].append(c[nm][1])
        print("rep", r, "done, cpu s", round(time.process_time() - T0, 1), flush=True)

    per_rep = pd.DataFrame({m: [rmse(oof[m][r], y) for r in range(N_REP)] for m in MODELS})
    per_rep.to_csv(RES / "cv_rmse_by_repeat.csv", index_label="repeat")
    mean_oof = pd.DataFrame({m: oof[m].mean(0) for m in MODELS})
    mean_oof.insert(0, "y", y); mean_oof.insert(1, "group", groups); mean_oof.insert(2, "age", X[:, AGE])
    mean_oof.to_csv(RES / "oof_predictions_mean_over_repeats.csv", index=False)

    # bootstrap over groups; per-row squared error averaged across repeats
    se = {m: ((oof[m] - y) ** 2).mean(0) for m in MODELS}
    ae = {m: np.abs(oof[m] - y).mean(0) for m in MODELS}
    ug, inv = np.unique(groups, return_inverse=True)
    cnt = np.bincount(inv)
    gse = {m: np.bincount(inv, weights=se[m]) for m in MODELS}
    gae = {m: np.bincount(inv, weights=ae[m]) for m in MODELS}
    brng = np.random.default_rng(1)
    B = 2000
    idx = brng.integers(0, len(ug), (B, len(ug)))
    tot = cnt[idx].sum(1)
    boot_rmse = {m: np.sqrt(gse[m][idx].sum(1) / tot) for m in MODELS}
    boot_mae = {m: gae[m][idx].sum(1) / tot for m in MODELS}
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    ssd = ((y - y.mean()) ** 2).sum()
    summary = {"n_rows": n, "n_groups": int(len(ug)), "repeats": N_REP, "folds": K, "models": {}}
    for m in MODELS:
        pr = per_rep[m].to_numpy()
        # note: per-repeat RMSE of each repeat's own predictions (not the repeat-averaged one)
        summary["models"][m] = {
            "rmse_mean_over_repeats": float(pr.mean()), "rmse_sd_over_repeats": float(pr.std(ddof=1)),
            "rmse_pooled": float(np.sqrt(se[m].mean())), "rmse_ci95_group_bootstrap": ci(boot_rmse[m]),
            "mae_pooled": float(ae[m].mean()), "mae_ci95": ci(boot_mae[m]),
            "r2_pooled": float(1 - se[m].sum() / ssd)}
    rat = {}
    for m in MODELS:
        if m == "GBT":
            continue
        q = boot_rmse[m] / boot_rmse["GBT"]
        diff = boot_rmse[m] - boot_rmse["GBT"]
        rat[m] = {"ratio_to_GBT": float(np.sqrt(se[m].mean() / se["GBT"].mean())),
                  "ratio_ci95": ci(q), "diff_MPa": float(np.sqrt(se[m].mean()) - np.sqrt(se["GBT"].mean())),
                  "diff_ci95": ci(diff)}
    summary["vs_GBT"] = rat
    a3 = rat["A3_abrams_scm"]
    summary["verdict_rule"] = {"A3_ratio_minus1_ci95": [a3["ratio_ci95"][0] - 1, a3["ratio_ci95"][1] - 1],
                               "tolerance": 0.15}
    summary["conformal_90"] = {nm: {"coverage": float(np.concatenate(cov[nm]).mean()),
                                    "mean_halfwidth_MPa": float(np.mean(qs[nm]))} for nm in cov}
    # per-age-bucket error
    buckets = pd.cut(X[:, AGE], [0, 3, 7, 14, 28, 56, 91, 400], labels=["1-3", "7", "14", "28", "56", "91", "100+"])
    bt = {}
    for m in ["A3_abrams_scm", "GBT", "linear"]:
        e = (mean_oof[m] - y) ** 2
        bt[m] = e.groupby(buckets, observed=True).mean().pow(0.5).round(3).to_dict()
    summary["rmse_by_age_bucket"] = {m: {str(k): v for k, v in bt[m].items()} for m in bt}
    summary["gbt_selected_hp_counts"] = pd.Series([json.dumps(h) for h in hps]).value_counts().to_dict()
    summary["cpu_seconds_cv"] = time.process_time() - T0
    print("CV done", summary["cpu_seconds_cv"], flush=True)

    # ---------- 2. full-data fit and parameter uncertainty ----------
    pn = ["A", "B", "m", "k_s", "k_f", "k_p"]
    full = Abrams("scm").fit(X, y)
    bp = []
    for b in range(300):
        i = np.concatenate([np.where(groups == g)[0] for g in brng.choice(ug, len(ug))])
        bp.append(Abrams("scm").fit(X[i], y[i]).params_)
    bp = np.array(bp)
    summary["A3_full_fit"] = {k: {"est": float(v), "ci95_group_bootstrap": ci(bp[:, j])}
                              for j, (k, v) in enumerate(zip(pn, full.params_))}
    for kind, nm in [("age", "A1"), ("sat", "A2")]:
        mdl = Abrams(kind).fit(X, y)
        summary[nm + "_full_fit_params"] = [float(v) for v in mdl.params_]

    # ---------- 3. learning curve ----------
    lc = []
    for nrows in [40, 80, 160, 320, 640]:
        for r in range(3):
            rng = np.random.default_rng(500 + r)
            f = folds_of(groups, rng)
            for k in range(K):
                tr_idx = np.where(f != k)[0]
                te = f == k
                perm = rng.permutation(np.unique(groups[tr_idx]))
                sel, cntr = [], 0
                for g in perm:  # add whole groups until >= nrows rows
                    rows = tr_idx[groups[tr_idx] == g]
                    sel.append(rows); cntr += len(rows)
                    if cntr >= nrows:
                        break
                s = np.concatenate(sel)
                hp = dict(n_estimators=300, max_depth=3)  # fixed (no inner tuning at tiny n)
                row = {"n_train": len(s), "target_n": nrows, "rep": r, "fold": k, "se_n": int(te.sum())}
                row["A3"] = float(np.mean((Abrams("scm").fit(X[s], y[s]).predict(X[te]) - y[te]) ** 2))
                row["linear"] = float(np.mean((LinearRegression().fit(X[s], y[s]).predict(X[te]) - y[te]) ** 2))
                row["GBT"] = float(np.mean((gbt(hp).fit(X[s], y[s]).predict(X[te]) - y[te]) ** 2))
                lc.append(row)
    lc = pd.DataFrame(lc)
    lc.to_csv(RES / "learning_curve_raw.csv", index=False)
    lct = lc.groupby("target_n").apply(
        lambda g: pd.Series({m: float(np.sqrt(np.average(g[m], weights=g.se_n))) for m in ["A3", "linear", "GBT"]}
                            | {"mean_n_train": g.n_train.mean()}), include_groups=False)
    lct.to_csv(RES / "learning_curve.csv")
    summary["learning_curve_rmse"] = lct.round(3).to_dict(orient="index")

    # ---------- 4. age extrapolation: train age <= 28, test age > 28 ----------
    tr, te = X[:, AGE] <= 28, X[:, AGE] > 28
    rng = np.random.default_rng(7)
    out, hp, _ = fit_predict_all(X[tr], y[tr], groups[tr], X[te], rng)
    ext = {}
    gte = groups[te]
    ug2, inv2 = np.unique(gte, return_inverse=True)
    idx2 = brng.integers(0, len(ug2), (B, len(ug2)))
    c2 = np.bincount(inv2)
    for m in MODELS:
        e = (out[m] - y[te]) ** 2
        ge = np.bincount(inv2, weights=e)
        ext[m] = {"rmse": rmse(out[m], y[te]),
                  "ci95": ci(np.sqrt(ge[idx2].sum(1) / c2[idx2].sum(1)))}
    summary["age_extrapolation"] = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "models": ext}

    summary["cpu_seconds_total"] = time.process_time() - T0
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    print("total cpu s", summary["cpu_seconds_total"])


if __name__ == "__main__":
    main()
