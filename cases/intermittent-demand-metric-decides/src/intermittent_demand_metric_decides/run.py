"""The full experiment: python -m intermittent_demand_metric_decides.run [--part PART ...] [--smoke].

Parts: base (E1, E1-S, E2 main arms, claims, diagnostics; writes results/), a0..a13 (ablations; need base's cache in
data/cache/), secondary and checks (rank tables; the checks asked by the verified pass), all. --smoke runs on every 8th
part with 200 bootstrap resamples, writing results-smoke/.
"""

import argparse
import json
import os
import pickle
import platform
import sys
import time
from importlib.metadata import version

import numpy as np

from . import bootstrap as bs
from . import e1, e2, pooled
from .data import load, lag1_scales, sbc_class
from .evaluate import MARGIN, base_score, calibration, claims
from .fetch import CASE, DATA

T0 = time.time()
ABLATIONS = [f"a{k}" for k in range(14)]


def log(msg):
    print(f"[{time.time() - T0:7.0f} s] {msg}", flush=True)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


class Ctx:
    def __init__(self, args):
        d = load(log)
        self.smoke = args.smoke
        keep = np.arange(d.n) if not args.smoke else np.arange(0, d.n, 8)
        self.y, self.complete, self.observed = d.y[keep], d.complete[keep], d.observed[keep]
        self.s1, self.s2 = lag1_scales(self.y)
        zero_share = (self.y[:, :27] == 0).mean(1)
        self.H = self.complete & (self.s1 > 0) & (zero_share > 0.5)
        self.sbc = sbc_class(self.y)
        cls = np.where(np.isin(self.sbc, ["intermittent", "lumpy"]), self.sbc, "rest")
        vol = self.y[:, :27].mean(1)
        cuts = np.quantile(vol[self.complete], [1 / 3, 2 / 3])
        terc = np.digitize(vol, cuts)
        self.cells = np.array([f"{c}|volume tercile {t + 1}" for c, t in zip(cls, terc)])
        self.workers = args.workers
        self.B = 200 if args.smoke else 2000
        self.results = CASE / ("results-smoke" if args.smoke else "results")
        self.cache = DATA / ("cache-smoke" if args.smoke else "cache")
        self.results.mkdir(exist_ok=True)
        self.cache.mkdir(exist_ok=True)
        log(f"scoring sets: {int(self.complete.sum())} complete parts, {int((self.complete & (self.s1 > 0)).sum())} "
            f"with a positive scale, {int(self.H.sum())} in H")

    def scorer(self, **kw):
        return e2.Scorer(self.y, self.complete, self.s1, self.s2, self.H, B=self.B, **kw)

    def claims(self, point, decisions, **kw):
        sc = kw.pop("sc", None) or self.scorer()
        return claims(self.y, point, decisions, sc, self.s1, self.s2, **kw)

    def save(self, name, obj):
        with open(self.cache / name, "wb") as f:
            pickle.dump(obj, f)

    def load(self, name):
        path = self.cache / name
        if not path.exists():
            sys.exit(f"{path} is missing: run --part base first")
        with open(path, "rb") as f:
            return pickle.load(f)

    def write(self, rel_path, obj):
        path = self.results / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")


def _sklearn_job(args):
    X, t, tau = args
    return pooled.fit_quantile_sklearn(X, t, tau)


_BOOT = {}


def _boot_init(X, t, n_parts, rows_per_part):
    _BOOT.update(X=X, t=t, n=n_parts, r=rows_per_part)


def _boot_job(args):
    seed, tau = args
    X, t, n, r = _BOOT["X"], _BOOT["t"], _BOOT["n"], _BOOT["r"]
    pick = np.random.default_rng(seed).integers(0, n, n)
    idx = (pick[:, None] * r + np.arange(r)).ravel()
    bq, fq = pooled.fit_quantile_statsmodels(X[idx], t[idx], tau)
    bh, fh = pooled.fit_quantile(X[idx], t[idx], tau)
    miss = (fq - fh) / fh > 1e-4
    return (bh if miss else bq), bool(miss), (fq - fh) / fh


def solver_check(ctx, coefs):
    """statsmodels QuantReg on every main PQR fit; scikit-learn's primal HiGHS on the four fits at origin 48."""
    y, rows = ctx.y, []
    for (name, f), beta in coefs.items():
        if not name.startswith("PQR"):
            continue
        tau = float(name.split("-")[1])
        X, t, _, _ = pooled.design(y, f, horizon=1 if tau == 0.5 else 2)
        obj = pooled.pinball_mean(t - X @ beta, tau)
        bq, fq = pooled.fit_quantile_statsmodels(X, t, tau)
        rows.append({"fit": name, "origin": f, "objective_highs_dual": obj, "objective_quantreg": fq,
                     "rel_diff": (fq - obj) / obj, "max_abs_coef_diff": float(np.abs(bq - beta).max())})
    jobs, keys = [], []
    for tau in (0.5,) + e2.TAUS:
        X, t, _, _ = pooled.design(y, 48, horizon=1 if tau == 0.5 else 2)
        jobs.append((X, t, tau))
        keys.append(f"PQR-{tau}")
    t0 = time.time()
    with e2.pool(min(4, ctx.workers)) as ex:
        sk = list(ex.map(_sklearn_job, jobs))
    for key, (b, f) in zip(keys, sk):
        beta = coefs[(key, 48)]
        tau = float(key.split("-")[1])
        X, t, _, _ = pooled.design(y, 48, horizon=1 if tau == 0.5 else 2)
        obj = pooled.pinball_mean(t - X @ beta, tau)
        rows.append({"fit": key, "origin": 48, "objective_highs_dual": obj, "objective_sklearn_primal": f,
                     "rel_diff": (f - obj) / obj, "max_abs_coef_diff": float(np.abs(b - beta).max())})
    log(f"solver check: {len(rows)} comparisons, scikit-learn part {time.time() - t0:.0f} s; max |rel objective diff| "
        f"{max(abs(r['rel_diff']) for r in rows):.2e}")
    return rows


def params_check(ctx, coefs):
    """PARAMS: sum of coefficients across the 8 refits, and 200 bootstrap refits over parts at origin 48 per level."""
    out = {}
    for tau in e2.TAUS:
        sums = [float(coefs[(f"PQR-{tau}", f)].sum()) for f in e2.REFITS]
        m = np.mean(sums)
        out[tau] = {"sum_beta_by_refit": dict(zip(e2.REFITS, sums)), "mean": m,
                    "max_rel_dev": float(np.max(np.abs(np.array(sums) - m)) / abs(m)),
                    "stable": bool(np.max(np.abs(np.array(sums) - m)) <= 0.10 * abs(m))}
    n_boot = 20 if ctx.smoke else 200
    t0 = time.time()
    for tau in e2.TAUS:
        X, t, pid, _ = pooled.design(ctx.y, 48, horizon=2)
        n, r = ctx.y.shape[0], X.shape[0] // ctx.y.shape[0]
        with e2.pool(ctx.workers, initializer=_boot_init, initargs=(X, t, n, r)) as ex:
            res = list(ex.map(_boot_job, [(10_000 + k, tau) for k in range(n_boot)]))
        B = np.array([b for b, _, _ in res])
        lo, hi = np.percentile(B, [5, 95], axis=0)
        width = hi - lo
        out[tau].update({"bootstrap_refits": n_boot, "quantreg_missed_1e-4": int(sum(m for _, m, _ in res)),
                         "max_rel_objective_gap": float(max(g for _, _, g in res)),
                         "ci90_width_by_lag": width.tolist(), "max_ci90_width": float(width.max()),
                         "narrow": bool(width.max() < 0.1)})
    log(f"PARAMS bootstrap ({n_boot} refits x 3 levels): {time.time() - t0:.0f} s")
    out["pass"] = all(out[t]["stable"] and out[t]["narrow"] for t in e2.TAUS)
    return out


def coef_figure(ctx, coefs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    lags = np.arange(1, pooled.LAGS + 1)
    for name in ("PR", "PQR-0.5", "PQR-0.8", "PQR-0.9", "PQR-0.95"):
        b = coefs[(name, 48)]
        ax.plot(lags, b, marker="o", label=f"{name} (sum {b.sum():.2f})")
    ax.set_xlabel("lag k (months)")
    ax.set_ylabel("coefficient on normalised demand")
    ax.set_title("Pooled lag weights at the last refit (origin 48)")
    ax.axhline(0, color="grey", lw=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ctx.results / "coefficients.png", dpi=120)
    plt.close(fig)


def cost_figure(ctx, dec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=False)
    for ax, tau in zip(axes, e2.TAUS):
        rules = sorted(dec[tau], key=lambda r: dec[tau][r]["J"])
        ax.barh(rules, [dec[tau][r]["J"] / 1000 for r in rules],
                color=["C3" if r == "PQR" else "C0" for r in rules])
        ax.set_title(f"tau* = {tau}")
        ax.set_xlabel("cost J (thousand units of h)")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(ctx.results / "cost_by_rule.png", dpi=120)
    plt.close(fig)


def part_base(ctx):
    y = ctx.y
    out = {"hardware": {"machine": platform.machine(), "processor": platform.processor(), "cpus": os.cpu_count(),
                        "python": sys.version.split()[0], "workers": ctx.workers},
           "versions": {p: version(p) for p in ("numpy", "pandas", "scipy", "statsforecast", "lightgbm",
                                                "scikit-learn", "statsmodels")}}
    t0 = time.time()
    fc, info = e1.forecasts(y, ctx.workers, log)
    table = e1.score(y, fc)
    out["E1"] = {"table": table, "info": info, "C1": e1.c1(table) if not ctx.smoke else None}
    z = table["Zero"]["mean_mase"]
    out["E1"]["C2a"] = {"zero_mean_mase": z, "match": bool(0.740 <= z <= 0.755)}
    out["E1"]["table_unrounded"] = e1.score(y, fc, rounding=False)
    s = e1.e1s(y, ctx.complete)
    s["match_multistep"] = bool(66.4 <= s["R_multistep"] <= 70.4)
    s["match_ltd"] = bool(21.8 <= s["R_ltd"] <= 31.8)
    out["E1S"] = s
    out["timing_s"] = {"E1": time.time() - t0}
    ctx.save("e1.pkl", fc)
    log(f"E1: C1 {out['E1']['C1'] and out['E1']['C1']['n_match']}/16, zero mean MASE {z:.4f}; "
        f"E1-S R {s['R_multistep']:.2f} / LTD {s['R_ltd']:.2f}")
    t0 = time.time()
    point, decisions, extras = e2.run_arms(y, ctx.complete, ctx.workers, log=log)
    out["timing_s"]["E2_arms"] = time.time() - t0
    t0 = time.time()
    cl, tabs = ctx.claims(point, decisions)
    out["timing_s"]["E2_claims"] = time.time() - t0
    ctx.save("base.pkl", {"point": point, "decisions": decisions, "extras": extras, "selection": cl["selection"]})
    out["E2"] = {"claims": cl, **tabs, "croston_choice": extras["croston_choice"],
                 "gbm_tuning": extras["gbm_tuning"], "clipped_share": extras["clipped_share"],
                 "local_fallbacks": extras["local_fallbacks"]}
    log(f"E2 claims: { {k: v.get('state', v.get('reading', v.get('match'))) for k, v in cl.items() if k != 'selection'} }")
    t0 = time.time()
    sc = ctx.scorer()
    diag = {"UNC": {}, "THEORY": {}}
    for tau in e2.TAUS:
        cal = calibration(y, decisions[tau]["PQR"], tau, sc.parts, np.arange(27, 50), ctx.cells)
        diag["UNC"][tau] = cal
        d = tabs["decisions"][tau]["PQR"]
        diag["THEORY"][tau] = {"overshoot_share": d["overshoot"], "cost_pinball_gap": d["cost_pinball_gap"],
                               "identity_holds": d["overshoot"] <= 0.10 and d["cost_pinball_gap"] <= 0.05}
    cells = [c for t in e2.TAUS for c in diag["UNC"][t]["cells"].values()]
    diag["UNC"]["pass"] = all(diag["UNC"][t]["pass"] for t in e2.TAUS) and np.mean([c["pass"] for c in cells]) >= 0.8
    diag["UNC"]["cells_passing_share"] = float(np.mean([c["pass"] for c in cells]))
    diag["THEORY"]["i_pass"] = all(diag["THEORY"][t]["identity_holds"] for t in e2.TAUS)
    diag["THEORY"]["ii_pass"] = diag["UNC"]["cells_passing_share"] >= 0.8
    coefs = extras["coefs"]
    diag["PARAMS"] = params_check(ctx, coefs)
    diag["READ"] = {"coefficients_at_48": {n: coefs[(n, 48)].tolist() for n in
                                           ("PR", "PQR-0.5", "PQR-0.8", "PQR-0.9", "PQR-0.95")}}
    diag["solver_check"] = solver_check(ctx, coefs) if not ctx.smoke else None
    out["diagnostics"] = diag
    out["timing_s"]["diagnostics"] = time.time() - t0
    coef_figure(ctx, coefs)
    cost_figure(ctx, tabs["decisions"])
    write_csvs(ctx, out, coefs)
    out["timing_s"]["base_total"] = time.time() - T0
    ctx.write("metrics.json", out)
    log("base done")


def write_csvs(ctx, out, coefs):
    import pandas as pd
    pd.DataFrame(out["E1"]["table"]).T.to_csv(ctx.results / "e1.csv", float_format="%.4f")
    val, test = out["E2"]["validation"], out["E2"]["test"]
    rows = [{"arm": a, **{f"test_{k}": v for k, v in test[a].items()}, **{f"val_{k}": v for k, v in val[a].items()}}
            for a in test]
    pd.DataFrame(rows).to_csv(ctx.results / "e2_point.csv", index=False, float_format="%.4f")
    rows = [{"tau": t, "rule": r, **v} for t, d in out["E2"]["decisions"].items() for r, v in d.items()]
    pd.DataFrame(rows).to_csv(ctx.results / "e2_decisions.csv", index=False, float_format="%.5g")
    rows = [{"fit": n, "origin": f, **{f"lag{k + 1}": v for k, v in enumerate(b)}, "sum": b.sum()}
            for (n, f), b in coefs.items()]
    pd.DataFrame(rows).to_csv(ctx.results / "coefficients.csv", index=False, float_format="%.4f")


def summary(cl):
    """Compact view of C3 and C4 from a claims dict."""
    out = {}
    if "C3" in cl:
        c3 = cl["C3"]
        out["C3"] = {"state": c3["state"], **{k: [round(c3[k]["point"], 4), round(c3[k]["lo"], 4), round(c3[k]["hi"], 4)]
                                              for k in ("a", "b", "c")}}
    if "C4" in cl:
        out["C4"] = {str(t): {"comparator": v["comparator"], "delta": [round(v["point"], 4), round(v["lo"], 4),
                                                                       round(v["hi"], 4)], "reading": v["reading"]}
                     for t, v in cl["C4"]["levels"].items()}
        out["C4"]["match"] = cl["C4"]["match"]
    for k in ("C2c", "C5", "C6"):
        if k in cl:
            v = cl[k]
            out[k] = v.get("reading", v.get("state"))
    return out


def rebuild(ctx, base, point=None, g=None, pqr=None, cro=None, p=2):
    """Decision rules from (possibly replaced) point arms, LightGBM outputs and PQR levels."""
    point = point or base["point"]
    g = g or base["extras"]["gbm"]
    cro = cro or base["extras"]["cro"]
    return {tau: e2.decision_rules(ctx.y, point, cro, g, (pqr or {}).get(tau, base["decisions"][tau]["PQR"]), tau, p)
            for tau in e2.TAUS}


def a0(ctx, base):
    res = {}
    for mode in ("parts", "quarters"):
        cl, _ = ctx.claims(base["point"], base["decisions"], sc=ctx.scorer(mode=mode))
        res[mode] = summary(cl)
    return res


def a1(ctx, base):
    fc = ctx.load("e1.pkl")
    tab = e1.score(ctx.y, fc, rounding=False)
    res = {"E1_unrounded": {a: {k: tab[a][k] for k in ("mean_mase", "median_mase", "mean_mae", "mean_rmse")}
                            for a in tab}}
    res["E1_unrounded_C1"] = e1.c1(tab) if not ctx.smoke else None
    pt = {a: (np.round(F), s2) for a, (F, s2) in base["point"].items()}
    cro = {k: (np.round(F), s2) for k, (F, s2) in base["extras"]["cro"].items()}
    g = dict(base["extras"]["gbm"])
    g["tweedie@2"] = (np.round(g["tweedie@2"][0]), g["tweedie@2"][1])
    cl, _ = ctx.claims(pt, rebuild(ctx, base, pt, g, cro=cro))
    res["E2_rounded"] = summary(cl)
    return res


def a2(ctx, base):
    keep = ctx.complete
    fc = ctx.load("e1.pkl")
    yc = ctx.y[keep]
    fc2, _ = e1.forecasts(yc, ctx.workers, log)
    tab = e1.score(yc, fc2)
    res = {"E1_complete_refit": {a: {k: tab[a][k] for k in ("mean_mase", "median_mase", "mean_mae", "mean_rmse")}
                                 for a in tab}}
    tab0 = e1.score(ctx.y, fc, parts=np.flatnonzero(keep))
    res["E1_complete_scored_only"] = {a: tab0[a]["mean_mase"] for a in tab0}
    train = np.flatnonzero(keep)
    pool, _ = e2.pooled_arms(ctx.y, train, log=log)
    g, _ = e2.gbm_arms(ctx.y, train, train, ctx.workers, ("tweedie@1", "tweedie@2") +
                       tuple(f"q{t}@2" for t in e2.TAUS), log=log)
    pt = dict(base["point"])
    pt["PR"], pt["PQR-0.5"] = pool["PR"][:2], pool["PQR-0.5"][:2]
    F = np.full_like(pt["LGBM-Tweedie"][0], np.nan)
    F[..., 0] = np.clip(g["tweedie@1"][0], 0, None)
    pt["LGBM-Tweedie"] = (F, g["tweedie@1"][1])
    cl, _ = ctx.claims(pt, rebuild(ctx, base, pt, g, {t: pool[f"PQR@{t}"] for t in e2.TAUS}))
    res["E2_without_imputed_in_training"] = summary(cl)
    return res


def a3(ctx, base):
    from . import wrappers
    y, point, cro, g = ctx.y, base["point"], base["extras"]["cro"], base["extras"]["gbm"]
    D2 = e2.window(y, e2.ORIGINS[:-1], 2)  # two-month demand after each origin 20..49
    res = {}
    sc = ctx.scorer()
    for tau in e2.TAUS:
        rules = {}
        for arm in ("PR", "SBA", "TSB", "LGBM-Tweedie"):
            F, s2 = cro[f"{arm}@{tau}"] if arm in e2.CROSTON else point[arm]
            mu = np.clip(g["tweedie@2"][0], 0, None) if arm == "LGBM-Tweedie" else F[..., :2].sum(-1)
            rules[f"{arm}+Poisson"] = wrappers.poisson_level(mu, tau)
            rules[f"{arm}+Normal"] = wrappers.normal_level(mu, 2 * s2, tau)
            S = np.zeros_like(mu)
            err = D2 - mu[:, :-1]  # error of the window that starts after origin o (columns origins 20..49)
            for o in e2.ORIGINS:
                past = err[:, :max(0, o - 2 - 20 + 1)]
                if past.shape[1]:
                    S[:, e2.col(o)] = np.maximum(mu[:, e2.col(o)] + wrappers.empirical_quantile(past, tau, 1), 0)
                else:
                    S[:, e2.col(o)] = wrappers.nb_level(mu[:, e2.col(o)], 2 * s2[:, e2.col(o)], tau)
            rules[f"{arm}+EmpiricalErrors"] = S
            if arm == "PR":
                mubar = np.stack([pooled.series_means(y, o) for o in e2.ORIGINS], 1)
                resid = err / mubar[:, :-1]
                Sp = np.zeros_like(mu)
                for o in e2.ORIGINS:
                    past = resid[:, :max(0, o - 2 - 20 + 1)]
                    q = np.quantile(past, tau, method="inverted_cdf") if past.size else 0.0
                    Sp[:, e2.col(o)] = np.maximum(mu[:, e2.col(o)] + mubar[:, e2.col(o)] * q, 0)
                rules["PR+PooledWrapper"] = Sp
        rules["PQR"] = base["decisions"][tau]["PQR"]
        rules["PR+NB"] = base["decisions"][tau]["PR+NB"]
        res[tau] = {}
        for r, S in rules.items():
            C, _, _ = sc.cost_arrays(S, tau)
            res[tau][r] = C
        qb, q = sc.boot_total(res[tau]["PQR"])
        out = {}
        for r, C in res[tau].items():
            jb, j = sc.boot_total(C)
            iv, pt = e2.rel(qb, jb, q, j)
            out[r] = {"J": j, "delta_PQR_vs_rule": [pt, *iv], "reading": bs.reading(*iv, 0.05)}
        res[tau] = out
    return res


def pqr_variant(y, train, kind, tau, refits=e2.REFITS, groups=None):
    """A4 variants of PQR at tau: raw counts, with an intercept, or one fit per group."""
    n, nO = y.shape[0], e2.ORIGINS.size
    fits = (20,) + tuple(refits)
    use = {o: max(f for f in fits if f <= o) for o in e2.ORIGINS}
    S = np.zeros((n, nO))
    for f in fits:
        os_ = [o for o in e2.ORIGINS if use[o] == f]
        X, t, pid, _ = pooled.design(y, f, horizon=2, parts=train, normalise=kind != "raw")
        if kind == "intercept":
            beta = pooled.fit_quantile(np.c_[X, np.ones(len(t))], t, tau)[0]
            for o in os_:
                S[:, e2.col(o)] = pooled.forecast_direct(y, o, beta[:-1]) + beta[-1] * pooled.series_means(y, o)
        elif kind == "group":
            for gname in sorted(set(groups)):
                m = groups[pid] == gname
                beta = pooled.fit_quantile(X[m], t[m], tau)[0]
                sel = groups == gname
                for o in os_:
                    S[sel, e2.col(o)] = pooled.forecast_direct(y, o, beta)[sel]
        else:
            beta = pooled.fit_quantile(X, t, tau)[0]
            for o in os_:
                S[:, e2.col(o)] = pooled.forecast_direct(y, o, beta)
    return np.maximum(S, 0)


def c4_against(ctx, base, S_new, label):
    """C4 statistic of a PQR variant against the base comparator C_tau."""
    sc = ctx.scorer()
    out = {}
    sel = base["selection"]
    for tau, S in S_new.items():
        c = sel[f"C_{tau}"]
        Cn, _, _ = sc.cost_arrays(S, tau)
        Cc, _, _ = sc.cost_arrays(base["decisions"][tau][c], tau)
        (nb, n), (cb, cv) = sc.boot_total(Cn), sc.boot_total(Cc)
        iv, pt = e2.rel(nb, cb, n, cv)
        out[str(tau)] = {"variant": label, "comparator": c, "J": n, "delta": [pt, *iv],
                         "reading": bs.reading(*iv, 0.05)}
    return out


def a4(ctx, base):
    train = np.arange(ctx.y.shape[0])
    groups = np.where(np.isin(ctx.sbc, ["intermittent", "lumpy"]), ctx.sbc, "rest")
    res = {}
    for kind in ("raw", "intercept", "group"):
        S = {tau: pqr_variant(ctx.y, train, kind, tau, groups=groups) for tau in e2.TAUS}
        res[kind] = c4_against(ctx, base, S, kind)
    return res


def a5(ctx, base):
    res, vals = {}, {}
    pools = {}
    for L in (3, 6, 12, 15):
        pool, _ = e2.pooled_arms(ctx.y, np.arange(ctx.y.shape[0]), lags=L, log=log)
        pools[L] = pool
        pt = dict(base["point"])
        pt["PR"], pt["PQR-0.5"] = pool["PR"][:2], pool["PQR-0.5"][:2]
        dec = rebuild(ctx, base, pt, pqr={t: pool[f"PQR@{t}"] for t in e2.TAUS})
        cl, tabs = ctx.claims(pt, dec, which=("C3", "C4"))
        res[f"lags {L}"] = summary(cl)
        vals[L] = {"PR_val_mse": tabs["validation"]["PR"]["mse"],
                   **{f"PQR_{t}_val_pinball": tabs["decisions"][t]["PQR"]["val_pinball"] for t in e2.TAUS}}
    best_pr = min(vals, key=lambda L: vals[L]["PR_val_mse"])
    best_q = {t: min(vals, key=lambda L: vals[L][f"PQR_{t}_val_pinball"]) for t in e2.TAUS}
    pt = dict(base["point"])
    pt["PR"] = pools[best_pr]["PR"][:2]
    dec = rebuild(ctx, base, pt, pqr={t: pools[best_q[t]][f"PQR@{t}"] for t in e2.TAUS})
    cl, _ = ctx.claims(pt, dec, which=("C3", "C4"))
    res["chosen on validation"] = {"PR_lags": best_pr, "PQR_lags": best_q, **summary(cl)}
    res["validation"] = vals
    return res


def pqr_extra_features(y, tau, refits=e2.REFITS):
    """A6: PQR on the 15 normalised lags plus the 7 extra LightGBM features as linear terms."""
    from .gbm import Features
    fe = Features(y)
    n = y.shape[0]
    fits = (20,) + tuple(refits)
    use = {o: max(f for f in fits if f <= o) for o in e2.ORIGINS}

    def design(months, mu):
        X, t, P, _ = fe.rows(np.arange(n), months, 2)
        m = mu[P]
        X = X.copy()
        X[:, :18] /= m[:, None]  # lags and recent means in units of the part's mean, like PQR's lags
        X[:, 20] = 1.0           # mu / mu: the intercept
        return X, t / m

    S = np.zeros((n, e2.ORIGINS.size))
    for f in fits:
        mu = pooled.series_means(y, f)
        X, t = design(np.arange(16, f), mu)
        beta = pooled.fit_quantile(X, t, tau)[0]
        for o in [o for o in e2.ORIGINS if use[o] == f]:
            muo = pooled.series_means(y, o)
            Xo, _ = design(np.array([o + 1]), muo)
            S[:, e2.col(o)] = np.maximum(muo * (Xo @ beta), 0)
    return S


def a6(ctx, base):
    train = np.arange(ctx.y.shape[0])
    parts_c = np.flatnonzero(ctx.complete)
    g, tuning = e2.gbm_arms(ctx.y, train, parts_c, ctx.workers, tuple(f"q{t}@2" for t in e2.TAUS),
                            cols=slice(0, 15), log=log)
    res = {"LGBM-q on 15 lags": c4_against(ctx, base, {t: np.clip(g[f"q{t}@2"][0], 0, None) for t in e2.TAUS},
                                           "LGBM-q lags"),
           "PQR + 7 features": c4_against(ctx, base, {t: pqr_extra_features(ctx.y, t) for t in e2.TAUS},
                                          "PQR+features"),
           "tuning": tuning}
    sc = ctx.scorer()
    th = {}
    for tau in e2.TAUS:
        Cq, _, _ = sc.cost_arrays(base["decisions"][tau]["PQR"], tau)
        Cl, _, _ = sc.cost_arrays(np.clip(g[f"q{tau}@2"][0], 0, None), tau)
        gain = (Cq.sum() - Cl.sum()) / Cq.sum()
        th[str(tau)] = {"lgbm_lags_gain_over_PQR": float(gain), "below_3pct": bool(gain < 0.03)}
    res["THEORY_iii"] = th
    return res


def a7(ctx, base):
    y = ctx.y
    n = y.shape[0]
    fits = (20,) + e2.REFITS
    use = {o: max(f for f in fits if f <= o) for o in e2.ORIGINS}
    betas = {f: pooled.fit_ols(*pooled.design(y, f, horizon=2)[:2]) for f in fits}
    mu = np.stack([pooled.forecast_direct(y, o, betas[use[o]]) for o in e2.ORIGINS], 1)
    sc = ctx.scorer()
    res = {}
    for tau in e2.TAUS:
        S = e2.nb_rule(base["point"]["PR"], tau, 2, mu=mu)
        (db, d), (qb, q) = sc.boot_total(sc.cost_arrays(S, tau)[0]), sc.boot_total(
            sc.cost_arrays(base["decisions"][tau]["PQR"], tau)[0])
        r = (db - qb) / db
        res[str(tau)] = {"J_PR_direct_NB": d, "J_PQR": q, "C3c_with_direct_PR": [(d - q) / d, *bs.interval(r)]}
    return res


def a8(ctx, base):
    y, parts_c = ctx.y, np.flatnonzero(ctx.complete)
    train = np.arange(y.shape[0])
    res = {}
    for L in (0, 2):
        p = L + 1
        objs = tuple(dict.fromkeys((f"tweedie@{p}",) + tuple(f"q{t}@{p}" for t in e2.TAUS)))
        g, _ = e2.gbm_arms(y, train, parts_c, ctx.workers, objs, log=log)
        cro, _ = e2.croston_family(y, parts_c, p=p, log=log)
        pool, _ = e2.pooled_arms(y, train, levels=e2.TAUS, p=p, log=log)
        dec = {tau: e2.decision_rules(y, base["point"], cro, g, pool[f"PQR@{tau}"], tau, p) for tau in e2.TAUS}
        cl, tabs = ctx.claims(base["point"], dec, lead=L, which=("C3", "C4"))
        s = summary(cl)
        s.pop("C3", None)
        s["C3c"] = {str(t): [cl["C3"]["c"]["point"], cl["C3"]["c"]["lo"], cl["C3"]["c"]["hi"]] if t == 0.9 else
                    [cl["C3"]["c_other_levels"][t][k] for k in ("point", "lo", "hi")] for t in e2.TAUS}
        s["overshoot_and_gap"] = {str(t): {r: [v["overshoot"], v["cost_pinball_gap"]] for r, v in d.items()}
                                  for t, d in tabs["decisions"].items()}
        res[f"L={L}"] = s
    return res


def a9(ctx, base):
    y, parts_c = ctx.y, np.flatnonzero(ctx.complete)
    train = np.arange(y.shape[0])
    refits = tuple(range(27, 51))
    pool, _ = e2.pooled_arms(y, train, refits=refits, log=log)
    g, _ = e2.gbm_arms(y, train, parts_c, ctx.workers, ("tweedie@1", "tweedie@2") +
                       tuple(f"q{t}@2" for t in e2.TAUS), refits=refits, log=log)
    pt = dict(base["point"])
    pt["PR"], pt["PQR-0.5"] = pool["PR"][:2], pool["PQR-0.5"][:2]
    F = np.full_like(pt["LGBM-Tweedie"][0], np.nan)
    F[..., 0] = np.clip(g["tweedie@1"][0], 0, None)
    pt["LGBM-Tweedie"] = (F, g["tweedie@1"][1])
    cl, _ = ctx.claims(pt, rebuild(ctx, base, pt, g, {t: pool[f"PQR@{t}"] for t in e2.TAUS}))
    return summary(cl)


def a10(ctx, base):
    w = np.maximum(ctx.y[:, :27].mean(1), 1 / 27)
    cl, _ = ctx.claims(base["point"], base["decisions"], part_weight=w, which=("C3", "C4"))
    return summary(cl)


def a11(ctx, base):
    cl, _ = ctx.claims(base["point"], base["decisions"], round_up=True, which=("C3", "C4"))
    return summary(cl)


def a12(ctx, base):
    train, parts_c = np.arange(ctx.y.shape[0]), np.flatnonzero(ctx.complete)
    g, _ = e2.gbm_arms(ctx.y, train, parts_c, ctx.workers, ("tweedie@1",) + tuple(f"q{t}@2" for t in e2.TAUS),
                       seeds=(1, 2, 3), log=log)
    res = {}
    sc = ctx.scorer()
    for seed in (1, 2, 3):
        r = {"LGBM-Tweedie": sc.point_summary(np.clip(g[f"tweedie@1|seed{seed}"][0], 0, None)[..., None])}
        for tau in e2.TAUS:
            (qb, q) = sc.boot_total(sc.cost_arrays(base["decisions"][tau]["PQR"], tau)[0])
            (lb, lv) = sc.boot_total(sc.cost_arrays(np.clip(g[f"q{tau}@2|seed{seed}"][0], 0, None), tau)[0])
            iv, pt = e2.rel(qb, lb, q, lv)
            r[f"delta PQR vs LGBM-q at {tau}"] = [pt, *iv, bs.reading(*iv, 0.05)]
        res[f"seed {seed}"] = r
    return res


def a13(ctx, base):
    res = {}
    for label, months in (("Apr 2000 to Mar 2001", np.arange(28, 40)), ("Apr 2001 to Mar 2002", np.arange(40, 52))):
        cl, _ = ctx.claims(base["point"], base["decisions"], sc=ctx.scorer(months=months))
        res[label] = summary(cl)
    return res


def secondary(ctx, base):
    """Rank tables per metric with Kendall rank correlations, and scores by SBC class (months 1 to 27)."""
    from scipy.stats import kendalltau
    sc = ctx.scorer()
    point, decisions = base["point"], base["decisions"]
    test = {a: sc.point_summary(F) for a, (F, _) in point.items()}
    arms = [a for a in point if a != "PQR-0.5"]  # PQR-0.5 has all-zero coefficients: it is the zero forecast
    mets = ("mean_mase", "median_mase", "mean_rmsse", "median_rmsse", "mean_mae", "mean_rmse")
    out = {"point_ranks": {m: sorted(arms, key=lambda a: test[a][m]) for m in mets},
           "point_kendall": {f"{m1} vs {m2}": kendalltau([test[a][m1] for a in arms], [test[a][m2] for a in arms])[0]
                             for i, m1 in enumerate(mets) for m2 in mets[i + 1:]}}
    cls = np.where(np.isin(ctx.sbc, ["intermittent", "lumpy"]), ctx.sbc, "rest")
    out["decisions"], out["by_class"] = {}, {c: {"n_parts": int((cls[sc.parts] == c).sum())} for c in sorted(set(cls))}
    for tau in e2.TAUS:
        rules = [r for r in decisions[tau] if r != "PQR-0.5+NB"]
        J, P, Jc = {}, {}, {}
        for r in rules:
            C, rho, _ = sc.cost_arrays(decisions[tau][r], tau)
            J[r], P[r] = float(C.sum()), float(rho.mean() * (1 - tau))
            Jc[r] = {c: float(C[cls[sc.parts] == c].sum()) for c in out["by_class"]}
        nb = [a for a in arms if a != "Zero"]
        out["decisions"][tau] = {
            "rank_by_J": sorted(rules, key=J.get), "rank_by_pinball": sorted(rules, key=P.get),
            "kendall_J_vs_pinball": kendalltau([J[r] for r in rules], [P[r] for r in rules])[0],
            "kendall_point_mase_vs_J_of_NB_rule": kendalltau([test[a]["mean_mase"] for a in nb],
                                                             [J[f"{a}+NB"] for a in nb])[0],
            "kendall_point_rmsse_vs_J_of_NB_rule": kendalltau([test[a]["mean_rmsse"] for a in nb],
                                                              [J[f"{a}+NB"] for a in nb])[0]}
        for c in out["by_class"]:
            out["by_class"][c][f"J_{tau}"] = {r: Jc[r][c] for r in rules}
    for c in out["by_class"]:
        keep = np.isin(sc.scaled, np.flatnonzero(cls == c))
        sub = sc.scaled[keep]
        out["by_class"][c]["mean_mase"] = {
            a: float((np.abs(sc.errors(point[a][0], sub)).mean(1) / ctx.s1[sub]).mean()) for a in arms}
        out["by_class"][c]["mean_rmsse"] = {
            a: float(np.sqrt((sc.errors(point[a][0], sub) ** 2).mean(1) / ctx.s2[sub]).mean()) for a in arms}
    return out


def checks(ctx, base):
    """Checks asked by the verified pass: RMSSE intervals under parts-only resampling and the basic (bias-corrected)
    bootstrap interval; each rule's cost against its pinball-implied cost, with the level multiplier that minimises
    each on the test months; cost intervals between the cheapest rules."""
    point, decisions, sel = base["point"], base["decisions"], base["selection"]
    out = {"bootstrap": {}, "cost_vs_pinball": {}, "intervals": {}}
    pairs = {"C3 a, MASE": ("PR", "PQR-0.5", "mase"), "C3 b, RMSSE": ("PQR-0.5", "PR", "rmsse"),
             "C5, MASE": (sel["C5"], "PR", "mase"), "C5, RMSSE": (sel["C5"], "PR", "rmsse"),
             "C6, MASE": (sel["C6"], "PR", "mase"), "C6, RMSSE": (sel["C6"], "PR", "rmsse")}
    for mode in ("two-way", "parts"):
        sc = ctx.scorer(mode=mode)
        for name, (a, c, kind) in pairs.items():
            (ab, av), (cb, cv) = (sc.boot_point(point[x][0], sc.scaled, kind) for x in (a, c))
            d, pt = ab - cb, av - cv
            lo, hi = bs.interval(d)
            # basic interval 2*point - [hi, lo]: centred on the bias-corrected estimate 2*point - mean(draws)
            out["bootstrap"][f"{name}, {mode}"] = {"arms": f"{a} minus {c}", "point": pt, "percentile": [lo, hi],
                                                   "basic": [2 * pt - hi, 2 * pt - lo], "bias": float(d.mean() - pt)}
    sc = ctx.scorer()
    grid = np.round(np.arange(0.5, 2.0001, 0.02), 2)

    def jp(S, tau):
        C, rho, _ = sc.cost_arrays(S, tau)
        return float(C.sum()), float(rho.sum())

    for tau in e2.TAUS:
        rows = {}
        for r, S in decisions[tau].items():
            if r == "PQR-0.5+NB":  # PQR-0.5 is the zero forecast
                continue
            J, P = jp(S, tau)
            row = rows[r] = {"J": J, "pinball_cost": P, "signed_gap": (J - P) / J}
            if S.any():
                curve = np.array([jp(k * S, tau) for k in grid])
                iJ, iP = curve[:, 0].argmin(), curve[:, 1].argmin()
                row.update(k_J=grid[iJ], J_at_k_J=curve[iJ, 0], k_pinball=grid[iP], pinball_cost_at_k=curve[iP, 1],
                           k_on_grid_edge=bool({iJ, iP} & {0, grid.size - 1}))
        out["cost_vs_pinball"][tau] = {
            "rules": rows, "rank_by_J": sorted(rows, key=lambda r: rows[r]["J"]),
            "rank_by_pinball": sorted(rows, key=lambda r: rows[r]["pinball_cost"]),
            "rank_by_J_at_k_J": sorted(rows, key=lambda r: rows[r].get("J_at_k_J", rows[r]["J"]))}
        cheapest = min((r for r in rows if r != "PQR"), key=lambda r: rows[r]["J"])
        boot = {r: sc.boot_total(sc.cost_arrays(decisions[tau][r], tau)[0])
                for r in {"LGBM-Tweedie+NB", "LGBM-q", "PR+NB", "PQR", cheapest}}
        out["intervals"][tau] = {}
        for a, c in (("LGBM-Tweedie+NB", "LGBM-q"), ("LGBM-Tweedie+NB", "PR+NB"), ("PQR", cheapest)):
            iv, pt = e2.rel(boot[a][0], boot[c][0], boot[a][1], boot[c][1])
            out["intervals"][tau][f"{a} vs {c}"] = {"delta": [pt, *iv], "reading": bs.reading(*iv, MARGIN),
                                                    "base": base_score(iv)}
    return out


def part_ablation(ctx, name):
    base = ctx.load("base.pkl")
    t0 = time.time()
    res = globals()[name](ctx, base)
    res = {"result": res, "wall_s": time.time() - t0}
    ctx.write(f"{name}.json" if name in ("secondary", "checks") else f"ablations/{name}.json", res)
    log(f"{name} done in {res['wall_s']:.0f} s: {json.dumps(jsonable(res['result']))[:400]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", nargs="+", default=["base"], choices=["base", "all", "secondary", "checks"] + ABLATIONS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    ctx = Ctx(args)
    parts = ["base"] + ABLATIONS + ["secondary", "checks"] if "all" in args.part else args.part
    for part in parts:
        t = time.time()
        part_base(ctx) if part == "base" else part_ablation(ctx, part)
        log(f"part {part} done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
