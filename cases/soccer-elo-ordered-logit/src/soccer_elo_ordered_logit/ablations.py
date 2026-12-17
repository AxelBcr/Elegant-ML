"""Ablations A0 to A11 and the PARAMS bootstrap (README, Ablations). Each reports the mean RPS difference against
the main arm it names, on E3 with the C3 cluster bootstrap unless it names E1. Needs `run` (part base) first.

Usage: python -m soccer_elo_ordered_logit.ablations [--only A2,A3,...]; results accumulate in results/ablations.json.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit

from . import bootstrap, data, features, filters, gbt, ordlogit
from . import run as R
from .fetch import CACHE, RESULTS
from .rps import rps, summary

LIGHT = ["A0", "A2", "A3", "A4", "A5", "A6", "A7", "A10", "A11", "PARAMS", "A9"]
HEAVY = ["A1", "A8"]
LAMBDAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
V1_TO_V2 = {"Barcelona": "FC Barcelona", "Barcelona B": "FC Barcelona B", "Gazovik Orenburg": "FC Orenburg"}


def cached(name: str) -> dict:
    z = np.load(CACHE / f"preds_{name}.npz")
    return {k.replace("_", " "): z[k] for k in z.files}


def delta(p, q, y, cl) -> dict:
    return bootstrap.cluster_bootstrap(rps(p, y) - rps(q, y), cl)


def per_year(v2: dict, fit_one) -> np.ndarray:
    """Stack fit_one(tune_mask, test_mask, ty_start) over the three test years, in the main run's order."""
    out = []
    for ty, lo, hi in R.TEST_YEARS:
        test = R.between(v2, lo, hi)
        tune = R.between(v2, R.shift_year(lo, -4), str((pd.Timestamp(lo) - pd.Timedelta(days=1)).date()))
        out.append(fit_one(tune, test, lo))
    return np.vstack(out)


def elo_fit(arr, tune, f_runner=None, **kw):
    spec = {**R.MODEL_SPEC["Elo-OL"], **kw}
    r = ordlogit.fit(f_runner or R.runner(arr, "Elo-OL"), arr["y"], tune.astype(float), **spec)
    return r


def main_fits() -> list[dict]:
    m = json.loads((RESULTS / "metrics.json").read_text())
    return [f for f in m["fits"] if f["model"] == "Elo-OL" and f["fit"].startswith("TY")]


def elo_x(arr, fit) -> np.ndarray:
    return R.runner(arr, "Elo-OL")([fit["k0"], fit["gamma"]])


def mnl_outcome() -> dict:
    """Multinomial logit on (x, |x|) with the draw as reference: theta = (aW, bW, cW, aL, bL, cL)."""
    def logits(x, th):
        f = np.zeros((len(x), 3))
        f[:, 0] = th[0] + th[1] * x + th[2] * np.abs(x)
        f[:, 2] = th[3] + th[4] * x + th[5] * np.abs(x)
        return f

    def loss(x, y, w, th):
        f = logits(x, th)
        g = gbt.rps_grad_hess(f, y)[0]
        W = w.sum()
        gw, gl = w * g[:, 0] / W, w * g[:, 2] / W
        ax, sx = np.abs(x), np.sign(x)
        grad = np.array([gw.sum(), (gw * x).sum(), (gw * ax).sum(), gl.sum(), (gl * x).sum(), (gl * ax).sum()])
        dx = gw * (th[1] + th[2] * sx) + gl * (th[4] + th[5] * sx)
        return float((w * rps(gbt.softmax(f), y)).sum() / W), grad, dx

    return dict(start=[0.5, 0.4, 0.0, 0.0, -0.4, 0.0], bounds=[(None, None)] * 6, loss=loss,
                unpack=lambda th: dict(mnl=list(map(float, th))), logits=logits)


@njit(cache=True)
def elo_season_pass(block, h, a, gh, ga, n_teams, k0, gamma, rho, first_h, first_a, ls, prev_ls, n_ls, enter_h,
                    enter_a, leave_ptr, leave_idx, use_pull, use_enter):
    """Elo with (a) a season-start pull toward the league's mean rating of its previous season and (b) entering teams
    started at the mean rating of the teams that left the league."""
    n = h.shape[0]
    R_ = np.full(n_teams, 1500.0)
    sum_r = np.zeros(n_ls)
    cnt = np.zeros(n_ls)
    x = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and block[j] == block[i]:
            m = j
            for side in range(2):
                t = h[m] if side == 0 else a[m]
                if use_enter and (enter_h[m] if side == 0 else enter_a[m]):
                    lo, hi = leave_ptr[ls[m]], leave_ptr[ls[m] + 1]
                    if hi > lo:
                        s = 0.0
                        for q in range(lo, hi):
                            s += R_[leave_idx[q]]
                        R_[t] = s / (hi - lo)
                if use_pull and (first_h[m] if side == 0 else first_a[m]):
                    p = prev_ls[m]
                    if p >= 0 and cnt[p] > 0:
                        mu = sum_r[p] / cnt[p]
                        R_[t] = mu + rho * (R_[t] - mu)
            x[m] = (R_[h[m]] - R_[a[m]]) / 100.0
            j += 1
        for m in range(i, j):
            sum_r[ls[m]] += R_[h[m]] + R_[a[m]]
            cnt[ls[m]] += 2.0
            e = 1.0 / (1.0 + 10.0 ** (-(R_[h[m]] - R_[a[m]]) / 400.0))
            gd = gh[m] - ga[m]
            s_ = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0)
            u = k0 * (1.0 + abs(gd)) ** gamma * (s_ - e)
            R_[h[m]] += u
            R_[a[m]] -= u
        i = j
    return x


def season_inputs(df: pd.DataFrame, arr: dict) -> dict:
    """League-season ids, each team's first match of a season label, entering teams and the CSR lists of the teams
    that left each league-season."""
    key = list(zip(df["Lge"], df["season"]))
    ids = {k: i for i, k in enumerate(sorted(set(key)))}
    ls = np.array([ids[k] for k in key], np.int64)
    by_lge = {}
    for l, s in ids:
        by_lge.setdefault(l, []).append(s)
    prev_key = {k: (k[0], max([s for s in by_lge[k[0]] if s < k[1]], default=-1)) for k in ids}
    prev_ls = np.array([ids.get(prev_key[k], -1) for k in key], np.int64)
    teams = {}
    for k, t1, t2 in zip(key, arr["h"], arr["a"]):
        teams.setdefault(k, set()).update((int(t1), int(t2)))
    n = len(df)
    first_h, first_a, enter_h, enter_a = (np.zeros(n, np.bool_) for _ in range(4))
    seen_season, seen_ls = set(), set()
    for m in range(n):
        for side, t in ((0, int(arr["h"][m])), (1, int(arr["a"][m]))):
            ts = (t, int(arr["season"][m]))
            if ts not in seen_season:
                seen_season.add(ts)
                (first_h if side == 0 else first_a)[m] = True
            tl = (t, int(ls[m]))
            if tl not in seen_ls:
                seen_ls.add(tl)
                pk = prev_key[key[m]]
                if pk in teams and t not in teams[pk]:
                    (enter_h if side == 0 else enter_a)[m] = True
    ptr, idx = [0], []
    for k in sorted(ids, key=ids.get):
        pk = prev_key[k]
        left = sorted(teams.get(pk, set()) - teams[k]) if pk in teams else []
        idx += left
        ptr.append(len(idx))
    return dict(first_h=first_h, first_a=first_a, ls=ls, prev_ls=prev_ls, n_ls=len(ids), enter_h=enter_h,
                enter_a=enter_a, leave_ptr=np.array(ptr, np.int64), leave_idx=np.array(idx, np.int64))


def league_cut_fit(x, y, w, lg, n_lg, lam, start):
    """Ordered logit with league offsets u_L on theta1 and v_L on log(theta2 - theta1), L2 penalty lam."""
    mask = w > 0
    x, y, w, lg = x[mask], y[mask], w[mask], lg[mask]
    W = w.sum()

    def obj(z):
        beta, th1, eta = z[:3]
        u, v = z[3:3 + n_lg], z[3 + n_lg:]
        t1 = th1 + u[lg]
        gap = np.exp(eta + v[lg])
        s1 = expit(t1 - beta * x)
        s2 = expit(t1 + gap - beta * x)
        rw, rl = (1 - s2) - (y == 0), s1 - (y == 2)
        d1, d2 = rl * s1 * (1 - s1) * w / W, -rw * s2 * (1 - s2) * w / W
        val = (0.5 * (rw ** 2 + rl ** 2) * w).sum() / W + lam * ((u ** 2).sum() + (v ** 2).sum())
        gu = np.bincount(lg, d1 + d2, n_lg) + 2 * lam * u
        gv = np.bincount(lg, d2 * gap, n_lg) + 2 * lam * v
        g = [-(x * (d1 + d2)).sum(), (d1 + d2).sum(), (d2 * gap).sum()]
        return val, np.concatenate([g, gu, gv])

    z0 = np.concatenate([start, np.zeros(2 * n_lg)])
    res = minimize(obj, z0, jac=True, method="L-BFGS-B",
                   bounds=[ordlogit.BETA_BOUNDS] + [(None, None)] * (2 + 2 * n_lg), options=dict(maxiter=5000))
    return res.x


def league_cut_probs(z, x, lg, n_lg):
    beta, th1, eta = z[:3]
    t1 = th1 + z[3:3 + n_lg][lg]
    t2 = t1 + np.exp(eta + z[3 + n_lg:][lg])
    s1, s2 = expit(t1 - beta * x), expit(t2 - beta * x)
    return np.column_stack([1 - s2, s2 - s1, s1])


def a5_arm(v2: dict, fits: list[dict]) -> tuple[np.ndarray, list[dict], pd.DataFrame]:
    """A5 over the three test years: E3 probabilities, the chosen penalties and the fitted league cut points."""
    arr = v2["arr"]
    lg, n_lg = arr["lg"], int(arr["lg"].max()) + 1
    names = np.array(sorted(v2["df"]["Lge"].unique()))
    chosen, tables = [], []

    def one(tune, test, lo):
        i = [t[1] for t in R.TEST_YEARS].index(lo)
        f = fits[i]
        x = elo_x(arr, f)
        last = R.between(v2, R.shift_year(lo, -1), str((pd.Timestamp(lo) - pd.Timedelta(days=1)).date()))
        first = tune & ~last
        start = [f["beta"], f["theta1"], np.log(f["theta2"] - f["theta1"])]
        score = {}
        for lam in LAMBDAS:
            z = league_cut_fit(x, arr["y"], first.astype(float), lg, n_lg, lam, start)
            score[lam] = float(rps(league_cut_probs(z, x, lg, n_lg)[last], arr["y"][last]).mean())
        lam = min(score, key=score.get)
        chosen.append(dict(lambda_=lam, validation=score))
        z = league_cut_fit(x, arr["y"], tune.astype(float), lg, n_lg, lam, start)
        beta, th1, eta = z[:3]
        u, v = z[3:3 + n_lg], z[3 + n_lg:]
        t1 = th1 + u
        t2 = t1 + np.exp(eta + v)
        tables.append(pd.DataFrame(dict(
            test_year=R.TEST_YEARS[i][0], league=names, n_tune=np.bincount(lg[tune], minlength=n_lg), penalty=lam,
            beta=beta, u=u, v=v, theta1=t1, theta2=t2, home_win_equal=1 - expit(t2),
            draw_equal=expit(t2) - expit(t1), away_win_equal=expit(t1),
            home_adv_points=-100 * (t1 + t2) / (2 * beta))))
        return league_cut_probs(z, x, lg, n_lg)[test]
    return per_year(v2, one), chosen, pd.concat(tables, ignore_index=True)


def run_ablations(only: list[str]) -> None:
    path = RESULTS / "ablations.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    e3 = cached("E3")
    y, cl = e3["y"], e3["cluster"].astype(str)
    main = e3["Elo-OL"]
    v2 = R.load("v2")
    arr, df = v2["arr"], v2["df"]
    fits = main_fits()

    def save(name, rec, t0):
        rec["seconds"] = round(time.time() - t0)
        out[name] = rec
        path.write_text(R.dumps(out))
        R.log(f"{name}: {R.dumps(rec)[:600]}")

    for name in only:
        t0 = time.time()
        if name == "A0":
            e1 = cached("E1")
            y1 = e1["y"]
            save(name, dict(
                explanation="The 206-match result is noise",
                c1_elo_minus_hubacek_206=bootstrap.paired_bootstrap(rps(e1["Elo-OL"], y1) - rps(e1["Submitted Hubacek"], y1)),
                c1_elo_minus_gbt_all_206=bootstrap.paired_bootstrap(rps(e1["Elo-OL"], y1) - rps(e1["GBT-all"], y1)),
                c3_elo_minus_gbt_all=delta(main, e3["GBT-all"], y, cl)), t0)
        elif name == "A2":
            def one(tune, test, lo):
                x = filters.elo_pass(arr["block"], arr["h"], arr["a"], arr["gh"], arr["ga"], arr["n_teams"], 20.0, 0.0)[0]
                r = ordlogit.fit(lambda f: x, arr["y"], tune.astype(float))
                return ordlogit.probs(x, r["beta"], r["th1"], r["th2"])[test]
            p = per_year(v2, one)
            save(name, dict(explanation="Tuning the rating dynamics together with the outcome model matters",
                            arm="Elo k = 20, gamma = 0, ordered logit fitted on RPS", rps=float(rps(p, y).mean()),
                            delta_vs_elo_ol=delta(p, main, y, cl)), t0)
        elif name == "A3":
            fitted = []

            def one(tune, test, lo):
                args = (arr["block"], arr["h"], arr["a"], arr["gh"], arr["ga"], arr["n_teams"])
                r = ordlogit.fit(lambda f: filters.elo_pass(*args, f[0], 0.0)[0], arr["y"], tune.astype(float),
                                 f_starts=[(10,), (20,), (40,)], f_bounds=[(1, 200)], f_scale=[10])
                fitted.append(r["f"][0])
                return ordlogit.probs(r["x"], r["beta"], r["th1"], r["th2"])[test]
            p = per_year(v2, one)
            save(name, dict(explanation="Goal margins carry the information", arm="gamma = 0 (result-only Elo)",
                            k0=fitted, rps=float(rps(p, y).mean()), delta_vs_elo_ol=delta(p, main, y, cl)), t0)
        elif name == "A4":
            fitted = []

            def one(tune, test, lo):
                args = (arr["block"], arr["h"], arr["a"], arr["gh"], arr["ga"], arr["n_teams"])
                r = ordlogit.fit(lambda f: filters.elo_pass(*args, f[0], f[1], f[2])[0], arr["y"], tune.astype(float),
                                 f_starts=[(*s, 0.0) for s in R.ELO_STARTS], f_bounds=[(1, 200), (0, 3), (-200, 400)],
                                 f_scale=[10, 1, 100])
                fitted.append(r["f"])
                return ordlogit.probs(r["x"], r["beta"], r["th1"], r["th2"])[test]
            p = per_year(v2, one)
            save(name, dict(explanation="The home advantage belongs in the rating update",
                            arm="E_h with R_h - R_a + H, H fitted", k0_gamma_H=fitted, rps=float(rps(p, y).mean()),
                            delta_vs_elo_ol=delta(p, main, y, cl)), t0)
        elif name == "A5":
            p, chosen, _ = a5_arm(v2, fits)
            save(name, dict(explanation="The GBT gains from league context",
                            arm="league-specific cut points with an L2 pull, penalty chosen on the year before",
                            penalty=chosen, rps=float(rps(p, y).mean()), delta_vs_elo_ol=delta(p, main, y, cl),
                            gbt_all_minus_variant=delta(e3["GBT-all"], p, y, cl)), t0)
        elif name == "A5checks":
            p, chosen, table = a5_arm(v2, fits)
            table.to_csv(RESULTS / "a5_league_offsets.csv", index=False, float_format="%.6g")
            save(name, dict(explanation="Calibration and league homogeneity of the A5 arm, the open checks of the "
                                        "verified pass", penalty=[c["lambda_"] for c in chosen],
                            rps=float(rps(p, y).mean()), calibration=R.calibration(p, y),
                            homogeneity=R.homogeneity(df, p, e3["idx"]),
                            offsets="results/a5_league_offsets.csv"), t0)
        elif name == "A6":
            si = season_inputs(df, arr)
            base_args = (arr["block"], arr["h"], arr["a"], arr["gh"], arr["ga"], arr["n_teams"])
            extra = (si["first_h"], si["first_a"], si["ls"], si["prev_ls"], si["n_ls"], si["enter_h"], si["enter_a"],
                     si["leave_ptr"], si["leave_idx"])
            rec = dict(explanation="The GBT gains at season boundaries", n_entering=int(si["enter_h"].sum()
                                                                                         + si["enter_a"].sum()))
            for variant, pull, enter in (("a_season_pull", True, False), ("b_entering_team", False, True)):
                fitted = []

                def one(tune, test, lo):
                    if pull:
                        run_ = lambda f: elo_season_pass(*base_args, f[0], f[1], f[2], *extra, True, False)
                        r = ordlogit.fit(run_, arr["y"], tune.astype(float), f_starts=[(*s, 0.8) for s in R.ELO_STARTS],
                                         f_bounds=[(1, 200), (0, 3), (0, 1)], f_scale=[10, 1, 1])
                    else:
                        run_ = lambda f: elo_season_pass(*base_args, f[0], f[1], 1.0, *extra, False, True)
                        r = ordlogit.fit(run_, arr["y"], tune.astype(float), f_starts=R.ELO_STARTS,
                                         f_bounds=[(1, 200), (0, 3)], f_scale=[10, 1])
                    fitted.append(r["f"])
                    return ordlogit.probs(r["x"], r["beta"], r["th1"], r["th2"])[test]
                p = per_year(v2, one)
                rec[variant] = dict(fitted=fitted, rps=float(rps(p, y).mean()), delta_vs_elo_ol=delta(p, main, y, cl),
                                    gbt_all_minus_variant=delta(e3["GBT-all"], p, y, cl))
            save(name, rec, t0)
        elif name == "A7":
            rec = dict(explanation="The ordinal form costs accuracy")
            om = mnl_outcome()
            for variant in ("multinomial_x_absx", "two_slope_ol"):
                acc = []

                def one(tune, test, lo):
                    if variant == "two_slope_ol":
                        r = elo_fit(arr, tune, two_slopes=True)
                        acc.append(dict(beta1=r["beta"], beta2=r["beta2"]))
                        return ordlogit.probs(r["x"], r["beta"], r["th1"], r["th2"], r["beta2"])[test]
                    r = elo_fit(arr, tune, outcome=om)
                    acc.append(dict(theta=r["theta"]))
                    return gbt.softmax(om["logits"](r["x"], r["theta"]))[test]
                p = per_year(v2, one)
                p = np.clip(p, 0, 1)
                draw_least = float((p[:, 1] < p[:, [0, 2]].min(axis=1)).mean())
                rec[variant] = dict(params=acc, rps=float(rps(p, y).mean()), accuracy=float((p.argmax(1) == y).mean()),
                                    share_draw_least_likely=draw_least, delta_vs_elo_ol=delta(p, main, y, cl))
            rec["main_share_draw_least_likely"] = float((main[:, 1] < main[:, [0, 2]].min(axis=1)).mean())
            rec["main_accuracy"] = float((main.argmax(1) == y).mean())
            save(name, rec, t0)
        elif name == "A10":
            rec = dict(explanation="The tuning window is a hidden choice")
            for years in (2, 8):
                def one(tune, test, lo):
                    w = R.between(v2, R.shift_year(lo, -years), str((pd.Timestamp(lo) - pd.Timedelta(days=1)).date()))
                    r = elo_fit(arr, w)
                    return ordlogit.probs(r["x"], r["beta"], r["th1"], r["th2"])[test]
                p = per_year(v2, one)
                rec[f"{years}_years"] = dict(rps=float(rps(p, y).mean()), delta_vs_elo_ol_4_years=delta(p, main, y, cl))
            save(name, rec, t0)
        elif name == "A11":
            save(name, dict(explanation="The library matters", catboost_pi=float(rps(e3["CatBoost-pi"], y).mean()),
                            gbt_pi=float(rps(e3["GBT-pi"], y).mean()),
                            catboost_minus_gbt_pi=delta(e3["CatBoost-pi"], e3["GBT-pi"], y, cl)), t0)
        elif name == "PARAMS":
            f1 = fits[0]
            lo = R.TEST_YEARS[0][1]
            tune = R.between(v2, R.shift_year(lo, -4), "2014-06-30")
            blocks = pd.factorize(pd.Series(df["Lge"].to_numpy()[tune]) + "_" + df["Sea"].to_numpy()[tune])[0]
            rng = np.random.default_rng(bootstrap.SEED)
            draws = []
            for b in range(200):
                mult = np.bincount(rng.integers(0, blocks.max() + 1, blocks.max() + 1), minlength=blocks.max() + 1)
                w = np.zeros(len(df))
                w[np.flatnonzero(tune)] = mult[blocks]
                r = elo_fit(arr, w, f_starts=[(f1["k0"], f1["gamma"])],
                            ol_start=(f1["beta"], f1["theta1"], f1["theta2"]))
                draws.append([r["f"][0], r["f"][1], r["beta"], r["th1"], r["th2"]])
            d = np.array(draws)
            names = ["k0", "gamma", "beta", "theta1", "theta2"]
            save(name, dict(explanation="PARAMS stability: 200 block-bootstrap refits of the TY1 objective",
                            blocks=int(blocks.max() + 1), estimate={k: f1[k] for k in names},
                            interval_90={k: np.percentile(d[:, i], [5, 95]).tolist() for i, k in enumerate(names)},
                            sd={k: float(d[:, i].std(ddof=1)) for i, k in enumerate(names)}), t0)
        elif name == "A9":
            ch = data.load_challenge()
            ch["HT"] = ch["HT"].replace(V1_TO_V2)
            ch["AT"] = ch["AT"].replace(V1_TO_V2)
            v2raw = data.load_isdb("2.0", verbose=False)
            # teams of the 2017 seasons that v2.0 removed start from the initial ratings
            missing = sorted(set(ch["HT"]).union(ch["AT"]) - set(v2raw["HT"]).union(v2raw["AT"]))
            dfc = data.with_challenge(v2raw, ch)
            a2, _ = data.encode(dfc)
            chm = dfc["challenge"].to_numpy(bool)
            y1 = a2["y"][chm]
            tune = (a2["season"] >= 2010) & ~chm
            r = R.fit_rating(a2, "Elo-OL", tune)
            m = json.loads((RESULTS / "metrics.json").read_text())
            cfg = R.chosen("E1/CatBoost-pi")
            X = features.pi_features(a2, *cfg["pi_rates"], cfg["pi_history"]).astype(np.float32)
            dates = dfc["Date"].to_numpy()
            old = (a2["season"] >= 2002) & ~chm
            tr = old & (dates <= np.datetime64("2016-06-28"))
            va = old & (dates >= np.datetime64("2016-06-29"))
            p_cat, rounds, val = gbt.fit_predict("cat", cfg, X, a2["y"], tr, va, tr | va, chm)
            cat_v2 = float(rps(p_cat, y1).mean())
            cat_v1 = m["E1"]["arms"]["CatBoost-pi"]["rps"]
            save(name, dict(explanation="Leakage explains the 0.1925 claim", n_learning=int((~chm).sum()),
                            teams_absent_from_v2=missing,
                            elo_ol_v2=summary(r["p"][chm], y1), elo_ol_v1=m["E1"]["arms"]["Elo-OL"]["rps"],
                            catboost_pi_v2=summary(p_cat, y1), catboost_pi_v1=cat_v1, rounds=rounds,
                            supported=bool(cat_v2 <= 0.1975 and cat_v1 - cat_v2 >= 0.005)), t0)
        elif name == "A1":
            ml = []

            def one(tune, test, lo):
                r = elo_fit(arr, tune, loss="ml")
                ml.append(r["f"] + [r["beta"], r["th1"], r["th2"]])
                return ordlogit.probs(r["x"], r["beta"], r["th1"], r["th2"])[test]
            p_ml = per_year(v2, one)
            cfg = R.chosen("E3/GBT-all")
            X = R.X_for(v2, "GBT-all", cfg)

            def one_gbt(tune, test, lo):
                tr, va, refit = R.e3_split(v2, lo)
                return gbt.fit_predict("xgb", cfg, X, arr["y"], tr, va, refit, test, rps_obj=True)[0]
            p_g = per_year(v2, one_gbt)
            save(name, dict(explanation="Fitting on the judged metric is what helps",
                            elo_ml=dict(params=ml, rps=float(rps(p_ml, y).mean()), delta_ml_minus_rps=delta(p_ml, main, y, cl)),
                            gbt_all_rps_objective=dict(rps=float(rps(p_g, y).mean()),
                                                       delta_vs_softprob=delta(p_g, e3["GBT-all"], y, cl),
                                                       elo_ol_minus_variant=delta(main, p_g, y, cl))), t0)
        elif name == "A8":
            cfg = R.chosen("E3/GBT-all")
            rec = dict(explanation="The engineered features add little beyond one rating",
                       gbt_pi_minus_gbt_all=delta(e3["GBT-pi"], e3["GBT-all"], y, cl))
            X_all = R.X_for(v2, "GBT-all", cfg)
            for variant in ("plus_elo", "without_pi"):
                def one(tune, test, lo):
                    if variant == "plus_elo":
                        X = np.hstack([X_all, elo_x(arr, fits[[t[1] for t in R.TEST_YEARS].index(lo)])[:, None]])
                    else:
                        X = v2["base"]
                    tr, va, refit = R.e3_split(v2, lo)
                    return gbt.fit_predict("xgb", cfg, X.astype(np.float32), arr["y"], tr, va, refit, test)[0]
                p = per_year(v2, one)
                rec[variant] = dict(rps=float(rps(p, y).mean()), variant_minus_gbt_all=delta(p, e3["GBT-all"], y, cl),
                                    elo_ol_minus_variant=delta(main, p, y, cl))
            save(name, rec, t0)
        else:
            raise SystemExit(f"unknown ablation {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(LIGHT + HEAVY))
    run_ablations([s.strip() for s in ap.parse_args().only.split(",") if s.strip()])


if __name__ == "__main__":
    main()
