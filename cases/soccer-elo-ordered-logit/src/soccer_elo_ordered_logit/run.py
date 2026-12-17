"""The experiment. Parts: `searches` (four 30-configuration searches, cached in results/searches.json), `base` (E1, E2,
E3 main arms with the cached configurations; the default) and `e2sens` (the E2 refits before each season label)."""

import argparse
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd

from . import bootstrap, data, features, filters, gbt, ordlogit
from .fetch import CACHE, DATA, RESULTS
from .rps import rps, summary

warnings.filterwarnings("ignore", message="Failed to optimize method")

ELO_STARTS = [(10, 0.5), (10, 1.5), (20, 0), (20, 1), (40, 0.5), (40, 1.5)]
PI_STARTS = [(0.02, 0.5), (0.035, 0.7), (0.06, 0.5), (0.06, 0.9), (0.1, 0.3), (0.1, 0.7)]
TEST_YEARS = [("TY1", "2014-07-01", "2015-06-30"), ("TY2", "2015-07-01", "2016-06-30"),
              ("TY3", "2016-07-01", "2017-06-28")]
FEATURE_VERSION = 1
ARMS_E3 = ["Elo-OL", "Pi-OL", "League priors", "GBT-all", "GBT-pi", "CatBoost-pi"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load(name: str) -> dict:
    """name "v1c": cleaned v1.0 plus the 206 challenge matches as a last block; "v2": cleaned v2.0."""
    if name == "v1c":
        df = data.with_challenge(data.load_isdb("1.0"), data.load_challenge())
    else:
        df = data.load_isdb("2.0")
        df["challenge"] = False
    arr, teams = data.encode(df)
    path = CACHE / f"features_{name}_v{FEATURE_VERSION}.npz"
    if path.exists():
        z = np.load(path)
        base = z["base"]
        pi = {(r, h): z[f"pi_{r[0]}_{r[1]}_{h}"] for r in features.PI_RATES for h in features.PI_HISTORY}
    else:
        t = time.time()
        base = features.build_base(df, arr)
        pi = features.all_pi(arr)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, base=base, **{f"pi_{r[0]}_{r[1]}_{h}": v for (r, h), v in pi.items()})
        log(f"{name}: features built in {time.time() - t:.0f} s")
    return dict(name=name, df=df, arr=arr, base=base, pi=pi, date=df["Date"].to_numpy(),
                ch=df["challenge"].to_numpy(bool))


def X_for(ds: dict, arm: str, cfg: dict) -> np.ndarray:
    pi = ds["pi"][(tuple(cfg["pi_rates"]), cfg["pi_history"])]
    return (np.hstack([ds["base"], pi]) if arm == "GBT-all" else pi).astype(np.float32)


def between(ds, lo, hi) -> np.ndarray:
    return (ds["date"] >= np.datetime64(lo)) & (ds["date"] <= np.datetime64(hi)) & ~ds["ch"]


def shift_year(d: str, years: int) -> str:
    return str((pd.Timestamp(d) + pd.DateOffset(years=years)).date())


def e3_split(ds, ty_start: str) -> tuple:
    va_lo = shift_year(ty_start, -1)
    day_before = str((pd.Timestamp(ty_start) - pd.Timedelta(days=1)).date())
    va_end = str((pd.Timestamp(va_lo) - pd.Timedelta(days=1)).date())
    tr = between(ds, "2002-07-01", va_end)
    va = between(ds, va_lo, day_before)
    return tr, va, tr | va


def e1_split(ds) -> tuple:
    old = (ds["arr"]["season"] >= 2002) & ~ds["ch"]
    tr = old & (ds["date"] <= np.datetime64("2016-03-21"))
    va = old & (ds["date"] >= np.datetime64("2016-03-22"))
    return tr, va, tr | va


def runner(arr: dict, model: str, home_adv: float = 0.0):
    args = (arr["block"], arr["h"], arr["a"], arr["gh"], arr["ga"], arr["n_teams"])
    if model == "Elo-OL":
        return lambda f: filters.elo_pass(*args, f[0], f[1], home_adv)[0]
    act = np.ones(len(arr["h"]), np.bool_)
    return lambda f: filters.pi_pass(*args, f[0], f[1], act)[0][:, 4]


MODEL_SPEC = {
    "Elo-OL": dict(f_starts=ELO_STARTS, f_bounds=[(1, 200), (0, 3)], f_scale=[10, 1], ol_start=(0.5, -1.0, 0.25)),
    "Pi-OL": dict(f_starts=PI_STARTS, f_bounds=[(0.001, 0.5), (0, 1)], f_scale=[0.01, 1], ol_start=(1.0, -1.0, 0.25)),
}


def fit_rating(arr: dict, model: str, w: np.ndarray, **kw) -> dict:
    spec = {**MODEL_SPEC[model], **kw}
    r = ordlogit.fit(runner(arr, model), arr["y"], w.astype(float), **spec)
    r["p"] = ordlogit.probs(r.pop("x"), r["beta"], r["th1"], r["th2"])
    return r


def fit_record(r: dict, model: str, where: str, n_tune: int) -> dict:
    names = ["k0", "gamma"] if model == "Elo-OL" else ["lambda_pi", "gamma_pi"]
    rec = dict(model=model, fit=where, n_tune=n_tune, **dict(zip(names, r["f"])), beta=r["beta"], theta1=r["th1"],
               theta2=r["th2"], tune_rps=r["fun"], start_spread=max(r["start_funs"]) - min(r["start_funs"]),
               converged=r["converged"])
    rec["home_adv_points"] = -100 * (r["th1"] + r["th2"]) / (2 * r["beta"]) if model == "Elo-OL" else None
    rec["draw_equal_teams"] = float(1 / (1 + np.exp(-r["th2"])) - 1 / (1 + np.exp(-r["th1"])))
    return rec


def league_priors(df: pd.DataFrame) -> np.ndarray:
    """Each league's W/D/L shares in its previous season; before a league's second season, all earlier matches."""
    y = df["y"].to_numpy()
    onehot = np.eye(3)[y]
    real = ~df["challenge"].to_numpy(bool)
    tab = (pd.DataFrame(onehot[real], columns=["W", "D", "L"]).assign(Lge=df["Lge"].to_numpy()[real],
                                                                      season=df["season"].to_numpy()[real])
           .groupby(["Lge", "season"])[["W", "D", "L"]].mean())
    seasons = tab.reset_index().groupby("Lge")["season"].apply(sorted).to_dict()
    blocks = df["block"].to_numpy() if "block" in df else (df["Date"] - data.EPOCH).dt.days.to_numpy()
    cum = pd.DataFrame(onehot * real[:, None]).groupby(blocks).sum().cumsum().shift(fill_value=0)
    out = cum.loc[blocks].to_numpy()
    out = np.where(out.sum(axis=1, keepdims=True) > 0, out / np.maximum(out.sum(axis=1, keepdims=True), 1), 1 / 3)
    for (lge, season), pos in df.groupby(["Lge", "season"]).indices.items():
        prev = [s for s in seasons.get(lge, []) if s < season]
        if prev:
            out[pos] = tab.loc[(lge, prev[-1])].to_numpy()
    return out


def search(ds: dict, arm: str, kind: str, tr, va, out: dict, key: str) -> None:
    rec = out.setdefault(key, dict(arm=arm, data=ds["name"], n_train=int(tr.sum()), n_val=int(va.sum()), trials=[]))
    done = len(rec["trials"])
    y = ds["arr"]["y"]
    for i, cfg in enumerate(gbt.configs(kind)):
        if i < done:
            continue
        X = X_for(ds, arm, cfg)
        t = time.time()
        _, rounds, val = gbt.train(kind, X[tr], y[tr], cfg, Xva=X[va], yva=y[va])
        rec["trials"].append(dict(config=cfg, val_rps=val, rounds=rounds, seconds=round(time.time() - t, 1)))
        log(f"{key} config {i + 1}: val RPS {val:.5f}, {rounds} rounds, {time.time() - t:.0f} s")
        best = min(rec["trials"], key=lambda r: r["val_rps"])
        rec["chosen"] = best["config"]
        rec["chosen_val_rps"] = best["val_rps"]
        (RESULTS / "searches.json").write_text(dumps(out))


def part_searches() -> None:
    path = RESULTS / "searches.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    v2 = load("v2")
    tr, va, _ = e3_split(v2, TEST_YEARS[0][1])
    t0 = time.time()
    search(v2, "GBT-pi", "xgb", tr, va, out, "E3/GBT-pi")
    search(v2, "CatBoost-pi", "cat", tr, va, out, "E3/CatBoost-pi")
    search(v2, "GBT-all", "xgb", tr, va, out, "E3/GBT-all")
    v1c = load("v1c")
    tr, va, _ = e1_split(v1c)
    search(v1c, "CatBoost-pi", "cat", tr, va, out, "E1/CatBoost-pi")
    out["_meta"] = dict(machine=platform.processor(), threads=gbt.NTHREAD)
    path.write_text(dumps(out))
    log(f"searches done in {(time.time() - t0) / 60:.1f} min")


def chosen(key: str) -> dict:
    s = json.loads((RESULTS / "searches.json").read_text())
    if key not in s or len(s[key]["trials"]) < 30:
        raise SystemExit(f"results/searches.json lacks the finished search {key}; run `run --part searches` first")
    cfg = s[key]["chosen"]
    cfg["pi_rates"] = tuple(cfg["pi_rates"])
    return cfg


def recalibration(p: np.ndarray, o: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration of the outcome o on logit(p) (Cox 1958): (intercept, slope)."""
    from scipy.optimize import minimize
    z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))

    def nll(b):
        q = 1 / (1 + np.exp(-(b[0] + b[1] * z)))
        g = q - o
        return -(o * np.log(q + 1e-15) + (1 - o) * np.log(1 - q + 1e-15)).sum(), np.array([g.sum(), (g * z).sum()])
    b = minimize(nll, [0.0, 1.0], jac=True, method="BFGS").x
    return float(b[0]), float(b[1])


def calibration(p: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for k, name in ((0, "W"), (2, "L")):
        a, b = recalibration(p[:, k], (y == k).astype(float))
        out[f"{name}_intercept"], out[f"{name}_slope"] = a, b
    out["D_observed_minus_forecast"] = float((y == 1).mean() - p[:, 1].mean())
    out["pass"] = bool(all(0.9 <= out[f"{n}_slope"] <= 1.1 and abs(out[f"{n}_intercept"]) <= 0.05 for n in "WL")
                       and abs(out["D_observed_minus_forecast"]) <= 0.01)
    return out


def reliability_figure(preds: dict, y: np.ndarray, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for k, (ax, name) in enumerate(zip(axes, ["home win", "draw", "away win"])):
        for arm, p in preds.items():
            order = np.argsort(p[:, k], kind="stable")
            bins = np.array_split(order, 10)
            ax.plot([p[b, k].mean() for b in bins], [(y[b] == k).mean() for b in bins], "o-", ms=3, label=arm)
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], "k:", lw=1)
        ax.set(title=f"{name}, 10 equal-count bins", xlabel="mean forecast", ylabel="observed share")
    axes[0].legend(fontsize=8)
    fig.suptitle("E3 rolling test, 45,129 matches")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def whiteness(df: pd.DataFrame, p: np.ndarray, idx: np.ndarray) -> float:
    """Pooled lag-1 autocorrelation of each team's surprises across consecutive matches within a season."""
    y = df["y"].to_numpy()[idx]
    s = (y == 0) + 0.5 * (y == 1) - (p[:, 0] + p[:, 1] / 2)
    t = pd.DataFrame(dict(team=np.concatenate([df["HT"].to_numpy()[idx], df["AT"].to_numpy()[idx]]),
                          season=np.tile(df["Sea"].to_numpy()[idx], 2), order=np.tile(idx, 2),
                          s=np.concatenate([s, -s])))
    t = t.sort_values(["team", "season", "order"], kind="stable")
    nxt = t.groupby(["team", "season"])["s"].shift(-1)
    ok = nxt.notna()
    return float(np.corrcoef(t["s"][ok], nxt[ok])[0, 1])


def homogeneity(df: pd.DataFrame, p: np.ndarray, idx: np.ndarray) -> dict:
    y = df["y"].to_numpy()[idx]
    lg = df["Lge"].to_numpy()[idx]
    flagged = []
    for l in np.unique(lg):
        m = lg == l
        z = [((y[m] == k).mean() - p[m, k].mean()) / (np.sqrt((p[m, k] * (1 - p[m, k])).sum()) / m.sum())
             for k in (0, 1)]
        if max(abs(z[0]), abs(z[1])) > 2:
            flagged.append(str(l))
    share = len(flagged) / len(np.unique(lg))
    return dict(leagues=int(len(np.unique(lg))), flagged=flagged, share=share, pass_=share <= 0.15)


def e1(v1c: dict, res: dict, cache: dict) -> None:
    arr, ch = v1c["arr"], v1c["ch"]
    y = arr["y"][ch]
    challenge = v1c["df"][ch].reset_index(drop=True)
    preds = {}
    tune = (arr["season"] >= 2010) & ~ch
    for model in ("Elo-OL", "Pi-OL"):
        r = fit_rating(arr, model, tune)
        res["fits"].append(fit_record(r, model, "E1", int(tune.sum())))
        preds[model] = r["p"][ch]
        log(f"E1 {model}: {res['fits'][-1]}")
    preds["League priors"] = league_priors(v1c["df"])[ch]
    tr, va, refit = e1_split(v1c)
    fid = {}
    for arm, kind, cfg in (("GBT-all", "xgb", gbt.HUBACEK), ("GBT-pi", "xgb", gbt.HUBACEK),
                           ("CatBoost-pi", "cat", chosen("E1/CatBoost-pi"))):
        X = X_for(v1c, arm, cfg)
        preds[arm], rounds, val = gbt.fit_predict(kind, cfg, X, arr["y"], tr, va, refit, ch)
        fid[arm] = dict(rounds=rounds, val_rps=val, n_train=int(tr.sum()), n_val=int(va.sum()))
        log(f"E1 {arm}: {rounds} rounds, val RPS {val:.5f}")
    for name in ("hubacek", "constantinou"):
        preds[f"Submitted {name.capitalize()}"] = data.load_submission(name, challenge)
    hub = preds["Submitted Hubacek"]
    out = {}
    for arm, p in preds.items():
        out[arm] = summary(p, y)
        out[arm]["vs_hubacek"] = bootstrap.paired_bootstrap(rps(p, y) - rps(hub, y))
    out["GBT-all"]["mad_to_hubacek"] = float(np.abs(preds["GBT-all"] - hub).mean())
    res["E1"] = dict(n=int(ch.sum()), n_tune=int(tune.sum()), arms=out, gbt=fid)
    cache["E1"] = dict(y=y, **preds)


def e2(v1c: dict, res: dict, cache: dict, leagues28: set) -> None:
    arr, ch, df = v1c["arr"], v1c["ch"], v1c["df"]
    score = (arr["season"] >= 2010) & ~ch & df["Lge"].isin(leagues28).to_numpy()
    y = arr["y"][score]
    preds = {}
    tune = (arr["season"] >= 2006) & (arr["season"] <= 2009) & ~ch
    r = fit_rating(arr, "Elo-OL", tune)
    res["fits"].append(fit_record(r, "Elo-OL", "E2", int(tune.sum())))
    preds["Elo-OL"] = r["p"][score]
    s = arr["season"]
    tr, va = (s >= 2002) & (s <= 2008) & ~ch, (s == 2009) & ~ch
    fid = {}
    for arm in ("GBT-all", "GBT-pi"):
        X = X_for(v1c, arm, gbt.HUBACEK)
        preds[arm], rounds, val = gbt.fit_predict("xgb", gbt.HUBACEK, X, arr["y"], tr, va, tr | va, score)
        fid[arm] = dict(rounds=rounds, val_rps=val)
        log(f"E2 {arm}: {rounds} rounds, val RPS {val:.5f}")
    season = s[score]
    out = {}
    for arm, p in preds.items():
        out[arm] = summary(p, y)
        r_ = rps(p, y)
        out[arm]["mean_of_season_means"] = float(pd.Series(r_).groupby(season).mean().mean())
        out[arm]["by_season"] = pd.Series(r_).groupby(season).mean().round(5).to_dict()
    cl = (df["Lge"].to_numpy()[score].astype(object) + "_" + season.astype(str)).astype(str)
    d = rps(preds["Elo-OL"], y) - rps(preds["GBT-all"], y)
    res["E2"] = dict(n=int(score.sum()), n_tune=int(tune.sum()), n_train=int((tr | va).sum()), arms=out, gbt=fid,
                     delta_elo_minus_gbt_all=bootstrap.cluster_bootstrap(d, cl))
    cache["E2"] = dict(y=y, cluster=cl, season=season, **preds)


def e3(v2: dict, res: dict, cache: dict) -> None:
    arr, df = v2["arr"], v2["df"]
    lp = league_priors(df)
    cfgs = {arm: chosen(f"E3/{arm}") for arm in ("GBT-all", "GBT-pi", "CatBoost-pi")}
    parts = {arm: [] for arm in ARMS_E3}
    idx_all, ty_all, gb = [], [], {}
    for ty, lo, hi in TEST_YEARS:
        test = between(v2, lo, hi)
        idx_all.append(np.flatnonzero(test))
        ty_all += [ty] * int(test.sum())
        tune = between(v2, shift_year(lo, -4), str((pd.Timestamp(lo) - pd.Timedelta(days=1)).date()))
        for model in ("Elo-OL", "Pi-OL"):
            r = fit_rating(arr, model, tune)
            res["fits"].append(fit_record(r, model, ty, int(tune.sum())))
            parts[model].append(r["p"][test])
            log(f"E3 {ty} {model}: {res['fits'][-1]}")
        parts["League priors"].append(lp[test])
        tr, va, refit = e3_split(v2, lo)
        for arm, cfg in cfgs.items():
            kind = "cat" if arm == "CatBoost-pi" else "xgb"
            p, rounds, val = gbt.fit_predict(kind, cfg, X_for(v2, arm, cfg), arr["y"], tr, va, refit, test)
            parts[arm].append(p)
            gb[f"{ty}/{arm}"] = dict(rounds=rounds, val_rps=val, n_train=int(tr.sum()), n_val=int(va.sum()),
                                     n_refit=int(refit.sum()))
            log(f"E3 {ty} {arm}: {rounds} rounds, val RPS {val:.5f}")
    idx = np.concatenate(idx_all)
    ty = np.array(ty_all)
    y = arr["y"][idx]
    lge = df["Lge"].to_numpy()[idx]
    cl = (lge.astype(object) + "_" + ty).astype(str)
    preds = {arm: np.vstack(v) for arm, v in parts.items()}
    per = {arm: rps(p, y) for arm, p in preds.items()}
    out = {arm: summary(p, y) | dict(calibration=calibration(p, y)) for arm, p in preds.items()}
    d = per["Elo-OL"] - per["GBT-all"]
    c3 = bootstrap.cluster_bootstrap(d, cl)
    c3["equal_weight_league_mean"] = float(pd.Series(d).groupby(lge).mean().mean())
    c3["reading"] = bootstrap.read_c3(c3)
    secondary = {f"Elo-OL minus {arm}": bootstrap.cluster_bootstrap(per["Elo-OL"] - per[arm], cl)
                 for arm in ARMS_E3 if arm != "Elo-OL"}
    rows = []
    for t in np.unique(ty):
        m = ty == t
        rows.append(dict(test_year=t, n=int(m.sum()), **{arm: float(per[arm][m].mean()) for arm in ARMS_E3}))
    pd.DataFrame(rows).to_csv(RESULTS / "e3_by_test_year.csv", index=False, float_format="%.5f")
    bl = pd.DataFrame(dict(league=lge, test_year=ty, **{arm: per[arm] for arm in ARMS_E3}))
    bl.groupby("league").agg(n=("Elo-OL", "size"), **{arm: (arm, "mean") for arm in ARMS_E3}).to_csv(
        RESULTS / "e3_by_league.csv", float_format="%.5f")
    bl.groupby(["league", "test_year"]).agg(n=("Elo-OL", "size"), **{arm: (arm, "sum") for arm in ARMS_E3}).to_csv(
        RESULTS / "e3_cluster_sums.csv", float_format="%.6f")
    reliability_figure({k: preds[k] for k in ("Elo-OL", "GBT-all", "Pi-OL", "League priors")}, y,
                       RESULTS / "reliability_e3.png")
    fits = [f for f in res["fits"] if f["model"] == "Elo-OL" and f["fit"].startswith("TY")]
    stab = {}
    for k, tol in (("k0", 0.2), ("gamma", 0.2), ("beta", 0.2)):
        v = np.array([f[k] for f in fits])
        stab[k] = dict(values=v.tolist(), max_rel_dev=float(np.abs(v / v.mean() - 1).max()), pass_=bool(
            np.abs(v / v.mean() - 1).max() <= tol))
    for k in ("theta1", "theta2"):
        v = np.array([f[k] for f in fits])
        stab[k] = dict(values=v.tolist(), max_abs_dev=float(np.abs(v - v.mean()).max()),
                       pass_=bool(np.abs(v - v.mean()).max() <= 0.10))
    tune1 = between(v2, shift_year(TEST_YEARS[0][1], -4), "2014-06-30")
    f1 = fits[0]
    x1 = runner(arr, "Elo-OL")([f1["k0"], f1["gamma"]])
    two = ordlogit.fit(lambda f: x1, arr["y"], tune1.astype(float), two_slopes=True,
                       ol_start=(f1["beta"], f1["theta1"], f1["theta2"]))
    b1, b2 = two["beta"], two["beta2"]
    diag = dict(
        whiteness_lag1=whiteness(df, preds["Elo-OL"], idx),
        proportional_odds=dict(beta1=b1, beta2=b2, rel_diff=abs(b1 - b2) / ((b1 + b2) / 2),
                               tune_rps_two_slopes=two["fun"], tune_rps_one_slope=f1["tune_rps"]),
        homogeneity=homogeneity(df, preds["Elo-OL"], idx),
        stability=stab,
    )
    diag["whiteness_pass"] = abs(diag["whiteness_lag1"]) <= 0.02
    diag["proportional_odds"]["pass_"] = diag["proportional_odds"]["rel_diff"] <= 0.10
    res["E3"] = dict(n=int(len(y)), clusters=int(len(np.unique(cl))), arms=out, c3=c3, secondary=secondary,
                     gbt=gb, configs=cfgs, diagnostics=diag)
    cache["E3"] = dict(y=y, idx=idx, cluster=cl, test_year=ty, **preds)


def verdict(res: dict) -> dict:
    e1, e2, e3 = res["E1"]["arms"], res["E2"]["arms"], res["E3"]
    c = dict(
        C1=dict(value=e1["Elo-OL"]["rps"], target=0.2035, match=0.2010 <= e1["Elo-OL"]["rps"] <= 0.2060,
                accuracy=e1["Elo-OL"]["accuracy"]),
        C2a=dict(value=e2["GBT-all"]["rps"], target=0.2055, match=0.2035 <= e2["GBT-all"]["rps"] <= 0.2075),
        C2b=dict(value=e2["GBT-pi"]["rps"], target=0.2067, match=0.2047 <= e2["GBT-pi"]["rps"] <= 0.2087),
        C3=dict(value=e3["c3"]["mean"], lo=e3["c3"]["lo"], hi=e3["c3"]["hi"], reading=e3["c3"]["reading"],
                match=e3["c3"]["reading"] in ("superior", "tie")),
        C4=dict(value=e1["CatBoost-pi"]["rps"], target=0.1925, match=0.1900 <= e1["CatBoost-pi"]["rps"] <= 0.1950),
    )
    if all(c[k]["match"] for k in ("C1", "C2a", "C2b", "C3")):
        status = "reproduced"
    elif c["C3"]["reading"] == "contradicted":
        status = "not-reproduced"
    else:
        status = "partly-reproduced"
    base = {"superior": 2, "tie": 1, "inconclusive": 1, "contradicted": 0}[c["C3"]["reading"]]
    return dict(claims=c, status=status, verified_base=base)


def part_base() -> None:
    t0 = time.time()
    RESULTS.mkdir(exist_ok=True)
    res = dict(fits=[], meta=dict(machine=platform.processor(), python=platform.python_version(),
                                  threads=gbt.NTHREAD))
    cache = {}
    leagues28 = set(pd.read_excel(DATA / "Hubacek_predictions_20170330.xlsx", sheet_name="Prediction")["Lge"])
    v1c = load("v1c")
    e1(v1c, res, cache)
    e2(v1c, res, cache, leagues28)
    v2 = load("v2")
    e3(v2, res, cache)
    res["verdict"] = verdict(res)
    res["meta"]["seconds"] = round(time.time() - t0)
    (RESULTS / "metrics.json").write_text(dumps(res))
    pd.DataFrame(res["fits"]).to_csv(RESULTS / "fits.csv", index=False, float_format="%.6g")
    for k, v in cache.items():
        np.savez_compressed(CACHE / f"preds_{k}.npz", **{n.replace(" ", "_"): a for n, a in v.items()})
    log(f"base done in {(time.time() - t0) / 60:.1f} min: {dumps(res['verdict'])}")


def part_e2sens() -> None:
    t0 = time.time()
    v1c = load("v1c")
    arr, ch, df = v1c["arr"], v1c["ch"], v1c["df"]
    leagues28 = set(pd.read_excel(DATA / "Hubacek_predictions_20170330.xlsx", sheet_name="Prediction")["Lge"])
    in28 = df["Lge"].isin(leagues28).to_numpy()
    s = arr["season"]
    parts = {k: [] for k in ("Elo-OL", "GBT-all", "GBT-pi")}
    ys, cls, rec = [], [], []
    for season in range(2010, 2018):
        score = (s == season) & in28 & ~ch
        tr, va = (s >= 2002) & (s <= season - 2) & ~ch, (s == season - 1) & ~ch
        tune = (s >= season - 4) & (s <= season - 1) & ~ch
        r = fit_rating(arr, "Elo-OL", tune)
        parts["Elo-OL"].append(r["p"][score])
        row = dict(season=season, n=int(score.sum()), k0=r["f"][0], gamma=r["f"][1], beta=r["beta"])
        for arm in ("GBT-all", "GBT-pi"):
            p, rounds, val = gbt.fit_predict("xgb", gbt.HUBACEK, X_for(v1c, arm, gbt.HUBACEK), arr["y"], tr, va,
                                             tr | va, score)
            parts[arm].append(p)
            row[f"{arm}_rounds"] = rounds
        ys.append(arr["y"][score])
        cls.append(df["Lge"].to_numpy()[score].astype(object) + f"_{season}")
        for arm in parts:
            row[arm] = float(rps(parts[arm][-1], ys[-1]).mean())
        rec.append(row)
        log(f"E2 sensitivity {season}: {row}")
    y = np.concatenate(ys)
    cl = np.concatenate(cls)
    preds = {k: np.vstack(v) for k, v in parts.items()}
    out = dict(n=int(len(y)), by_season=rec, arms={k: summary(p, y) for k, p in preds.items()},
               delta_elo_minus_gbt_all=bootstrap.cluster_bootstrap(rps(preds["Elo-OL"], y) - rps(preds["GBT-all"], y),
                                                                   cl),
               seconds=round(time.time() - t0))
    (RESULTS / "e2_sensitivity.json").write_text(dumps(out))
    log(f"e2sens done in {(time.time() - t0) / 60:.1f} min")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["searches", "base", "e2sens"], default="base")
    part = ap.parse_args().part
    RESULTS.mkdir(exist_ok=True)
    {"searches": part_searches, "base": part_base, "e2sens": part_e2sens}[part]()


if __name__ == "__main__":
    main()
