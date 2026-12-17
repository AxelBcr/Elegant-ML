"""C9: completeness, Gutenberg-Richter, short-term incompleteness, background, residuals and isotropy, on the judged
fit (magnitudes binned by etas's own rounding, the C1 fit)."""

import json
import math
import time

import numpy as np
import pandas as pd
from etas.mc_b_est import estimate_beta_tinti, estimate_mc, ks_test_gr
from scipy.stats import kstest

from . import clean
from .clean import RESULTS, SCORES, UNITS
from .run import KEY_UNITS, SEED, log, write_json


def b_tinti(m, mc, dm=0.1):
    m = m[m >= mc - dm / 2 - 1e-9]
    return float(estimate_beta_tinti(m, mc=mc, delta_m=dm) / math.log(10)), int(len(m))


def b_aki(m, mc_edge):
    m = m[m >= mc_edge]
    return float(1 / (np.log(10) * (m.mean() - mc_edge))), int(len(m))


def completeness(unit, ev_etas, ev_int, n_main=10_000):
    u = UNITS[unit]
    tr = (ev_etas["window"] == "training").to_numpy()
    res = {}
    np.random.seed(SEED)
    for name, m, dm, n_samples in (("judged_fit_bins", ev_etas["magnitude"].to_numpy()[tr], 0.1, n_main),
                                   ("integer_rounded", ev_int["magnitude"].to_numpy()[tr], 0.1, 1000)):
        mcs = np.round(np.arange(u.mc, u.mc + 1.01, dm), 2)
        m = np.round(m, 2)
        _, ks, ps, best, beta = estimate_mc(m, mcs, delta_m=dm, p_pass=0.1, n_samples=n_samples)
        res[name] = {"mc_estimate": None if best is None else float(best), "n_samples": n_samples,
                     "p_values": {f"{a:.2f}": float(p) for a, p in zip(mcs, ps)}}
    if unit == "SanJac_10":
        raw = ev_int["magnitude_raw"].to_numpy()[tr]
        mcs = np.round(np.arange(1.00, 1.31, 0.01), 2)
        _, ks, ps, best, beta = estimate_mc(np.round(raw, 2), mcs, delta_m=0.01, p_pass=0.1, n_samples=1000)
        res["raw_dm_0.01"] = {"mc_estimate": None if best is None else float(best), "n_samples": 1000,
                              "p_values": {f"{a:.2f}": float(p) for a, p in zip(mcs, ps)}}
    res["pass"] = res["judged_fit_bins"]["mc_estimate"] is not None and \
        res["judged_fit_bins"]["mc_estimate"] <= u.mc + 1e-9
    return res


def gutenberg_richter(unit, ev_etas, ev_int):
    u = UNITS[unit]
    m = ev_etas["magnitude"].to_numpy()
    win = ev_etas["window"].to_numpy()
    tr = win == "training"
    cut = {f"{u.mc + 0.2 * k:.1f}": b_tinti(m[tr], round(u.mc + 0.2 * k, 1)) for k in range(4)}
    b0 = cut[f"{u.mc:.1f}"][0]
    raw = ev_int["magnitude_raw"].to_numpy()
    aki = {f"{u.mc + 0.2 * k:.1f}": b_aki(raw[tr], u.mc + 0.2 * k - 0.005) for k in range(4)}
    b_train = b_tinti(m[tr], u.mc)[0]
    b_test = b_tinti(m[win == "test"], u.mc)[0]
    ks_d, p_gr, _ = ks_test_gr(np.round(m[tr], 2), mc=u.mc, delta_m=0.1, n_samples=1000)
    targ = pd.read_csv(SCORES / f"ETAS_targets_{unit}.csv")
    bg = targ["P_background"].to_numpy() > 0.5
    tm = np.round(targ["magnitude"].to_numpy(), 2)
    return {"tinti_b_by_cutoff": cut, "aki_b_raw_by_cutoff": aki, "b_training": b_train, "b_test": b_test,
            "cutoff_rule_pass": bool(all(abs(v[0] - b0) <= 0.1 for v in cut.values())),
            "window_rule_pass": bool(abs(b_train - b_test) <= 0.1),
            "ks_distance_from_fitted_gr": float(ks_d), "ks_p_value": float(p_gr),
            "b_background_p0_gt_0.5": b_tinti(tm[bg], u.mc), "b_triggered_p0_lt_0.5": b_tinti(tm[~bg], u.mc),
            "pass": bool(all(abs(v[0] - b0) <= 0.1 for v in cut.values()) and abs(b_train - b_test) <= 0.1)}


WINDOW = 200


def mc_maxc(m):
    h = np.bincount(np.rint(m * 10).astype(int))
    return round(np.argmax(h) / 10 + 0.2, 1)


def window_mc(m, start, n=WINDOW):
    """Maximum-curvature Mc of m[start:start + n]; None when the window would leave m, since the method's windows
    hold exactly n events."""
    if start < 0 or start + n > len(m):
        return None
    return float(mc_maxc(m[start:start + n]))


def short_term(unit, ev_int):
    u = UNITS[unit]
    test = ev_int[ev_int["window"] == "test"].reset_index(drop=True)
    first = int(np.flatnonzero(ev_int["window"].to_numpy() == "test")[0])
    allm = ev_int["magnitude"].to_numpy()[:first + len(test)]
    mct = [window_mc(allm, first + k - WINDOW + 1) for k in range(len(test))]
    done = np.array([v for v in mct if v is not None])
    big = test.nlargest(3, "magnitude")
    profiles = {}
    for i, row in big.iterrows():
        profiles[f"{row['time']:%Y-%m-%d} M{row['magnitude']:.1f}"] = {
            "mc_every_100_events": [window_mc(allm, first + i + k) for k in range(0, 1000, 100)],
            "events_to_test_end": int(len(test) - i)}
    return {"share_test_events_window_mc_above_Mc": float(np.mean(done > u.mc + 1e-9)) if len(done) else None,
            "n_trailing_windows": int(len(done)),
            "after_largest_test_events": profiles}


def background(unit, etas_scores):
    u = UNITS[unit]
    targ = pd.read_csv(SCORES / f"ETAS_targets_{unit}.csv", parse_dates=["time"])
    yearly = targ.groupby(targ["time"].dt.year)["P_background"].sum()
    disp = float(yearly.var(ddof=1) / yearly.mean())
    sc = etas_scores.copy()
    t0 = pd.Timestamp(u.timewindow_end)
    blk = ((sc["time"] - t0) // pd.Timedelta(days=30)).astype(int)
    obs = sc.groupby(blk).size()
    exp = sc.groupby(blk)["int_lambd"].sum()
    blocks = pd.DataFrame({"observed": obs, "expected": exp}).fillna(0.0)
    pearson = float((((blocks.observed - blocks.expected) ** 2) / blocks.expected).sum() / len(blocks))
    return {"yearly_background_counts": {int(k): float(v) for k, v in yearly.items()},
            "dispersion_index_yearly": disp, "blocks_30d_observed_expected": blocks.round(2).values.tolist(),
            "pearson_dispersion_30d": pearson, "expected_total": float(exp.sum()), "observed_total": int(obs.sum())}


def residuals(unit, etas_scores):
    x = etas_scores["int_lambd"].to_numpy()
    n = len(x)
    ks = kstest(x, "expon")
    crit = 1.36 / math.sqrt(n)
    return {"n": n, "ks_distance": float(ks.statistic), "critical_5pct": crit, "pass": bool(ks.statistic < crit),
            "expected": float(x.sum())}


def isotropy(unit, params, n_sim=100):
    """Eigenvalue ratio of the p_ij-weighted covariance of aftershock offsets around the 10 largest training events,
    against direct-aftershock sets drawn from the fitted isotropic kernel."""
    from etas.inversion import coppersmith
    pij = pd.read_csv(SCORES / f"ETAS_top10_pij_{unit}.csv")
    targ = pd.read_csv(SCORES / f"ETAS_targets_{unit}.csv").set_index("target_id")
    ev = clean.event_set(unit)
    raw = clean.load_raw(unit).set_index("index")
    rng = np.random.default_rng(SEED)
    lat_min, lat_max, lon_min, lon_max = clean.region_bounds(unit)
    mref = UNITS[unit].mc - clean.DELTA_M / 2
    out = []
    for sid, g in pij.groupby("source_id"):
        s = raw.loc[sid]
        tg = targ.loc[g["target_id"]]
        y = np.radians(tg["latitude"].to_numpy() - s["latitude"]) * 6378.1
        x = np.radians(tg["longitude"].to_numpy() - s["longitude"]) * 6378.1 * math.cos(math.radians(s["latitude"]))
        w = g["Pij"].to_numpy()
        ratio = _ratio(x, y, w)
        m = float(g["source_magnitude"].iloc[0])
        dm = 10 ** params["log10_d"] * math.exp(params["gamma"] * (m - mref))
        rmax = coppersmith(m, 4)["SSRL"] * 100
        n_eff = max(3, int(round(w.sum())))
        sims = []
        for _ in range(n_sim):
            xs, ys = [], []
            while len(xs) < n_eff:
                k = 4 * n_eff
                r = np.sqrt(dm * (rng.random(k) ** (-1 / params["rho"]) - 1))
                th = rng.random(k) * 2 * np.pi
                dx, dy = r * np.sin(th), r * np.cos(th)
                la = s["latitude"] + np.degrees(dy / 6378.1)
                lo = s["longitude"] + np.degrees(dx / (6378.1 * math.cos(math.radians(s["latitude"]))))
                ok = (r <= rmax) & (la >= lat_min) & (la <= lat_max) & (lo >= lon_min) & (lo <= lon_max)
                xs += list(dx[ok])
                ys += list(dy[ok])
            sims.append(_ratio(np.array(xs[:n_eff]), np.array(ys[:n_eff]), np.ones(n_eff)))
        sims = np.array(sims)
        out.append({"source_id": int(sid), "magnitude": m, "time": str(s["time"]), "n_eff": n_eff,
                    "eigen_ratio": ratio, "sim_median": float(np.median(sims)),
                    "share_sim_at_least_observed": float(np.mean(sims >= ratio))})
    return out


def _ratio(x, y, w):
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    c = np.cov(np.vstack([x - mx, y - my]), aweights=w, bias=True)
    ev = np.linalg.eigvalsh(c)
    return float(ev[-1] / max(ev[0], 1e-12))


def main(args, metrics):
    t0 = time.perf_counter()
    out = {}
    csep = json.loads((RESULTS / "csep.json").read_text())
    for unit in KEY_UNITS:
        log(f"theory {unit}")
        ev_etas = clean.event_set(unit, "etas")
        ev_int = clean.event_set(unit, "int")
        etas = json.loads((RESULTS / f"etas_{unit}.json").read_text())
        judged = pd.read_csv(SCORES / f"ETAS_judged_{unit}.csv", parse_dates=["time"])
        out[unit] = {"completeness": completeness(unit, ev_etas, ev_int, n_main=200 if args.smoke else 10_000),
                     "gutenberg_richter": gutenberg_richter(unit, ev_etas, ev_int),
                     "short_term": short_term(unit, ev_int), "background": background(unit, judged),
                     "residuals": residuals(unit, judged),
                     "residuals_source_convention": residuals(
                         unit, pd.read_csv(SCORES / f"ETAS_source_{unit}.csv", parse_dates=["time"])),
                     "isotropy": isotropy(unit, etas["params"]),
                     "magnitude_csep_pass_rate": csep[unit]["magnitude"]["pass_rate"]}
    ok = all(out[u]["completeness"]["pass"] and out[u]["gutenberg_richter"]["pass"]
             and out[u]["magnitude_csep_pass_rate"] >= 0.90 for u in KEY_UNITS) and \
        out["SanJac_10"]["residuals"]["pass"]
    out["THEORY_score"] = 2 if ok else 1
    write_json("theory.json", out)
    metrics["steps"]["theory_seconds"] = time.perf_counter() - t0
