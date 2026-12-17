"""Main comparison (--part base) and ablations (--part a3 ... a9).

Heavy steps cache their per-day forecasts in data/forecasts/ (ignored by git); summaries go to results/.
"""

import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import backtest, evaluate, fetch, filters, gbm  # noqa: E402
from .backtest import ARMS, LEVELS  # noqa: E402

FC = fetch.CASE / "data" / "forecasts"
RES = fetch.CASE / "results"
SEED = 20001
UNITS = {  # name: (series, first test day, last test day, test days)
    "R-SP": ("mkt", "1963-12-24", "1993-06-30", 7428),
    "R-GBP": ("gbp", "1983-12-27", "1996-05-31", 3124),
    "H-Mkt": ("mkt", "1993-07-01", "2024-12-31", 7932),
    "H-GBP": ("gbp", "1996-06-03", "2024-12-31", 7169),
    "P-Mkt": ("mkt", "1929-11-13", "1959-12-31", 8540),
}
REPL, HELD = ["R-SP", "R-GBP"], ["H-Mkt", "H-GBP"]
MAIN = ["EVT", "N", "t", "skt", "FHS", "UEVT", "HS", "GBM"]
SIGMA_OF = {"EVT": 0, "N": 0, "FHS": 0, "EVT_k50": 0, "EVT_k150": 0, "EVT_k200": 0, "t": 1, "EVT_t": 1, "skt": 2}
SOURCE_N = {"R-SP": 7414, "R-GBP": 3274}
TABLE2 = {  # McNeil and Frey Table 2 counts: EVT, normal, t, unconditional EVT
    ("R-SP", 0.95): [366, 384, 404, 402], ("R-SP", 0.99): [73, 104, 78, 86], ("R-SP", 0.995): [43, 63, 45, 50],
    ("R-GBP", 0.95): [151, 169, 186, 156], ("R-GBP", 0.99): [35, 56, 40, 35], ("R-GBP", 0.995): [21, 41, 21, 21],
}
TABLE2_ARMS = ["EVT", "N", "t", "UEVT"]
DELTA = 0.010
LEVEL_IDX = {float(q): j for j, q in enumerate(LEVELS)}



def _flatten(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flatten(v, f"{prefix}{k}__")
        else:
            yield f"{prefix}{k}", v


def save_npz(path, out):
    """Nested dicts of arrays, keys joined with '__'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dict(_flatten(out)))


def load_npz(path):
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            *parents, leaf = k.split("__")
            node = out
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = z[k]
    return out


def cached(name, compute, force=False):
    """Load data/forecasts/<name>.npz or compute, save and time it."""
    path = FC / f"{name}.npz"
    if path.exists() and not force:
        return load_npz(path), None
    t0 = time.perf_counter()
    out = compute()
    save_npz(path, out)
    return out, time.perf_counter() - t0


def write_metrics(part, payload):
    """results/metrics.json for the main comparison, results/metrics_<part>.json per ablation, so parts that run in
    parallel never overwrite each other."""
    RES.mkdir(exist_ok=True)
    path = RES / ("metrics.json" if part == "base" else f"metrics_{part}.json")
    path.write_text(json.dumps({part: payload, "meta": meta({})}, indent=1, default=_json))


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def meta(prev):
    prev.update({
        "seed": SEED,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "workers": int(os.environ.get("GARCH_EVT_WORKERS", "8")),
        "versions": {p: metadata.version(p) for p in ("numpy", "pandas", "scipy", "arch", "lightgbm", "matplotlib")},
    })
    return prev



def load_series():
    return {"mkt": fetch.load_market(), "gbp": fetch.load_fx("DEXUSUK")}


def test_frame(loss, n=1000):
    """Test days of a series: dates and losses of days origin + 1 for every origin with n + 1 earlier losses."""
    origins = np.arange(n, len(loss) - 1)
    return origins, loss.index[origins + 1], loss.to_numpy()[origins + 1]


def unit_mask(dates, unit, expect=True):
    _, a, b, count = UNITS[unit]
    m = (dates >= a) & (dates <= b)
    if expect:
        assert m.sum() == count, (unit, int(m.sum()), count)
    return np.asarray(m)


def windows_1987(origins, loss_dates):
    """C6: the 1,000 origins from 1987-10-19 on, each window holding the crash."""
    i87 = loss_dates.get_loc(pd.Timestamp("1987-10-19"))
    return (origins >= i87) & (origins <= i87 + 999)


def bundle(loss, out, gbm_fc=None, n=1000, arms=None):
    """Per-day forecasts by arm, clipped (VaR >= 0.01, ES >= VaR), with the volatility used to standardise."""
    origins, dates, x = test_frame(loss, n)
    fc, sig = {}, {}
    for j, a in enumerate(ARMS):
        if arms is not None and a not in arms:
            continue
        if np.all(np.isnan(out["fc"][:, j])):
            continue
        fc[a] = out["fc"][:, j]
        sig[a] = out["sig"][:, SIGMA_OF[a]] if a in SIGMA_OF else np.ones(x.size)
    if gbm_fc is not None:
        g = np.full((x.size, LEVELS.size, 2), np.nan)
        g[:, : gbm.GBM_LEVELS.size] = gbm_fc
        fc["GBM"], sig["GBM"] = g, np.ones(x.size)
    clipped = {}
    for a in fc:
        v, e = fc[a][..., 0], fc[a][..., 1]
        clipped[a] = int(np.nansum(v < 0.01) + np.nansum(e < np.maximum(v, 0.01)))
        v = np.maximum(v, 0.01)
        fc[a] = np.stack([v, np.maximum(e, v)], axis=-1)
    return {"origins": origins, "dates": dates, "x": x, "fc": fc, "sig": sig, "clipped": clipped, "out": out}


def run_rolling(name, series, force=False, **kw):
    out, secs = cached(name, lambda: backtest.rolling(series, **kw), force)
    return out, secs


def base_rolling(series, force=False):
    res, secs = {}, None
    path = {s: FC / f"base_{s}.npz" for s in series}
    if all(p.exists() for p in path.values()) and not force:
        return {s: load_npz(p) for s, p in path.items()}, None
    t0 = time.perf_counter()
    res = backtest.rolling({s: v.to_numpy() for s, v in series.items()})
    for s in series:
        save_npz(path[s], res[s])
    return res, time.perf_counter() - t0


def _gbm_unit(loss, u, scaled, seed):
    origins, dates, _ = test_frame(loss)
    prob = gbm.Problem(loss.to_numpy(), loss.index, scaled=scaled)
    m = unit_mask(dates, u)
    sel = gbm.search(prob, UNITS[u][1], np.random.default_rng(seed))
    return gbm.forecast_unit(prob, origins[m], sel), sel


def gbm_arm(series, scaled=False, force=False, tag="base"):
    """Searches and forecasts of the GBM arm on the replication and held-out units (one process per unit,
    single-threaded LightGBM, which is faster than threads on 20,000 rows); returns {series: (n_test, 4, 2)} with NaN
    outside those units, and the search summaries."""
    paths = {s: (FC / f"{tag}_gbm_{s}.npz", FC / f"{tag}_gbm_{s}.json") for s in series}
    if not force and all(p.exists() and j.exists() for p, j in paths.values()):
        sels = {}
        for _, j in paths.values():
            sels.update(json.loads(j.read_text()))
        return {s: np.load(p)["fc"] for s, (p, _) in paths.items()}, sels, None
    t0 = time.perf_counter()
    units = [u for u in REPL + HELD if UNITS[u][0] in series]
    with ProcessPoolExecutor(len(units)) as ex:
        futs = {u: ex.submit(_gbm_unit, series[UNITS[u][0]], u, scaled, [SEED, i, int(scaled)])
                for i, u in enumerate(units)}
        done = {u: f.result() for u, f in futs.items()}
    out, sel_all = {}, {}
    for s, loss in series.items():
        _, dates, _ = test_frame(loss)
        fc = np.full((dates.size, gbm.GBM_LEVELS.size, 2), np.nan)
        sels = {}
        for u in units:
            if UNITS[u][0] == s:
                fc[unit_mask(dates, u)] = done[u][0]
                sels[u] = done[u][1]
                print(f"  GBM {tag} {u}: config {sels[u]['config']}, ratio {sels[u]['ratio']}", flush=True)
        np.savez_compressed(paths[s][0], fc=fc)
        paths[s][1].write_text(json.dumps(sels, default=_json))
        out[s] = fc
        sel_all.update(sels)
    return out, sel_all, time.perf_counter() - t0



_NULLS = {}


def null_for(T, alpha):
    key = (T, round(alpha, 6))
    if key not in _NULLS:
        _NULLS[key] = evaluate.christoffersen_null(T, alpha, np.random.default_rng([SEED, T, int(alpha * 1e5)]))
    return _NULLS[key]


def longest_run(h):
    best = cur = 0
    for v in h:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def cell(b, mask, arm, q, es_test=True, rng=None):
    """Calibration, scores and the ES test for one unit, arm and level; daily FZ0 kept for comparisons."""
    j = LEVEL_IDX[float(q)]
    v, e = b["fc"][arm][mask, j, 0], b["fc"][arm][mask, j, 1]
    if np.all(np.isnan(v)):
        return None
    x = b["x"][mask]
    a = 1.0 - q
    hits = x > v
    V, T = int(hits.sum()), int(hits.size)
    lr_uc, lr_ind, lr_cc = evaluate.christoffersen(hits, a)
    n_ind, n_cc = null_for(T, a)
    fz = filters.fz0(x, v, e, a)
    r = ((x - e) / b["sig"][arm][mask])[hits]
    return {
        "V": V, "T": T, "expected": T * a, "rate": V / T, "binom_p": evaluate.binom_p(V, T, a),
        "lr_ind": lr_ind, "lr_ind_p": evaluate.mc_p(lr_ind, n_ind), "lr_cc": lr_cc, "lr_cc_p": evaluate.mc_p(lr_cc, n_cc),
        "es_p": evaluate.es_boot_p(r, rng) if es_test else np.nan,
        "mean_var": float(v.mean()), "mean_es": float(e.mean()), "fz0": float(fz.mean()),
        "pinball": gbm.pinball(x, v, q), "longest_run": longest_run(hits),
        "_fz": pd.Series(fz, index=b["dates"][mask]),
    }


def all_cells(bundles, units, arms, levels, es_test=True):
    cells = {}
    for ui, u in enumerate(units):
        b = bundles[UNITS[u][0]]
        m = unit_mask(b["dates"], u)
        for ai, arm in enumerate(arms):
            if arm not in b["fc"]:
                continue
            for li, q in enumerate(levels):
                rng = np.random.default_rng([SEED, 7, ui, ai, li])
                c = cell(b, m, arm, q, es_test, rng)
                if c is not None:
                    cells[(u, arm, float(q))] = c
    return cells


def combine(cells, comps, units, levels, L=60, reps=2000, seed=SEED):
    """Equal-weight mean over `units` of the per-unit mean FZ0 difference arm1 - arm2, with a moving-block bootstrap
    on the union calendar (same draws for every comparison). comps: list of (arm1, arm2)."""
    cal = sorted(set().union(*[cells[(u, comps[0][0], float(levels[0]))]["_fz"].index for u in units]))
    cal = pd.DatetimeIndex(cal)
    starts, lens = evaluate.block_starts(len(cal), L, reps, np.random.default_rng([seed, L, len(units)]))
    res = {}
    for a1, a2 in comps:
        for q in levels:
            if not all((u, a1, float(q)) in cells and (u, a2, float(q)) in cells for u in units):
                continue
            D = np.vstack([(cells[(u, a1, float(q))]["_fz"] - cells[(u, a2, float(q))]["_fz"]).reindex(cal).to_numpy()
                           for u in units])
            stat, draws = evaluate.block_boot(D, starts, lens)
            s = evaluate.boot_summary(stat, draws)
            s["dm_t"] = {u: evaluate.dm_t(D[i]) for i, u in enumerate(units)}
            res[f"{a1}-{a2}@{q}"] = s
    return res


def public(cells):
    """Cells without the daily arrays, keyed 'unit|arm|q' for JSON."""
    return {f"{u}|{a}|{q}": {k: v for k, v in c.items() if not k.startswith("_")} for (u, a, q), c in cells.items()}


def cells_csv(cells, path):
    rows = [{"unit": u, "arm": a, "q": q, **{k: v for k, v in c.items() if not k.startswith("_")}}
            for (u, a, q), c in cells.items()]
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")



def claims(cells, bundles, comp, c7):
    C = {}
    rows, within = [], 0
    for (u, q), src in TABLE2.items():
        N = SOURCE_N[u]
        tol = 2.0 * np.sqrt(N * q * (1 - q))
        for arm, vs in zip(TABLE2_ARMS, src):
            c = cells[(u, arm, q)]
            vt = c["V"] * N / c["T"]
            ok = abs(vt - vs) <= tol
            within += ok
            rows.append({"unit": u, "q": q, "arm": arm, "V": c["V"], "T": c["T"], "V_rescaled": vt, "V_source": vs,
                         "tolerance": tol, "within": bool(ok), "binom_p": c["binom_p"]})
    pd.DataFrame(rows).to_csv(RES / "c1_table2.csv", index=False, float_format="%.4g")
    C["C1"] = {"within": int(within), "of": len(rows), "match": within >= 20, "rows": rows}

    c2 = []
    for u in REPL:
        for q in (0.99, 0.995):
            c2.append((u, q, cells[(u, "EVT", q)]["V"], cells[(u, "EVT", q)]["T"]))
    for u in ("H-Mkt", "H-GBP", "P-Mkt"):
        for q in (0.99, 0.995, 0.999):
            c2.append((u, q, cells[(u, "EVT", q)]["V"], cells[(u, "EVT", q)]["T"]))
    for name, us in (("pooled-mkt", ["P-Mkt", "R-SP", "H-Mkt"]), ("pooled-gbp", ["R-GBP", "H-GBP"])):
        for q in (0.99, 0.995, 0.999):
            c2.append((name, q, sum(cells[(u, "EVT", q)]["V"] for u in us), sum(cells[(u, "EVT", q)]["T"] for u in us)))
    p = [evaluate.binom_p(V, T, 1 - q) for _, q, V, T in c2]
    adj = evaluate.holm(p)
    c2rows = [{"cell": f"{u}@{q}", "V": V, "T": T, "expected": T * (1 - q), "p": pi, "p_holm": pa,
               "power_1.3x_at_0.05": evaluate.binom_power(T, 1 - q, 0.05),
               "power_1.3x_at_holm_first": evaluate.binom_power(T, 1 - q, 0.05 / len(c2))}
              for (u, q, V, T), pi, pa in zip(c2, p, adj)]
    rejected = [r["cell"] for r in c2rows if r["p_holm"] <= 0.05]
    repl_fail = [r["cell"] for r in c2rows[:4] if r["p"] <= 0.05]
    verdict = "contradicted" if rejected else ("partial" if repl_fail else "match")
    C["C2"] = {"cells": c2rows, "rejected_after_holm": rejected, "replication_unadjusted_fail": repl_fail,
               "outcome": verdict, "match": verdict == "match"}

    c3 = {}
    for u in UNITS:
        for q in (0.99, 0.995):
            c = cells[(u, "N", q)]
            c3[f"{u}@{q}"] = {"V": c["V"], "expected": c["expected"], "p": c["binom_p"],
                              "rejected_too_many": c["binom_p"] <= 0.05 and c["V"] > c["expected"]}
    rep = [c3[f"{u}@{q}"]["rejected_too_many"] for u in REPL for q in (0.99, 0.995)]
    new = [c3[f"{u}@{q}"]["rejected_too_many"] for u in ("H-Mkt", "H-GBP", "P-Mkt") for q in (0.99, 0.995)]
    n_rej = sum(rep) + sum(new)
    outcome = "match" if all(rep) and sum(new) >= 5 else ("contradicted" if n_rej < 5 else "partial")
    C["C3"] = {"cells": c3, "rejected_replication": int(sum(rep)), "rejected_new": int(sum(new)),
               "outcome": outcome, "match": outcome == "match"}

    c4, evt_best = {}, 0
    for u in REPL:
        for q in (0.95, 0.99, 0.995):
            dist = {a: abs(cells[(u, a, q)]["V"] - cells[(u, a, q)]["expected"]) for a in TABLE2_ARMS}
            best = [a for a in TABLE2_ARMS if np.isclose(dist[a], min(dist.values()))]
            c4[f"{u}@{q}"] = {"distance": dist, "closest": best}
            evt_best += "EVT" in best
    C["C4"] = {"cells": c4, "evt_closest_or_tied": int(evt_best), "match": evt_best >= 4}

    c5 = {f"{u}|{a}|{q}": cells[(u, a, q)]["es_p"] for u in REPL for a in ("EVT", "N") for q in (0.95, 0.99, 0.995)}
    ok_n = all(c5[f"{u}|N|{q}"] < 0.01 for u in REPL for q in (0.95, 0.99, 0.995))
    ok_gbp = all(c5[f"R-GBP|EVT|{q}"] > 0.05 for q in (0.95, 0.99, 0.995))
    ok_sp = all(c5[f"R-SP|EVT|{q}"] <= 0.10 for q in (0.99, 0.995))
    C["C5"] = {"p": c5, "normal_all_below_0.01": ok_n, "evt_gbp_above_0.05": ok_gbp, "evt_sp_at_most_0.10": ok_sp,
               "match": ok_n and ok_gbp and ok_sp}

    b = bundles["mkt"]
    loss_dates = fetch.load_market().index
    sel = windows_1987(b["origins"], loss_dates)
    xi_l, xi_g = b["out"]["evt"][sel, 0], b["out"]["evt"][sel, 5]
    C["C6"] = {"windows": int(sel.sum()), "first_origin": str(loss_dates[b["origins"][sel][0]].date()),
               "last_origin": str(loss_dates[b["origins"][sel][-1]].date()),
               "loss_median": float(np.median(xi_l)), "gain_median": float(np.median(xi_g)),
               "loss_gt_gain": int(np.sum(xi_l > xi_g)),
               "loss_q05_q95": np.quantile(xi_l, [0.05, 0.95]), "gain_q05_q95": np.quantile(xi_g, [0.05, 0.95])}
    C["C6"]["match"] = bool(-0.020 <= C["C6"]["loss_median"] <= 0.468 and -0.276 <= C["C6"]["gain_median"] <= 0.084
                            and C["C6"]["loss_gt_gain"] > 500)

    rows = {}
    for q in (0.99, 0.995):
        s = c7[f"EVT-{comp[q]}@{q}"]
        rows[q] = s
    above = [rows[q]["lo"] > 0 for q in rows]
    below = [rows[q]["hi"] < 0 for q in rows]
    base_score = 2 if all(below) else (0 if any(above) else 1)
    match = (not any(above)) and all(rows[q]["hi"] < DELTA for q in rows)
    C["C7"] = {"competitor": {str(q): comp[q] for q in comp}, "intervals": {str(q): rows[q] for q in rows},
               "BASE": base_score, "outcome": "match" if match else ("contradicted" if any(above) else "inconclusive"),
               "match": match}

    c8 = {u: cells[(u, "EVT", 0.99)]["lr_cc_p"] for u in UNITS}
    C["C8"] = {"lr_cc_p": c8, "passing": int(sum(v > 0.05 for v in c8.values())),
               "match": sum(v > 0.05 for v in c8.values()) >= 4}

    status = ("reproduced" if all(C[k]["match"] for k in ("C1", "C2", "C3", "C4", "C5", "C6"))
              else "not-reproduced" if C["C2"]["outcome"] == "contradicted" else "partly-reproduced")
    unc = int(C["C2"]["match"]) + int(C["C8"]["match"])
    return C, status, unc


def diagnostics(b):
    """THEORY and PARAMS rules per unit, on the EVT method's filter and tail."""
    out, pml, evt, diag = b["out"], b["out"]["params"]["N"], b["out"]["evt"], b["out"]["diag"]
    pers = pml[:, 2] + pml[:, 3]
    res = {}
    for u, (ser, *_rest) in UNITS.items():
        if b["series"] != ser:
            continue
        m = unit_mask(b["dates"], u)
        sm = m & ~np.isnan(diag[:, 0])
        lb_both = float(np.mean((diag[sm, 0] > 0.05) & (diag[sm, 1] > 0.05)))
        bind_s = float(np.mean(pers[sm] >= filters.BOUND))
        ks = float(np.mean(diag[sm, 2] > 0.05))
        xi_ok = bool(np.all(evt[m, 0] < 1))
        theory = 2 if (lb_both >= 0.8 and bind_s <= 0.05 and ks >= 0.8 and xi_ok) else 1
        se_med = float(np.nanmedian(evt[m, 3]))
        q05, q95 = np.quantile(pers[m], [0.05, 0.95])
        params = 2 if (se_med < 0.10 and q95 - q05 < 0.05) else 1
        spread = {name: np.quantile(arr[m], [0.05, 0.5, 0.95]) for name, arr in
                  (("phi", pml[:, 0]), ("persistence", pers), ("xi", evt[:, 0]), ("beta_u", evt[:, 1]))}
        res[u] = {"sampled_windows": int(sm.sum()), "ljung_box_both_pass": lb_both,
                  "ljung_box_z_pass": float(np.mean(diag[sm, 0] > 0.05)),
                  "ljung_box_z2_pass": float(np.mean(diag[sm, 1] > 0.05)),
                  "bound_binds_sampled": bind_s, "bound_binds_all": float(np.mean(pers[m] >= filters.BOUND)),
                  "ks_pass": ks, "xi_below_1": xi_ok, "xi_on_bound": int(np.sum(evt[m, 4] > 0)),
                  "THEORY": theory, "median_se_xi": se_med, "persistence_q05_q95": [q05, q95], "PARAMS": params,
                  "spread_q05_q50_q95": spread,
                  "retried": {d: int(out["retried"][d][m].sum()) for d in out["retried"]},
                  "carried": {d: int(out["carried"][d][m].sum()) for d in out["carried"]}}
    return res



def figures(bundles, cells, combo_all):
    b = bundles["mkt"]
    m = (b["dates"] >= "1987-07-01") & (b["dates"] <= "1988-06-30")
    d, x = b["dates"][m], b["x"][m]
    j = LEVEL_IDX[0.99]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(d, x, color="0.6", lw=0.7, label="loss (%)")
    for arm, st, mk in (("EVT", "-", "o"), ("N", "--", "^"), ("UEVT", ":", "s")):
        v = b["fc"][arm][m, j, 0]
        ax.plot(d, v, st, lw=1, label=f"{arm} VaR 0.99")
        h = x > v
        ax.scatter(d[h], x[h], marker=mk, s=25, label=f"{arm} violations ({h.sum()})")
    ax.set_title("Market losses around October 1987 with one-day VaR at 0.99 (cf. McNeil and Frey Figs. 7-8)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(RES / "fig_1987_violations.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharey=True)
    for ax, s in zip(axes, ("mkt", "gbp")):
        bb = bundles[s]
        ax.plot(bb["dates"], bb["out"]["evt"][:, 0], lw=0.5, label="loss tail")
        ax.plot(bb["dates"], bb["out"]["evt"][:, 5], lw=0.5, alpha=0.6, label="gain tail")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel(r"$\hat\xi$ " + {"mkt": "market", "gbp": "sterling"}[s])
        ax.legend(fontsize=7)
    fig.suptitle("GPD shape of the standardised residuals, 1,000-day rolling windows (k = 100)")
    fig.tight_layout()
    fig.savefig(RES / "fig_xi_path.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for arm, color in (("FHS", "C0"), ("skt", "C1")):
        ks = [f"EVT-{arm}@{q}" for q in LEVELS]
        mid = [combo_all[k]["mean"] for k in ks]
        err = np.array([[combo_all[k]["mean"] - combo_all[k]["lo"], combo_all[k]["hi"] - combo_all[k]["mean"]]
                        for k in ks]).T
        ax.errorbar(np.arange(LEVELS.size) + (0.1 if arm == "skt" else 0), mid, yerr=err, fmt="o", color=color,
                    label=f"EVT minus {arm}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(LEVELS.size), [str(q) for q in LEVELS])
    ax.set_xlabel("q")
    ax.set_ylabel("mean FZ0 difference (negative: EVT better)")
    ax.set_title("Five units, 90 % block-bootstrap intervals", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fig_evt_minus_fhs.png", dpi=110)
    plt.close(fig)



def part_base(force=False):
    series = load_series()
    timings = {}
    t0 = time.perf_counter()
    eng, secs = base_rolling(series, force)
    timings["rolling_s"] = secs
    g, sels, secs = gbm_arm(series, force=force)
    timings["gbm_s"] = secs
    bundles = {}
    for s in series:
        bundles[s] = bundle(series[s], eng[s], g[s])
        bundles[s]["series"] = s
    t1 = time.perf_counter()
    arms = MAIN + ["EVT_k50", "EVT_k150", "EVT_k200", "EVT_t"]
    cells = all_cells(bundles, list(UNITS), arms, LEVELS)
    comp = {}
    for q in (0.99, 0.995):
        scores = {a: np.mean([cells[(u, a, q)]["fz0"] for u in REPL]) for a in ("t", "skt", "FHS", "GBM")}
        comp[q] = min(scores, key=scores.get)
        comp[f"scores@{q}"] = scores
    comp_arms = {q: comp[q] for q in (0.99, 0.995)}
    pairs = [(a, b) for i, a in enumerate(MAIN) for b in MAIN[i + 1:]]
    c7_all = combine(cells, pairs, HELD, (0.99, 0.995))
    c7 = combine(cells, [("EVT", comp_arms[q]) for q in (0.99, 0.995)], HELD, (0.99, 0.995))
    sens = {L: combine(cells, [("EVT", comp_arms[q]) for q in (0.99, 0.995)], HELD, (0.99, 0.995), L=L)
            for L in (20, 250)}
    fam = {k: v for k, v in c7_all.items() if k.endswith(("@0.99", "@0.995"))}
    adj = evaluate.holm([v["p"] for v in fam.values()])
    for (k, v), a in zip(fam.items(), adj):
        v["p_holm"] = float(a)
    C, status, unc = claims(cells, bundles, comp_arms, c7)
    diag = {**diagnostics(bundles["mkt"]), **diagnostics(bundles["gbp"])}
    theory = 2 if all(v["THEORY"] == 2 for v in diag.values()) else 1
    params = 2 if all(v["PARAMS"] == 2 for v in diag.values()) else 1
    all5 = list(UNITS)
    a1_comps = [("FHS", "HS"), ("EVT", "UEVT"), ("EVT", "FHS"), ("UEVT", "HS")]
    a2_comps = [("EVT", "FHS"), ("EVT", "skt"), ("EVT", "t"), ("EVT", "N")]
    combo_all = combine(cells, a1_comps + a2_comps[1:], all5, LEVELS)
    combo_held = combine(cells, a2_comps, HELD, LEVELS)
    k_comps = [("EVT_k50", "EVT"), ("EVT_k150", "EVT"), ("EVT_k200", "EVT"), ("EVT_t", "EVT")]
    combo_k = combine(cells, k_comps, all5, LEVELS)
    figures(bundles, cells, combo_all)
    cells_csv(cells, RES / "calibration_base.csv")
    t_eval = time.perf_counter() - t1
    timings["evaluation_s"] = t_eval
    timings["total_s_this_invocation"] = time.perf_counter() - t0
    payload = {
        "status": status, "claims": C, "UNC_verified": unc, "THEORY_verified": theory, "PARAMS_verified": params,
        "BASE_verified": C["C7"]["BASE"], "competitor_selection": comp, "C7_sensitivity_block_length": sens,
        "pairwise_held_out": c7_all, "diagnostics": diag, "clipped": {s: bundles[s]["clipped"] for s in bundles},
        "gbm_search": sels, "ablation1_2_all_units": combo_all, "ablation2_held_out": combo_held,
        "ablation3_k": combo_k, "cells": public(cells), "timings": timings, "data": fetch.cleaning_log(),
    }
    write_metrics("base", payload)
    print(json.dumps({"status": status, **{k: C[k]["match"] for k in C}, "UNC": unc, "THEORY": theory,
                      "PARAMS": params, "BASE": C["C7"]["BASE"], "competitor": {str(k): v for k, v in comp_arms.items()},
                      "timings": timings}, indent=1, default=_json))
    return payload


def _base_cells(arms, units=None, es_test=False):
    series = load_series()
    eng, _ = base_rolling(series)
    bundles = {}
    for s in series:
        bundles[s] = bundle(series[s], eng[s])
        bundles[s]["series"] = s
    return series, bundles, all_cells(bundles, units or list(UNITS), arms, LEVELS, es_test)


def _competitor():
    m = json.loads((RES / "metrics.json").read_text())
    return {float(k): v for k, v in m["base"]["claims"]["C7"]["competitor"].items()}


def _summ(cells, arms, units, levels=LEVELS):
    return {f"{u}|{a}|{q}": {"V": c["V"], "T": c["T"], "binom_p": c["binom_p"], "fz0": c["fz0"],
                             "mean_var": c["mean_var"]}
            for (u, a, q), c in cells.items() if a in arms and u in units and q in [float(v) for v in levels]}


def part_a3(force=False):
    """Threshold k (from the base run) and window n in {500, 2000}."""
    series, bundles, cells = _base_cells(["EVT", "FHS"], units=["R-SP", "R-GBP", "H-Mkt", "H-GBP"])
    units = ["R-SP", "R-GBP", "H-Mkt", "H-GBP"]
    res, timing = {}, {}
    for n in (500, 2000):
        eng, secs = run_rolling(f"a3_n{n}", {s: v.to_numpy() for s, v in series.items()}, force,
                                n=n, dists=("N",), extra=False)
        timing[f"n{n}_s"] = secs
        for s in series:
            bb = bundle(series[s], eng[s], n=n)
            bb["series"] = s
            for u in units:
                if UNITS[u][0] != s:
                    continue
                m = unit_mask(bb["dates"], u)
                for arm in ("EVT", "FHS"):
                    for q in LEVELS:
                        c = cell(bb, m, arm, q, es_test=False)
                        cells[(u, f"{arm}_n{n}", float(q))] = c
    comps = [("EVT_n500", "EVT"), ("EVT_n2000", "EVT"), ("FHS_n500", "FHS"), ("FHS_n2000", "FHS"),
             ("EVT_n500", "FHS_n500"), ("EVT_n2000", "FHS_n2000")]
    res["n_window"] = combine(cells, comps, units, LEVELS)
    res["cells"] = _summ(cells, [a for a in {k[1] for k in cells}], units)
    res["timings"] = timing
    write_metrics("a3", res)
    return res


def part_a4(force=False):
    """GJR filter for GARCH-N, FHS, EVT and GARCH-skt; EVT on the GARCH-t residuals comes from the base run."""
    series, bundles, cells = _base_cells(["EVT", "FHS", "N", "skt", "EVT_t"])
    eng, secs = run_rolling("a4_gjr", {s: v.to_numpy() for s, v in series.items()}, force,
                            dists=("N", "skt"), o=1, extra=False)
    for s in series:
        bb = bundle(series[s], eng[s], arms=["EVT", "FHS", "N", "skt"])
        bb["series"] = s
        for u in UNITS:
            if UNITS[u][0] != s:
                continue
            m = unit_mask(bb["dates"], u)
            for arm in ("EVT", "FHS", "N", "skt"):
                for q in LEVELS:
                    cells[(u, f"GJR_{arm}", float(q))] = cell(bb, m, arm, q, es_test=False)
        pers = filters.persistence(eng[s]["params"]["N"].T, o=1)
        bundles[s]["gjr_gamma_median"] = float(np.median(eng[s]["params"]["N"][:, 3]))
        bundles[s]["gjr_bound_share"] = float(np.mean(pers >= filters.BOUND))
    comps = [("GJR_EVT", "EVT"), ("GJR_FHS", "FHS"), ("GJR_skt", "skt"), ("GJR_EVT", "GJR_FHS"),
             ("GJR_EVT", "GJR_skt"), ("EVT_t", "EVT"), ("EVT_t", "FHS")]
    res = {"all_units": combine(cells, comps, list(UNITS), LEVELS), "held_out": combine(cells, comps, HELD, LEVELS),
           "gjr_gamma_median": {s: bundles[s]["gjr_gamma_median"] for s in series},
           "gjr_bound_share": {s: bundles[s]["gjr_bound_share"] for s in series},
           "cells": _summ(cells, ["GJR_EVT", "GJR_FHS", "GJR_N", "GJR_skt", "EVT_t"], list(UNITS)),
           "timings": {"rolling_s": secs}}
    write_metrics("a4", res)
    return res


def _fz_block(x, start, stop, alpha, seed):
    """GARCH-FZ fitted on x[:start + 1] (all history up to the first origin of the block), then forecasts for the
    origins start..stop-1 with the parameters fixed."""
    p, _ = filters.garch_fz_fit(x[: start + 1], alpha, np.random.default_rng(seed))
    b, g, cv, ce = filters._fz_unpack(p)
    k = filters.fz_kappa(x[: stop], b, g)  # k[t] uses losses up to t - 1, so k[t + 1] forecasts day t + 1
    return start, cv * k[start + 1: stop + 1], ce * k[start + 1: stop + 1], p


def part_a5(force=False):
    """GARCH-FZ of Patton, Ziegel and Chen: parameters minimising FZ0 on all history, refitted every 250 test days."""
    series, bundles, cells = _base_cells(["EVT", "FHS", "skt", "t"])
    t0 = time.perf_counter()
    computed = False
    for s, loss in series.items():
        path = FC / f"a5_fz_{s}.npz"
        if path.exists() and not force:
            continue
        computed = True
        x = loss.to_numpy()
        origins = np.arange(1000, x.size - 1)
        fc = np.full((origins.size, LEVELS.size, 2), np.nan)
        tasks = []
        with ProcessPoolExecutor(int(os.environ.get("GARCH_EVT_WORKERS", "8"))) as ex:
            for j, q in enumerate(LEVELS):
                for bi, st in enumerate(range(0, origins.size, 250)):
                    o = origins[st: st + 250]
                    tasks.append((j, st, ex.submit(_fz_block, x, o[0], o[-1] + 1, 1 - q, [SEED, 5, j, bi])))
            for j, st, f in tasks:
                _, v, e, _ = f.result()
                fc[st: st + v.size, j, 0], fc[st: st + v.size, j, 1] = v, e
        np.savez_compressed(path, fc=fc)
    for s, loss in series.items():
        fc = np.load(FC / f"a5_fz_{s}.npz")["fc"]
        v = np.maximum(fc[..., 0], 0.01)
        bundles[s]["fc"]["GARCH-FZ"] = np.stack([v, np.maximum(fc[..., 1], v)], axis=-1)
        bundles[s]["sig"]["GARCH-FZ"] = np.ones(v.shape[0])
        for u in UNITS:
            if UNITS[u][0] != s:
                continue
            m = unit_mask(bundles[s]["dates"], u)
            for q in LEVELS:
                cells[(u, "GARCH-FZ", float(q))] = cell(bundles[s], m, "GARCH-FZ", q, es_test=False)
    comps = [("EVT", "GARCH-FZ"), ("FHS", "GARCH-FZ")]
    res = {"held_out": combine(cells, comps, HELD, LEVELS), "all_units": combine(cells, comps, list(UNITS), LEVELS),
           "cells": _summ(cells, ["GARCH-FZ"], list(UNITS)),
           "timings": {"fit_s": time.perf_counter() - t0 if computed else None}}
    write_metrics("a5", res)
    return res


def part_a6(force=False):
    """Parameters refitted every 20 test days, volatility filtered daily."""
    series, bundles, cells = _base_cells(["EVT", "FHS", "N"])
    eng, secs = run_rolling("a6_refit20", {s: v.to_numpy() for s, v in series.items()}, force,
                            dists=("N",), refit_every=20, extra=False)
    for s in series:
        bb = bundle(series[s], eng[s])
        bb["series"] = s
        for u in UNITS:
            if UNITS[u][0] != s:
                continue
            m = unit_mask(bb["dates"], u)
            for arm in ("EVT", "FHS", "N"):
                for q in LEVELS:
                    cells[(u, f"{arm}_r20", float(q))] = cell(bb, m, arm, q, es_test=False)
    comps = [("EVT_r20", "EVT"), ("FHS_r20", "FHS"), ("N_r20", "N"), ("EVT_r20", "FHS_r20")]
    res = {"all_units": combine(cells, comps, list(UNITS), LEVELS),
           "cells": _summ(cells, ["EVT_r20", "FHS_r20", "N_r20"], list(UNITS)), "timings": {"rolling_s": secs}}
    write_metrics("a6", res)
    return res


def _dists_for(comp):
    extra = sorted({c for c in comp.values() if c in ("t", "skt")})
    return tuple(["N"] + extra)


def part_a7(force=False):
    """Data choices: the current factor file, sterling seen by a holder of dollars, Saturdays compounded in P-Mkt."""
    comp = _competitor()
    dists = _dists_for(comp)
    arms = ["EVT", "FHS", "N"] + list(dists[1:])
    series, bundles, cells = _base_cells(arms)
    variants = {
        "live_file": ("mkt", fetch.load_market(fetch.MARKET_LIVE).loc[:"2024-12-31"], ["P-Mkt", "R-SP", "H-Mkt"]),
        "gbp_reversed": ("gbp", fetch.load_fx("DEXUSUK", sign=1.0), ["R-GBP", "H-GBP"]),
        "saturdays_compounded": ("mkt", fetch.load_market(saturdays="compound").loc[:"1960-01-31"], ["P-Mkt"]),
    }
    res, timing = {}, {}
    for name, (ser, loss, units) in variants.items():
        eng, secs = run_rolling(f"a7_{name}", {ser: loss.to_numpy()}, force, dists=dists, extra=False)
        timing[name] = secs
        bb = bundle(loss, eng[ser])
        bb["series"] = ser
        vc = {}
        for u in units:
            m = unit_mask(bb["dates"], u, expect=name != "saturdays_compounded")
            for arm in arms:
                for q in LEVELS:
                    vc[(u, arm, float(q))] = cell(bb, m, arm, q, es_test=False)
        comps = sorted({("EVT", c) for c in (comp[0.99], comp[0.995], "FHS") if c != "GBM"})
        out = {"cells": _summ(vc, arms, units), "base_cells": _summ(cells, arms, units)}
        out["variant"] = combine(vc, comps, units, (0.99, 0.995))
        out["base"] = combine(cells, comps, units, (0.99, 0.995))
        res[name] = out
    res["timings"] = timing
    res["live_file_sha256"] = fetch.sha256(fetch.CASE / fetch.MARKET_LIVE)
    write_metrics("a7", res)
    return res


def part_a8(force=False):
    """GBM on losses divided by the EWMA volatility, same search budget."""
    series, bundles, cells = _base_cells(["EVT", "FHS"], units=REPL + HELD)
    g0, _, _ = gbm_arm(series)
    g1, sels, secs = gbm_arm(series, scaled=True, force=force, tag="a8")
    for s in series:
        for tag, g in (("GBM", g0[s]), ("GBM_scaled", g1[s])):
            full = np.full((g.shape[0], LEVELS.size, 2), np.nan)
            full[:, : gbm.GBM_LEVELS.size] = g
            v = np.maximum(full[..., 0], 0.01)
            bundles[s]["fc"][tag] = np.stack([v, np.maximum(full[..., 1], v)], axis=-1)
            bundles[s]["sig"][tag] = np.ones(v.shape[0])
        for u in REPL + HELD:
            if UNITS[u][0] != s:
                continue
            m = unit_mask(bundles[s]["dates"], u)
            for tag in ("GBM", "GBM_scaled"):
                for q in gbm.GBM_LEVELS:
                    cells[(u, tag, float(q))] = cell(bundles[s], m, tag, q, es_test=False)
    comps = [("GBM_scaled", "GBM"), ("EVT", "GBM_scaled"), ("FHS", "GBM_scaled")]
    res = {"held_out": combine(cells, comps, HELD, gbm.GBM_LEVELS),
           "replication": combine(cells, comps, REPL, gbm.GBM_LEVELS),
           "cells": _summ(cells, ["GBM", "GBM_scaled"], REPL + HELD, gbm.GBM_LEVELS),
           "search": sels, "timings": {"gbm_s": secs}}
    write_metrics("a8", res)
    return res


def part_a9(force=False):
    """Ten industry portfolios and four more H.10 rates, parameters refitted every 5 test days, combined like C7."""
    comp = _competitor()
    dists = _dists_for(comp)
    arms = ["EVT", "FHS", "N"] + list(dists[1:])
    ind = fetch.load_industries()
    series = {f"ind_{c}": ind[c] for c in ind.columns}
    series.update({c: fetch.load_fx(c) for c in ("DEXJPUS", "DEXSZUS", "DEXCAUS", "DEXUSAL")})
    eng, secs = run_rolling("a9_units", {s: v.to_numpy() for s, v in series.items()}, force,
                            dists=dists, refit_every=5, extra=False)
    cells = {}
    for i, (s, loss) in enumerate(series.items()):
        bb = bundle(loss, eng[s])
        m = np.ones(bb["x"].size, dtype=bool)
        for arm in arms:
            for q in LEVELS:
                cells[(s, arm, float(q))] = cell(bb, m, arm, q, es_test=False)
    units = list(series)
    comps = [("EVT", "FHS")] + ([("EVT", comp[0.99])] if comp[0.99] not in ("FHS", "GBM") else []) + \
            ([("EVT", comp[0.995])] if comp[0.995] not in ("FHS", "GBM", comp[0.99]) else [])
    res = {"units": {s: {"first_test_day": str(test_frame(series[s])[1][0].date()),
                         "test_days": int(test_frame(series[s])[1].size)} for s in series},
           "combined": combine(cells, comps, units, LEVELS),
           "evt_binomial_p": {f"{s}|{q}": cells[(s, "EVT", float(q))]["binom_p"] for s in units for q in LEVELS},
           "cells": _summ(cells, arms, units), "timings": {"rolling_s": secs}}
    p = [cells[(s, "EVT", q)]["binom_p"] for s in units for q in (0.99, 0.995, 0.999)]
    res["evt_holm_rejections_0.99_up"] = int(np.sum(evaluate.holm(p) <= 0.05))
    write_metrics("a9", res)
    return res


def part_shape(force=False):
    """Tail shapes read from the cached base forecasts: skewed t and t degrees of freedom per unit, and where the 1987
    windows' median tail index falls among the R-SP windows."""
    series = load_series()
    eng, _ = base_rolling(series)
    res = {}
    for s, loss in series.items():
        _, dates, _ = test_frame(loss)
        p = eng[s]["params"]
        for u, (ser, *_rest) in UNITS.items():
            if ser != s:
                continue
            m = unit_mask(dates, u)
            eta = p["skt"][m, 4]
            res[u] = {"skt_eta_q05_q50_q95": np.quantile(eta, [0.05, 0.5, 0.95]),
                      "skt_xi_implied_by_median_eta": 1 / np.median(eta),
                      "skt_lambda_median": np.median(p["skt"][m, 5]), "t_nu_median": np.median(p["t"][m, 4])}
    origins, dates, _ = test_frame(series["mkt"])
    xi = eng["mkt"]["evt"][:, 0]
    med87 = np.median(xi[windows_1987(origins, series["mkt"].index)])
    rsp = xi[unit_mask(dates, "R-SP")]
    res["C6_1987"] = {"loss_xi_median_1987_windows": med87, "R-SP_loss_xi_median": np.median(rsp),
                      "R-SP_share_of_windows_below": np.mean(rsp < med87)}
    write_metrics("shape", res)
    print(json.dumps(res, indent=1, default=_json))


def part_smoke(force=False):
    """Forty sterling forecasts through the parallel engine; checks an install, writes nothing to results/."""
    x = fetch.load_fx("DEXUSUK").to_numpy()[-1042:]
    out = backtest.rolling({"gbp": x}, chunks=2, workers=2)["gbp"]
    v = out["fc"][:, ARMS.index("EVT"), LEVEL_IDX[0.99], 0]
    assert v.size == 41 and np.all(np.isfinite(v)), v
    print(f"smoke ok: {v.size} forecasts, mean EVT VaR 0.99 = {v.mean():.3f} %")


PARTS = {"base": part_base, "a3": part_a3, "a4": part_a4, "a5": part_a5, "a6": part_a6, "a7": part_a7,
         "a8": part_a8, "a9": part_a9, "shape": part_shape, "smoke": part_smoke}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", default="base", choices=list(PARTS) + ["all"])
    ap.add_argument("--force", action="store_true", help="recompute cached forecasts")
    args = ap.parse_args()
    for name in (PARTS if args.part == "all" else [args.part]):
        t0 = time.perf_counter()
        PARTS[name](args.force)
        print(f"part {name}: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
