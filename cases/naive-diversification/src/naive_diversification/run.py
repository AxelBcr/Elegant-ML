"""Full experiment: C1-C7, the ablations, and the targets table. Writes results/.

uv run python -m naive_diversification.run                    # base, c6, c7 (the claims), then targets
uv run python -m naive_diversification.run --ablations        # ablations 1-5 (ablation 0 is in base, 6 is c7)
uv run python -m naive_diversification.run --part base --part abl3
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread per process: the parallelism is across simulated paths

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from functools import cache  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from . import source as src  # noqa: E402
from .data import CASE, DATASETS, load, release  # noqa: E402
from .inference import block_indices, bootstrap_diff, ceq_delta, hac_tests, jk_memmel, sig_class  # noqa: E402
from .metrics import backtest, ceq, near_zero_counts, return_loss, sharpe, turnover_and_net  # noqa: E402
from .simulate import SEEDS, TABLE6_ARMS, factor_path, market_model, rolling_returns  # noqa: E402
from .strategies import (ARMS, EXTENSIONS, OPTIMISERS, SOURCE_ARMS, bayes_stein, moments, mv_c,  # noqa: E402
                         normalise, weights)
from .theory import (STATEMENTS, critical_window, critical_window_cov_only, critical_window_mean_only,  # noqa: E402
                     statement_holds)

RESULTS = CASE / "results"
M = 120
PUBLIC = src.DS
GAMMAS = (2, 3, 5, 10)
TESTS = {("sharpe", "jk"): ("jk_z", "jk_p"), ("ceq", "jk"): ("ceq_z", "ceq_p"),
         ("sharpe", "hac"): ("hac_z_sharpe", "hac_p_sharpe"), ("ceq", "hac"): ("hac_z_ceq", "hac_p_ceq")}


def evaluate(ds, m=M, arms=ARMS, first=None, last=None, expanding=False, boot=True, convention=None) -> dict:
    bt = backtest(ds, m, arms, first, last, convention or mvc_convention()["chosen"], expanding)
    i0 = int(np.searchsorted(ds.dates, bt.dates[0]))
    R, rf = ds.R[i0: i0 + len(bt.dates)], ds.rf[i0: i0 + len(bt.dates)]
    rn = bt.returns["1/N"]
    _, net_n = turnover_and_net(bt.weights["1/N"], R, rf)
    idx = block_indices(len(rn)) if boot else None
    out = {}
    for a in arms:
        r = bt.returns[a]
        turn, net = turnover_and_net(bt.weights[a], R, rf)
        row = {"sharpe": sharpe(r), "ceq": ceq(r), "mean": float(r.mean()), "sd": float(r.std(ddof=1)),
               "ceq_gamma": {g: ceq(r, g) for g in GAMMAS}, "turnover": turn, "return_loss": return_loss(net, net_n)}
        if a != "1/N":
            row["jk_z"], row["jk_p"] = jk_memmel(r, rn)
            row["ceq_z"], row["ceq_p"] = ceq_delta(r, rn)
            row.update({f"hac_{k}": v for k, v in hac_tests(r, rn).items()})
            if boot:
                row.update(bootstrap_diff(r, rn, idx))
        out[a] = row
    return {"eval": [int(bt.dates[0]), int(bt.dates[-1])], "months": len(rn), "arms": out,
            "logs": {"mvc_zero_fallback_to_min_c": bt.log.mvc_zero, "psi2a_nonpositive": bt.log.psi2a_nonpositive,
                     "near_zero_denominator": near_zero_counts(bt.log)}}


def k_counts(by_ds: dict, arms: list[str]) -> dict:
    """K_k: datasets where arm k beats 1/N with p < 0.05 (one-sided); K_max over arms, per metric and test."""
    out = {}
    for (metric, test), (zk, pk) in TESTS.items():
        K = {a: sum(sig_class(r["arms"][a][zk], r["arms"][a][pk]) == "above" for r in by_ds.values()) for a in arms}
        out[f"{metric}_{test}"] = {"K": K, "K_max": max(K.values())}
    return out


def mv_in_sample(ds, m=M) -> dict:
    def stats(mu, S):
        w = normalise(np.linalg.solve(S, mu))
        return {"sharpe": float(mu @ w / np.sqrt(w @ S @ w)), "ceq": float(mu @ w - 0.5 * w @ S @ w)}

    mu, S = moments(ds.R)
    w_all = normalise(np.linalg.solve(S, mu))
    r = ds.R[m:] @ w_all
    return {"all_T": stats(mu, S), "oos_months": stats(*moments(ds.R[m:])),
            "estimate_all_T_evaluate_oos": {"sharpe": sharpe(r), "ceq": ceq(r)}}


@cache
def mvc_convention() -> dict:
    """Baselines, constrained mean-variance: pick A or B from the working paper's in-sample mv-c Sharpe ratios."""
    sr = {}
    for conv in ("A", "B"):
        for window in ("all_T", "oos_months"):
            for name, wp in src.WP_MVC_IN_SAMPLE.items():
                ds = load("V2005", name)
                mu, S = moments(ds.R if window == "all_T" else ds.R[M:])
                w = mv_c(mu, S, conv)
                sr[f"{conv}|{window}|{name}"] = float(mu @ w / np.sqrt(w @ S @ w))
    lands = {c: any(all(abs(sr[f"{c}|{w}|{n}"] - v) <= 0.005 for n, v in src.WP_MVC_IN_SAMPLE.items())
                    for w in ("all_T", "oos_months")) for c in ("A", "B")}
    chosen = [c for c, ok in lands.items() if ok]
    return {"in_sample_sharpe": sr, "lands_within_0.005": lands, "chosen": chosen[0] if len(chosen) == 1 else "A"}


def part_base(_workers: int, convention: str | None = None) -> dict:
    conv = mvc_convention() | ({"forced": convention} if convention else {})
    res = {}
    for name in DATASETS:
        ds = load("V2005", name)
        res[name] = evaluate(ds, convention=convention) | {"mv_in_sample": mv_in_sample(ds), "N": ds.R.shape[1]}
    public = {n: res[n] for n in PUBLIC}
    c5 = []
    for panel, s, e, n, kind, value in STATEMENTS:
        ms = critical_window(s, e, n)
        c5.append({"panel": panel, "S_star": s, "S_ew": e, "N": n, "statement": f"{kind} {value}", "M_star": ms,
                   "holds": statement_holds(kind, value, ms)})
    panels = {p: (s, e) for p, s, e, *_ in STATEMENTS}
    grid = {p: {n: {"both": critical_window(s, e, n), "mean_only": critical_window_mean_only(s, e, n),
                    "cov_only": critical_window_cov_only(s, e, n)} for n in range(10, 101, 10)}
            for p, (s, e) in panels.items()}
    return {"mvc_convention": conv, "releases": release("V2005"), "datasets": res,
            "K": k_counts(public, OPTIMISERS), "K_plus": k_counts(public, OPTIMISERS + EXTENSIONS),
            "C5": c5, "C5_grid": grid}



def _sim_task(args) -> dict:
    seed, n, idio, ms, arms, convention = args
    f = factor_path(seed)
    R, mu, Sigma, *_ = market_model(f, n, seed, idio)
    w_true = normalise(np.linalg.solve(Sigma, mu))
    out = {}
    for m in ms:
        r = rolling_returns(R, m, arms, convention=convention)
        out[m] = {a: sharpe(v) for a, v in r.items()} | {"mv (true)": sharpe(R[m:] @ w_true)}
    return {"seed": seed, "N": n, "idio": idio, "sharpe": out}


def _run_sims(tasks, workers):
    tasks = sorted(tasks, key=lambda t: -t[1])  # largest N first balances the pool
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_sim_task, tasks))


def _sim_means(runs, key=lambda r: (r["N"],)) -> dict:
    """Mean and Monte Carlo standard error over seeds of each arm's Sharpe ratio, per (key..., M)."""
    acc = {}
    for r in runs:
        for m, arms in r["sharpe"].items():
            for a, v in arms.items():
                acc.setdefault((*key(r), m), {}).setdefault(a, []).append(v)
    return {"|".join(map(str, k)): {a: {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v))),
                                        "paths": v} for a, v in arms.items()} for k, arms in acc.items()}


def part_c6(workers: int, arms=tuple(TABLE6_ARMS), convention: str | None = None) -> dict:
    conv = convention or mvc_convention()["chosen"]
    tasks = [(s, n, (0.10, 0.30), (120, 360, 6000), list(arms), conv) for s in SEEDS for n in (10, 25, 50)]
    return {"seeds": SEEDS, "T": 24_000, "convention": conv, "cells": _sim_means(_run_sims(tasks, workers))}



def part_c7(_workers: int) -> dict:
    out = {"releases": {"V2024": release("V2024"), "live": release("live")}}
    for label, vint, end, first_date in [("a_1973_2024", "V2024", 202412, None), ("b_2005_2024", "V2024", 202412, 200501),
                                         ("live_1973", "live", 209912, None)]:
        res, res_b = {}, {}
        for name in DATASETS:
            ds = load(vint, name, 196307, end)
            first = None if first_date is None else int(np.searchsorted(ds.dates, first_date))
            res[name] = evaluate(ds, first=first)
            b = evaluate(ds, arms=["1/N", "mv-c", "bs-c"], first=first, boot=False, convention="B")
            res_b[name] = {"arms": res[name]["arms"] | {a: b["arms"][a] for a in ("mv-c", "bs-c")}}
        public = {n: res[n] for n in PUBLIC}
        out[label] = {"datasets": res, "K": k_counts(public, OPTIMISERS),
                      "K_plus": k_counts(public, OPTIMISERS + EXTENSIONS),
                      "K_convention_B": k_counts({n: res_b[n] for n in PUBLIC}, OPTIMISERS),
                      "mvc_bsc_convention_B": {n: {a: res_b[n]["arms"][a] for a in ("mv-c", "bs-c")} for n in PUBLIC}}
    out["verified_base"] = verified_base(out["a_1973_2024"]["datasets"])
    return out


def verified_base(res: dict, baselines=("min-c", "lw-min")) -> dict:
    """Plan rule: from C7a with HAC p-values (Sharpe ratio) against the baselines (the plan's: min-c and lw-min)."""
    beats_1n, loses_to = {}, {}
    for name in PUBLIC:
        cls = {a: sig_class(res[name]["arms"][a]["hac_z_sharpe"], res[name]["arms"][a]["hac_p_sharpe"])
               for a in baselines}
        beats_1n[name] = all(c == "below" for c in cls.values())
        loses_to[name] = [a for a, c in cls.items() if c == "above"]
    either_wins = max(sum(a in loses_to[n] for n in PUBLIC) for a in baselines)
    if either_wins >= 2:
        score = 0
    elif sum(beats_1n.values()) >= 2 and not any(loses_to.values()):
        score = 2
    else:
        score = 1
    return {"BASE": score, "1/N_beats_both": beats_1n, "baselines_beating_1/N": loses_to}



def part_abl1(_workers: int) -> dict:
    arms = ["1/N", "mv", "bs", "mv-min", "min"]
    out = {}
    for name in PUBLIC:
        ds = load("V2005", name)
        rows = {str(m): evaluate(ds, m, arms, boot=False) for m in (60, 120, 240, 360)}
        rows["expanding"] = evaluate(ds, M, arms, expanding=True, boot=False)
        s_star = mv_in_sample(ds)["all_T"]["sharpe"]
        s_ew = sharpe(ds.R.mean(1))
        n = ds.R.shape[1]
        out[name] = {"windows": rows, "calibration": {
            "S_star": s_star, "S_ew": s_ew, "N": n, "M_star": critical_window(s_star, s_ew, n),
            "M_star_mean_only": critical_window_mean_only(s_star, s_ew, n),
            "M_star_cov_only": critical_window_cov_only(s_star, s_ew, n)}}
    return out


def part_abl2(_workers: int) -> dict:
    arms = ["1/N", "vt", "lw-min", "min-c", "min"]
    out = {}
    for name in PUBLIC:
        ds = load("V2005", name)
        res = evaluate(ds, M, arms, boot=False)
        R = ds.R[M:]
        S_eval = moments(R)[1]
        w = np.linalg.solve(S_eval, np.ones(R.shape[1]))
        r = R @ (w / w.sum())
        z, p = jk_memmel(r, res_returns_1n(ds))
        res["arms"]["min oracle (look-ahead)"] = {"sharpe": sharpe(r), "ceq": ceq(r), "sd": float(r.std(ddof=1)),
                                                  "jk_z": z, "jk_p": p}
        out[name] = res
    return out


def res_returns_1n(ds) -> np.ndarray:
    return ds.R[M:].mean(1)


def part_abl3(_workers: int) -> dict:
    out = {}
    for name in PUBLIC:
        ds = load("V2005", name)
        T, n = ds.R.shape
        rets = {a: np.zeros(T - M) for a in ("mv", "bs", "mv-min")}
        tbill = 0
        negative = {a: 0 for a in rets}
        for s in range(M, T):
            mu, S = moments(ds.R[s - M: s])
            x = weights(mu, S, M, ["mv", "bs", "mv-min"], raw=True)
            mu_ew = mu.mean()
            if mu_ew <= 0:
                tbill += 1
                continue
            mu_k = {"mv": mu, "bs": bayes_stein(mu, S, M)[0], "mv-min": mu}
            for a in rets:
                den = x[a] @ mu_k[a]
                negative[a] += den <= 0
                rets[a][s - M] = (mu_ew / den * x[a]) @ ds.R[s]
        base = evaluate(ds, M, ["1/N", "mv", "bs", "mv-min"], boot=False)
        rn = res_returns_1n(ds)
        sr_n = base["arms"]["1/N"]["sharpe"]
        rows = {}
        for a, r in rets.items():
            z, p = jk_memmel(r, rn)
            zc, pc = ceq_delta(r, rn)
            sr_norm = base["arms"][a]["sharpe"]
            rows[a] = {"sharpe_target": sharpe(r), "ceq_target": ceq(r), "jk_z": z, "jk_p": p, "ceq_z": zc, "ceq_p": pc,
                       "sharpe_normalised": sr_norm, "ceq_normalised": base["arms"][a]["ceq"],
                       "gap_closed": (sharpe(r) - sr_norm) / (sr_n - sr_norm), "nonpositive_denominator": negative[a]}
        out[name] = {"1/N_sharpe": sr_n, "1/N_ceq": base["arms"]["1/N"]["ceq"], "tbill_months": tbill, "arms": rows,
                     "near_zero_denominator_normalised": base["logs"]["near_zero_denominator"]}
    return out


def part_abl4(workers: int) -> dict:
    conv = mvc_convention()["chosen"]
    tasks = [(s, n, v, (120, 360), TABLE6_ARMS, conv) for s in SEEDS for n in (10, 25) for v in (0.20, 0.75)]
    sims = _sim_means(_run_sims(tasks, workers), key=lambda r: (r["N"], r["idio"]))
    ds = load("V2024", "Ind48", 196907, 202412)
    res = evaluate(ds, boot=False)
    return {"simulation": sims, "Ind48": res, "Ind48_K": k_counts({"Ind48": res}, OPTIMISERS + EXTENSIONS)}


def part_abl5(_workers: int) -> dict:
    variants = [("V2005", "V2005", 200411), ("V2005-alt industries", "V2005-alt", 200411),
                ("V2005 to 2004-12", "V2005", 200412), ("V2024", "V2024", 200411), ("live", "live", 200411)]
    out = {}
    for label, vint, end in variants:
        res = {name: evaluate(load(vint, name, 196307, end), boot=False) for name in PUBLIC}
        out[label] = {"datasets": {n: {a: {k: r["arms"][a][k] for k in ("sharpe", "ceq")} for a in r["arms"]}
                                   for n, r in res.items()},
                      "K": k_counts(res, OPTIMISERS), "K_plus": k_counts(res, OPTIMISERS + EXTENSIONS)}
    for label in out:
        out[label]["spearman_vs_V2005"] = {
            n: float(spearmanr([out["V2005"]["datasets"][n][a]["sharpe"] for a in ARMS],
                               [out[label]["datasets"][n][a]["sharpe"] for a in ARMS])[0]) for n in PUBLIC}
    return out


PARTS = {"base": part_base, "base_B": lambda w: part_base(w, "B"), "c6": part_c6,
         "c6_B": lambda w: part_c6(w, ("1/N", "mv-c", "bs-c"), "B"), "c7": part_c7, "abl1": part_abl1,
         "abl2": part_abl2, "abl3": part_abl3, "abl4": part_abl4, "abl5": part_abl5}



def _cells(base, table, arms, key):
    return [(a, name, *table[a][j], base["datasets"][name]["arms"][a][key]) for a in arms
            for j, name in enumerate(PUBLIC)]


def _count(rows, ok) -> tuple[int, list]:
    hits = [r for r in rows if ok(r)]
    return len(hits), [f"{r[0]} {r[1]}: {r[4]:.4f} vs {r[2]}" for r in rows if not ok(r)]


def _pub_class(table, a, j) -> str:
    pub, p = table[a][j]
    if p is None or p > 0.05:  # the source counts a printed 0.05 as significant (Table 4, bs-c on FF-1-factor)
        return "neither"
    return "above" if pub > table["1/N"][j][0] else "below"


def targets(parts: dict, base_key: str = "base", c7_key: str = "K") -> dict:
    """Targets table; base_key="base_B", c7_key="K_convention_B" gives the mv-c convention B sensitivity."""
    rows = []
    base = parts.get(base_key)
    if base_key == "base_B" and "c6" in parts:
        parts = parts | {"c6": {"cells": {k: v | parts.get("c6_B", {"cells": {}})["cells"].get(k, {})
                                          for k, v in parts["c6"]["cells"].items()}}}

    def add(claim, metric, reproduced, tolerance, match, misses=None):
        rows.append({"claim": claim, "metric": metric, "reproduced": reproduced, "tolerance": tolerance,
                     "match": match, "misses": misses or []})

    if base:
        for claim, table, key in (("C1", src.TABLE3, "sharpe"), ("C2", src.TABLE4, "ceq")):
            a_rows = _cells(base, table, ["1/N"], key)
            vw = _cells(base, table, ["vw"], key)[0]
            a_rows.append(vw)
            tol_a = 0.010 if key == "sharpe" else 0.0005
            hit, miss = _count(a_rows, lambda r: abs(r[4] - r[2]) <= tol_a)
            add(f"{claim}a", f"{key}: 1/N and vw (5 cells)", f"{hit} of 5 within {tol_a}", f"at least 4 of 5",
                hit >= 4, miss)
            for sub, arms, tol, need in (("b", ["min", "min-c", "g-min-c", "ew-min"], (0.020, 0.0010), 13),
                                         ("c", ["mv-c", "bs-c"], (0.030, 0.0015), 7)):
                t = tol[0] if key == "sharpe" else tol[1]
                cs = _cells(base, table, arms, key)
                hit, miss = _count(cs, lambda r: abs(r[4] - r[2]) <= t)
                add(f"{claim}{sub}", f"{key}: {', '.join(arms)} ({len(cs)} cells)", f"{hit} of {len(cs)} within {t}",
                    f"at least {need} of {len(cs)}", hit >= need, miss)
            cs = _cells(base, table, ["mv", "bs", "mv-min"], key)
            if key == "sharpe":
                hit, miss = _count(cs, lambda r: abs(r[4] - r[2]) <= 0.080)
                tol_d = "within 0.080"
            else:
                def ok(r):
                    if abs(r[2]) >= 0.01:
                        return np.sign(r[4]) == np.sign(r[2]) and 0.1 <= r[4] / r[2] <= 10
                    return abs(r[4] - r[2]) <= 0.003
                hit, miss = _count(cs, ok)
                tol_d = "same sign and factor 10 (|pub| >= 0.01), else within 0.003"
            add(f"{claim}d", f"{key}: mv, bs, mv-min (12 cells)", f"{hit} of 12 {tol_d}", "at least 10 of 12",
                hit >= 10, miss)
            zk, pk = TESTS[(key, "jk")]
            same, miss = 0, []
            for a in SOURCE_ARMS:
                for j, name in enumerate(PUBLIC):
                    r = base["datasets"][name]["arms"][a]
                    mine, theirs = sig_class(r[zk], r[pk]), _pub_class(table, a, j)
                    same += mine == theirs
                    if mine != theirs:
                        miss.append(f"{a} {name}: {mine} (p = {r[pk]:.3f}) vs {theirs} (p = {table[a][j][1]})")
            add(f"{claim}e", f"{key} significance class (40 cells)", f"{same} of 40 same class", "at least 32 of 40",
                same >= 32, miss)

        t1n = [base["datasets"][n]["arms"]["1/N"]["turnover"] for n in PUBLIC]
        hit = sum(abs(t / p - 1) <= 0.10 for t, p in zip(t1n, src.TABLE5["1/N"]))
        add("C3a", "1/N turnover (4 cells)", f"{hit} of 4 within 10 %: " + ", ".join(f"{t:.4f}" for t in t1n),
            "all 4", hit == 4)
        for sub, arms, ok, need, tol in (("b", ["min", "min-c", "g-min-c", "ew-min", "mv-c", "bs-c"],
                                          lambda q: abs(q - 1) <= 0.25, 20, "within 25 %"),
                                         ("c", ["mv", "bs", "mv-min"], lambda q: 0.1 <= q <= 10, 10, "factor 10")):
            hit, miss = 0, []
            for a in arms:
                for j, n in enumerate(PUBLIC):
                    rel = base["datasets"][n]["arms"][a]["turnover"] / t1n[j]
                    if ok(rel / src.TABLE5[a][j]):
                        hit += 1
                    else:
                        miss.append(f"{a} {n}: {rel:.2f} vs {src.TABLE5[a][j]}")
            add(f"C3{sub}", f"turnover relative to 1/N: {', '.join(arms)}", f"{hit} of {4 * len(arms)} {tol}",
                f"at least {need} of {4 * len(arms)}", hit >= need, miss)
        more = sum(base["datasets"][n]["arms"][a]["turnover"] > t1n[j] for a in OPTIMISERS
                   for j, n in enumerate(PUBLIC))
        add("C3d", "every optimising arm trades more than 1/N (36 cells)", f"{more} of 36", "all 36", more == 36)

        K = base["K"]
        ks, kc = K["sharpe_jk"]["K_max"], K["ceq_jk"]["K_max"]
        add("C4", "K_max, Sharpe; CEQ (paper arms, four datasets)", f"{ks}; {kc}",
            "holds when both at most 1; contradicted when either at least 2",
            "holds" if max(ks, kc) <= 1 else "contradicted")
        n_ok = sum(s["holds"] for s in base["C5"])
        add("C5", "critical windows M* (13 statements)", f"{n_ok} of 13 hold", "all 13", n_ok == 13,
            [f"{s['panel']} N={s['N']}: {s['M_star']} vs {s['statement']}" for s in base["C5"] if not s["holds"]])

    if "c6" in parts:
        cells = parts["c6"]["cells"]
        hit, miss, beats = 0, [], set()
        for j, (n, m) in enumerate(src.SETTINGS):
            c = cells[f"{n}|{m}"]
            for a, pub in src.TABLE6.items():
                got = c[a]["mean"]
                if abs(got - pub[j]) <= 0.020:
                    hit += 1
                else:
                    miss.append(f"{a} ({n}, {m}): {got:.4f} vs {pub[j]}")
                if a not in ("1/N", "mv (true)") and got > c["1/N"]["mean"]:
                    beats.add((a, n, m))
        add("C6a", "Table 6 Sharpe ratios, 5-path mean (99 cells)", f"{hit} of 99 within 0.020", "at least 80 of 99",
            hit >= 80, miss)
        want = {("mv", 10, 6000), ("bs", 10, 6000), ("mv-min", 10, 6000)}
        add("C6b", "cells where an arm beats 1/N", "; ".join(f"{a} ({n}, {m})" for a, n, m in sorted(beats)) or "none",
            "identical set: mv, bs, mv-min at (10, 6000)", beats == want)

    if "c7" in parts:
        for label, claim in (("a_1973_2024", "C7a"), ("b_2005_2024", "C7b")):
            K = parts["c7"][label][c7_key]
            ks, kc = K["sharpe_jk"]["K_max"], K["ceq_jk"]["K_max"]
            add(claim, f"K_max, V2024, {label}", f"{ks}; {kc}", "at most 1 for both metrics", max(ks, kc) <= 1)
    plus = []
    if base and base_key == "base":
        plus.append(f"C4+ {base['K_plus']['sharpe_jk']['K_max']}; {base['K_plus']['ceq_jk']['K_max']}")
    if "c7" in parts and base_key == "base":
        for label in ("a_1973_2024", "b_2005_2024"):
            K = parts["c7"][label]["K_plus"]
            plus.append(f"C7+ {label} {K['sharpe_jk']['K_max']}; {K['ceq_jk']['K_max']}")
    if plus:
        add("C4+, C7+", "K_max with lw-min and vt added", " | ".join(plus), "same rule, reported", "reported")
    return {"rows": rows, "verdict": verdict(rows)}


def verdict(rows) -> str:
    by = {r["claim"]: r["match"] for r in rows}
    if not all(k in by for k in ("C1a", "C4", "C5", "C6a", "C6b")):
        return "incomplete"
    core = [v for k, v in by.items() if k[:2] in ("C1", "C2", "C3", "C5", "C6")]
    if by["C4"] == "contradicted" or sum(core) < len(core) / 2:
        return "not-reproduced"
    return "reproduced" if all(core) else "partly-reproduced"



def write_tables(parts: dict) -> None:
    base = parts.get("base")
    if base:
        for fname, table, key in (("table3_sharpe.csv", src.TABLE3, "sharpe"), ("table4_ceq.csv", src.TABLE4, "ceq")):
            with open(RESULTS / fname, "w", newline="") as f:
                w = csv.writer(f)
                zk, pk = TESTS[(key, "jk")]
                w.writerow(["arm", "dataset", "published", "published_p", "reproduced", "reproduced_p",
                            "hac_p", "boot90_lo", "boot90_hi"])
                for a in table:
                    for j, n in enumerate(PUBLIC):
                        d = base["datasets"][n]
                        if a == "mv in sample":
                            got, p, hp, lo, hi = d["mv_in_sample"]["all_T"][key], "", "", "", ""
                        else:
                            r = d["arms"][a]
                            got = r[key]
                            p, hp = r.get(pk, ""), r.get(f"hac_p_{key}", "")
                            lo, hi = r.get(f"{key}_90", ["", ""])
                        w.writerow([a, n, table[a][j][0], table[a][j][1] or "", got, p, hp, lo, hi])
        with open(RESULTS / "table5_turnover.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arm", "dataset", "published_relative", "reproduced_relative", "reproduced_absolute",
                        "return_loss_50bp"])
            for a in src.TABLE5:
                for j, n in enumerate(PUBLIC):
                    r = base["datasets"][n]["arms"]
                    rel = r[a]["turnover"] / (1 if a == "1/N" else r["1/N"]["turnover"])
                    w.writerow([a, n, src.TABLE5[a][j], rel, r[a]["turnover"], r[a]["return_loss"]])
    if "c6" in parts:
        with open(RESULTS / "table6_simulated.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arm", "N", "M", "published", "mean_5_paths", "mc_se"])
            for a in src.TABLE6:
                for j, (n, m) in enumerate(src.SETTINGS):
                    c = parts["c6"]["cells"][f"{n}|{m}"][a]
                    w.writerow([a, n, m, src.TABLE6[a][j], c["mean"], c["se"]])


def figures(parts: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "base" in parts:
        arms = ["1/N"] + SOURCE_ARMS + EXTENSIONS
        fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=False)
        for ax, n in zip(axes, PUBLIC):
            d = parts["base"]["datasets"][n]["arms"]
            got = [d[a]["sharpe"] for a in arms]
            pub = [src.TABLE3[a][PUBLIC.index(n)][0] if a in src.TABLE3 else np.nan for a in arms]
            x = np.arange(len(arms))
            ax.bar(x - 0.2, pub, 0.4, label="RFS Table 3", color="#999999")
            ax.bar(x + 0.2, got, 0.4, label="reproduced (V2005)", color="#1f5fa8")
            ax.axhline(d["1/N"]["sharpe"], color="k", lw=0.8)
            ax.set_xticks(x, arms, rotation=70, fontsize=8)
            ax.set_title(n)
        axes[0].set_ylabel("monthly Sharpe ratio, 1973-07 to 2004-11")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(RESULTS / "fig_sharpe.png", dpi=110)
        plt.close(fig)
    if "abl1" in parts:
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
        for ax, n in zip(axes, PUBLIC):
            rows = parts["abl1"][n]["windows"]
            ms = ["60", "120", "240", "360"]
            for a in ("mv", "bs", "mv-min", "min"):
                ax.plot([int(m) for m in ms], [rows[m]["arms"][a]["sharpe"] - rows[m]["arms"]["1/N"]["sharpe"]
                                               for m in ms], marker="o", label=a)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(n)
            ax.set_xlabel("estimation window M (months)")
        axes[0].set_ylabel("Sharpe ratio minus 1/N's")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(RESULTS / "fig_windows.png", dpi=110)
        plt.close(fig)


def _plain(o):
    """JSON-ready copy with floats rounded to 6 significant digits (keeps results/ small)."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_plain(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(f"{o:.6g}")
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", action="append", choices=list(PARTS),
                    help="repeatable; default: base, base_B, c6, c6_B, c7 (the claims and the mv-c convention B rows)")
    ap.add_argument("--ablations", action="store_true", help="run ablations 1-5")
    ap.add_argument("--workers", type=int, default=6, help="processes for the simulations")
    args = ap.parse_args()
    parts = args.part or (["abl1", "abl2", "abl3", "abl4", "abl5"] if args.ablations
                          else ["base", "base_B", "c6", "c6_B", "c7"])
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "metrics.json"
    loaded = json.loads(path.read_text())["parts"] if path.exists() else {}
    for p in parts:
        t0 = time.perf_counter()
        print(f"part {p} ...", flush=True)
        out = PARTS[p](args.workers)
        out["wall_seconds"] = round(time.perf_counter() - t0, 1)
        loaded[p] = _plain(out)
        print(f"part {p}: {out['wall_seconds']} s", flush=True)

    tg = targets(loaded)
    if "base_B" in loaded:
        tg["convention_B_sensitivity"] = targets(loaded, "base_B", "K_convention_B")
    (RESULTS / "targets.json").write_text(json.dumps(_plain(tg), indent=1))
    meta = {"hardware": {"machine": platform.machine(), "processor": platform.processor(),
                         "cores": os.cpu_count(), "system": platform.platform()},
            "python": platform.python_version(), "workers": args.workers,
            "wall_seconds": {k: v.get("wall_seconds") for k, v in loaded.items()}}
    path.write_text(json.dumps(meta | {"parts": loaded}, indent=1))
    write_tables(loaded)
    figures(loaded)
    for r in tg["rows"]:
        print(f"{r['claim']:8s} {str(r['match']):13s} {r['reproduced']}")
    print("verdict:", tg["verdict"])


if __name__ == "__main__":
    main()
