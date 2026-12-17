"""Scoring of the main comparison: claims C1 to C6, the verified-scorecard diagnostics, tables and figures."""

import csv
import json
import math
import statistics

import numpy as np

from . import search
from .score import dominance, log_ratio, reading, richardson, slope

C2_TARGETS = {"p1d": ("P1", {64: 1.6e-4, 4096: 3.6e-8}), "p2d": ("P1", {100: 1.5e-3, 1000: 1.5e-5}),
              "ac": ("IE", {32: 0.118, 128: 0.018, 512: 0.0085, 2048: 0.0077})}
C3_BANDS = {"p1d": (2e-7, 2e-5), "p2d": (4.7e-4, 4.7e-2)}
C5_BANDS = {"p1d": (2.75, 4.75), "p2d": (1.45, 3.45), "ac": (3.70, 5.70)}
C4_PAIRS = (("P2", "p1d"), ("P2", "p2d"), ("P2", "ac"), ("P0", "p1d"), ("P0", "p2d"))
LADDERS = (("p1d", "P1", 2), ("p1d", "P2", 3), ("p2d", "P1", 2), ("p2d", "P2", 3), ("ac", "BDF2", 2))


def fem_of(fem, p, f1_only=False):
    rows = [r for r in fem if r["problem"] == p]
    if f1_only:
        rows = [r for r in rows if "F1" in r["arm"]]
    return np.array([r["e"] for r in rows]), np.array([r["t"] for r in rows])


def states_of(runs, p):
    return [dict(s, run=i) for i, r in enumerate(runs) if r["config"]["problem"] == p for s in r["states"]]


def end_error(run):
    return run["states"][-1]["e"]


def best_error(run):
    return min((s["e"] for s in run["states"] if math.isfinite(s["e"])), default=math.inf)


def finite(x):
    return x if (x is None or math.isfinite(x)) else ("-inf" if x < 0 else "inf")


def c1(fem, p):
    rows = sorted((r for r in fem if r["problem"] == p and r["element"] == "P1" and "F1" in r["arm"]),
                  key=lambda r: r["n"])
    s, ci = slope([1 / r["n"] for r in rows], [r["e"] for r in rows])
    return {"slope": s, "ci95": ci, "meshes": [r["n"] for r in rows], "tolerance": [1.9, 2.1], "match": 1.9 <= s <= 2.1}


def c2(fem, p):
    el, targets = C2_TARGETS[p]
    got = {r["n"]: r["e"] for r in fem if r["problem"] == p and r["element"] == el and r["n"] in targets}
    ratios = {n: got[n] / targets[n] for n in got}
    ok = len(got) == len(targets) and all(0.5 <= v <= 2 for v in ratios.values())
    return {"e": got, "source": targets, "ratio": ratios, "match": ok}


def per_arch(p0, p):
    archs = {}
    for r in p0:
        if r["config"]["problem"] == p:
            archs.setdefault(r["arch"], []).append(r)
    return archs


def c3(p0, p):
    archs = per_arch(p0, p)
    means = {a: statistics.fmean(end_error(r) for r in rs) for a, rs in archs.items()}
    best = min(means, key=means.get)
    lo, hi = C3_BANDS[p]
    single = min((end_error(r), r["arch"], r["seed"]) for rs in archs.values() for r in rs)
    return {"per_arch_mean_e": means, "best_arch": best, "value": means[best], "tolerance": [lo, hi],
            "match": lo <= means[best] <= hi, "best_single_run": {"e": single[0], "arch": single[1], "seed": single[2]}}


def c4_pair(states, fem, p):
    fe, ft = fem_of(fem, p)
    L, arg = dominance(states, fe, ft)
    vals = [log_ratio(s["t"], s["e"], fe, ft) for s in states if math.isfinite(s["e"])]
    fin = [v for v in vals if math.isfinite(v)]
    return {"L": finite(L), "reading": reading(L), "argmin_state": arg, "states": len(vals),
            "undominated_states": sum(v < 0 for v in vals),
            "log10D_min_median_max": [min(fin), statistics.median(fin), max(fin)] if fin else None}


def c5(p0_runs_by_arch, fem, p):
    fe, ft = fem_of(fem, p, f1_only=True)
    per = {}
    for a, rs in p0_runs_by_arch.items():
        tbar = statistics.fmean(r["t_total"] for r in rs)
        ebar = statistics.fmean(end_error(r) for r in rs)
        per[a] = {"t_mean": tbar, "e_mean": ebar, "L": finite(log_ratio(tbar, ebar, fe, ft))}
    L = min((v["L"] if isinstance(v["L"], float) else -math.inf) for v in per.values())
    lo, hi = C5_BANDS[p]
    return {"per_arch": per, "value": finite(L), "tolerance": [lo, hi], "match": lo <= L <= hi}


def c6(fem, p0):
    fe = [r["t_eval"] for r in fem if r["problem"] == "p2d" and r["arm"] == "F1"]
    pe = [r["eval_time"] for r in p0 if r["config"]["problem"] == "p2d"]
    v = math.log10(statistics.median(fe) / statistics.median(pe))
    return {"fem_eval_median_s": statistics.median(fe), "pinn_eval_median_s": statistics.median(pe), "value": v,
            "tolerance": [1.6, 3.6], "match": 1.6 <= v <= 3.6}


def richardson_table(fem):
    out = {}
    for p, el, order in LADDERS:
        rows = {r["n"]: r for r in fem if r["problem"] == p and r["element"] == el}
        pairs = []
        for n in sorted(rows):
            if 2 * n in rows:
                a, b = rows[n], rows[2 * n]
                est = richardson(a["values"], b["values"], order, ac=p == "ac")
                ratio = a["e"] / b["e"]
                pairs.append({"n": n, "e": a["e"], "estimate": est, "effectivity": est / a["e"], "ratio": ratio,
                              "asymptotic": abs(ratio / 2**order - 1) <= 0.1})
        out[f"{p} {el}"] = pairs
    return out


def unc_score(table):
    by_problem = {p: [q for k, v in table.items() if k.startswith(p) for q in v if q["asymptotic"]] for p in search.PROBLEMS}
    if not all(by_problem.values()):
        return 1, "a problem has no pair in the asymptotic range"
    ok = all(0.8 <= q["effectivity"] <= 1.25 for v in by_problem.values() for q in v)
    return (2 if ok else 1), "effectivities of every asymptotic pair " + ("inside" if ok else "outside") + " [0.8, 1.25]"


def theory(fem):
    rows = sorted((r for r in fem if r["problem"] == "ac" and r["element"] == "BDF2" and 256 <= r["n"] <= 4096),
                  key=lambda r: r["n"])
    s, ci = slope([1 / r["n"] for r in rows], [r["e"] for r in rows])
    p2 = {}
    for p in ("p1d", "p2d"):
        rr = sorted((r for r in fem if r["problem"] == p and r["element"] == "P2"), key=lambda r: r["n"])
        p2[p] = {"slope_all": slope([1 / r["n"] for r in rr], [r["e"] for r in rr])[0],
                 "successive_orders": [math.log2(a["e"] / b["e"]) for a, b in zip(rr, rr[1:])]}
    return {"ac_bdf2_slope_256_4096": s, "ci95": ci, "ac_match": 1.8 <= s <= 2.2, "p2_elements": p2}


def config_summary(runs, p):
    groups = {}
    for r in runs:
        if r["config"]["problem"] == p:
            groups.setdefault(r["cfg_id"], []).append(r)
    return groups


def stage2_rank(stage2, p):
    """Stage-2 configurations by the median over seeds of the best checkpoint error (the strongest first)."""
    groups = config_summary(stage2, p)
    return sorted(groups, key=lambda c: statistics.median(best_error(r) for r in groups[c])), groups


def practitioner(stage2, fem, p):
    groups = config_summary(stage2, p)
    pick = min(groups, key=lambda c: statistics.fmean(r["final_loss"] for r in groups[c]))
    pair = c4_pair(states_of(groups[pick], p), fem, p)
    return {"cfg_id": pick, "knobs": groups[pick][0]["knobs"], "L": pair["L"], "reading": pair["reading"]}


def verified_base(c4, extra):
    """BASE from the smallest L over P2 and the A3 and A5 arms per problem: 2, 1 or 0 (plan, Diagnostics)."""
    readings = []
    for p in search.PROBLEMS:
        Ls = [c4[f"P2 {p}"]["L"]] + [v for k, v in extra.items() if k.endswith(p)]
        Ls = [(-math.inf if x == "-inf" else x) for x in Ls]
        readings.append(reading(min(Ls)))
    if "contradicted" in readings:
        return 0
    return 1 if "tie zone" in readings else 2


def verdict(claims, c4):
    levels = ["C1a", "C1b", "C2a", "C2b", "C2c", "C3a", "C3b", "C5a", "C5b"]
    reads = [v["reading"] for v in c4.values()]
    if "contradicted" in reads:
        return "not-reproduced"
    if all(claims[k]["match"] for k in levels) and all(r == "dominated" for r in reads):
        return "reproduced"
    return "partly-reproduced"


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(x):
    return float(f"{x:.6g}") if isinstance(x, float) and math.isfinite(x) else x


def tables(fem, p0, stage1, stage2):
    fem_rows = [{"problem": r["problem"], "arm": r["arm"], "element": r["element"], "n": r["n"], "dt": r.get("dt"),
                 "unknowns": r["unknowns"], "e": fmt(r["e"]), "e_vs_source_ref": fmt(r.get("e_src")),
                 "l2_quadrature": fmt(r.get("l2")), "t_median": fmt(r["t"]), "t_min": fmt(min(r["times"])),
                 "t_max": fmt(max(r["times"])), "repeats": len(r["times"]), "t_eval": fmt(r["t_eval"]),
                 "amg_fallbacks": r.get("solver_fallbacks", 0)}
                for r in sorted(fem, key=lambda r: (r["problem"], r["element"], r["n"]))]
    runs, states = [], []
    for stage, rs in (("P0", p0), ("P2 stage 1", stage1), ("P2 stage 2", stage2)):
        for r in rs:
            rid = f"{stage}|{r['config']['problem']}|{r.get('arch', r.get('cfg_id'))}|{r['seed']}"
            fe, ft = fem_of(fem, r["config"]["problem"])
            runs.append({"run": rid, "arm": r["arm"], "problem": r["config"]["problem"], "stage": stage,
                         "config": r.get("arch") or json.dumps(r["knobs"]), "seed": r["seed"],
                         "n_params": r["n_params"], "t_adam": fmt(r["t_adam"]), "t_total": fmt(r["t_total"]),
                         "adam_steps": r.get("adam_steps"), "qn_iterations": r["qn_iterations"],
                         "stop_reason": r["stop_reason"], "capped": r["capped"], "final_loss": fmt(r["final_loss"]),
                         "e_end": fmt(end_error(r)), "e_best": fmt(best_error(r)),
                         "L_run": finite(dominance(r["states"], fe, ft)[0])})
            for s in r["states"]:
                states.append({"run": rid, "t": fmt(s["t"]), "e": fmt(s["e"]), "e_vs_source_ref": fmt(s["e_src"]),
                               "phase": s["phase"], "iteration": s["it"],
                               "log10_D": fmt(finite(log_ratio(s["t"], s["e"], fe, ft))) if math.isfinite(s["e"])
                               else None})
    return fem_rows, runs, states


def figures(paths, fem, p0, stage1, stage2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"p1d": "P-1D", "p2d": "P-2D", "ac": "Allen-Cahn"}
    for p in search.PROBLEMS:
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        rows = [r for r in fem if r["problem"] == p]
        for el, mk in (("P1", "s"), ("P2", "^"), ("IE", "s"), ("BDF2", "o")):
            rr = [r for r in rows if r["element"] == el]
            if rr:
                ax.scatter([r["t"] for r in rr], [r["e"] for r in rr], marker=mk, s=28, label=f"FEM {el}",
                           zorder=3)
        order = sorted(rows, key=lambda r: r["e"])
        ts = np.minimum.accumulate([r["t"] for r in order])
        ax.step(ts, [r["e"] for r in order], where="pre", color="k", lw=1, label="FEM frontier $T_F(e)$")
        for runs, lab, c, m in ((p0, "P0 states", "0.5", "x"), (stage1, "P2 stage 1", "tab:orange", "."),
                                (stage2, "P2 stage 2", "tab:red", ".")):
            st = states_of(runs, p)
            if st:
                ax.scatter([s["t"] for s in st], [s["e"] for s in st], marker=m, s=10, c=c, alpha=0.6, label=lab)
        ax.set(xscale="log", yscale="log", xlabel="wall-clock solve time on one core (s)",
               ylabel="relative error at the evaluation points", title=names[p])
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(paths.results / f"fig_{p}.png", dpi=110)
        plt.close(fig)


def score_all(paths, env):
    fem, p0 = paths.load("fem", []), paths.load("p0", [])
    stage1, stage2 = paths.load("stage1", []), paths.load("stage2", [])
    abl = paths.load("ablations", {})
    claims = {"C1a": c1(fem, "p1d"), "C1b": c1(fem, "p2d"), "C2a": c2(fem, "p1d"), "C2b": c2(fem, "p2d"),
              "C2c": c2(fem, "ac"), "C3a": c3(p0, "p1d"), "C3b": c3(p0, "p2d"),
              "C5a": c5(per_arch(p0, "p1d"), fem, "p1d"), "C5b": c5(per_arch(p0, "p2d"), fem, "p2d"),
              "C6": c6(fem, p0)}
    if "A11" in abl:
        claims["C5c"] = c5({"[20, 20, 20]": abl["A11"]["runs"]}, fem, "ac")
    c4 = {}
    for arm, p in C4_PAIRS:
        st = states_of(stage1 + stage2 if arm == "P2" else p0, p)
        c4[f"{arm} {p}"] = c4_pair(st, fem, p)
    rich = richardson_table(fem)
    unc, unc_why = unc_score(rich)
    th = theory(fem)
    extra = {k: v for k, v in abl.get("base_arms", {}).items()}
    search_info = {}
    for p in search.PROBLEMS:
        ranked, groups = stage2_rank(stage2, p)
        s1 = sorted((r for r in stage1 if r["config"]["problem"] == p), key=best_error)
        search_info[p] = {
            "stage1": [{"cfg_id": r["cfg_id"], "knobs": r["knobs"], "best_e": best_error(r), "t_total": r["t_total"],
                        "stop": r["stop_reason"], "n_params": r["n_params"]} for r in s1],
            "stage2_ranked": [{"cfg_id": c, "knobs": groups[c][0]["knobs"],
                               "best_e_by_seed": [best_error(r) for r in groups[c]],
                               "end_e_by_seed": [end_error(r) for r in groups[c]],
                               "final_loss_by_seed": [r["final_loss"] for r in groups[c]]} for c in ranked],
            "practitioner_pick": practitioner(stage2, fem, p)}
    base = verified_base(c4, extra)
    v = verdict(claims, c4)
    th_score = 2 if (claims["C1a"]["match"] and claims["C1b"]["match"] and th["ac_match"]) else 1
    out = {"env": env, "reference": paths.load("ref"), "claims": claims, "C4": c4, "verdict": v,
           "diagnostics": {"THEORY": th_score, "theory": th, "UNC": unc, "UNC_reason": unc_why, "richardson": rich,
                           "BASE": base, "BASE_arms": ["P2"] + sorted(extra), "COST_main_wall_s":
                           env["wall_seconds"].get("base total")},
           "search": search_info}
    paths.results.mkdir(exist_ok=True)
    (paths.results / "metrics.json").write_text(json.dumps(out, indent=1, default=_json_default))
    fem_rows, run_rows, state_rows = tables(fem, p0, stage1, stage2)
    write_csv(paths.results / "fem_runs.csv", fem_rows)
    write_csv(paths.results / "pinn_runs.csv", run_rows)
    write_csv(paths.results / "pinn_states.csv", state_rows)
    (paths.results / "env.json").write_text(json.dumps(env, indent=1))
    figures(paths, fem, p0, stage1, stage2)
    print(json.dumps({k: {kk: vv for kk, vv in (v.items() if isinstance(v, dict) else [])
                          if kk in ("value", "slope", "match", "L", "reading")} for k, v in {**claims, **c4}.items()},
                     indent=1, default=_json_default))
    print("verdict:", v, "| BASE:", base, "| UNC:", unc, "| THEORY:", th_score)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    raise TypeError(type(o))
