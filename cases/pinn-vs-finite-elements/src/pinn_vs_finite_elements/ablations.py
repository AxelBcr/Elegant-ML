"""Ablations A0 to A11: python -m pinn_vs_finite_elements.ablations --only A0,A6 [--workers 8] [--tag local] [--smoke].

Every ablation reads the best P2 configurations from results/metrics.json and the FEM ladder from data/cache/ (run
`run --part ref` and `run --part fem` first on a new machine). Outputs: results/ablations_<tag>.json and .csv."""

import argparse
import json
import os
import math
import statistics
import time

import numpy as np

from . import problems as pb
from . import search, tasks
from .report import best_error, c5, fem_of, finite, states_of
from .run import Paths, by_cap, env_info, log, run_jobs
from .score import dominance, log_ratio, reading, richardson

LOCAL = ("A0", "A1", "A3", "A4", "A6", "A7", "A9", "A10")
LONG = ("A2", "A5", "A8", "A11")
ALONE_THREADS = int(os.environ.get("PINN_ALONE_THREADS", "8"))  # A1 and A2 run alone with 8 threads (plan)
GPU_REFERENCES = {  # the source's PINN training times on its GPU at its best errors (Fig. 2a, 4a, 8a, read)
    "p1d": "8 to 20 s, errors 2e-6 to 0.40", "p2d": "26 to 185 s, errors 4.7e-3 to 0.11",
    "ac": "300 to 18,000 s, errors 0.040 to 0.61"}


RESULTS = pb.CASE / "results"


def metrics():
    return json.loads((RESULTS / "metrics.json").read_text())


def ranked_knobs(p, k=1):
    return [r["knobs"] for r in metrics()["search"][p]["stage2_ranked"][:k]]


def job(p, knobs, seed, label, cap=None, **over):
    cfg = search.make_config(p, cap=cap, **knobs)
    cfg = cfg.__class__(**{**cfg.asdict(), **over})
    return {"config": cfg.asdict(), "seed": seed, "arm": label, "stage": label, "knobs": knobs}


def L_of(runs, fem, p, key="e"):
    fe, ft = fem_of(fem, p)
    st = [dict(s, e=s[key]) for s in states_of(runs, p) if s.get(key) is not None]
    return finite(dominance(st, fe, ft)[0])


def shrink(jobs, smoke):
    if not smoke:
        return jobs
    for j in jobs:
        j["config"].update(cap=3.0, n_adam=min(j["config"]["n_adam"], 20))
    return jobs


def a0(ex, fem, smoke):
    """Timing noise: 3 stage-2 configurations per problem run twice on this machine; FEM repeat spreads."""
    jobs = [job(p, k, 1, "A0") for p in search.PROBLEMS for k in ranked_knobs(p, 3) for _ in range(2)]
    runs = run_jobs(ex, by_cap(shrink(jobs, smoke)), tasks.pinn_task, "A0")
    spreads = []
    for p in search.PROBLEMS:
        for k in ranked_knobs(p, 3):
            same = [r for r in runs if r["config"]["problem"] == p and r["knobs"] == k and r["seed"] == 1]
            rates = [r["adam_steps"] / r["t_adam"] for r in same if r.get("adam_steps")]
            if len(rates) >= 2:
                spreads.append(math.log10(max(rates) / min(rates)))
    fem_spread = [math.log10(max(r["times"]) / min(r["times"])) for r in fem]
    return {"pinn_runs": len(runs), "pinn_log10_spread_of_adam_rate": spreads,
            "pinn_spread_median": statistics.median(spreads) if spreads else None,
            "pinn_spread_max": max(spreads) if spreads else None,
            "fem_log10_spread_median": statistics.median(fem_spread), "fem_log10_spread_max": max(fem_spread)}


def fem_alone(problems, threads, smoke):
    """The FEM ladders run one at a time in a single worker with `threads` threads."""
    from .run import fem_jobs

    jobs = [j for j in fem_jobs(smoke) if j["problem"] in problems]
    with tasks.pool(1, threads) as ex1:
        return run_jobs(ex1, jobs, tasks.fem_task, f"fem x{threads} alone")


def a1(fem, smoke):
    """One core starves the PINN: the best P2 configuration per problem and the FEM ladders with 8 threads, alone."""
    jobs = shrink([job(p, ranked_knobs(p)[0], 1, "A1") for p in search.PROBLEMS], smoke)
    with tasks.pool(1, ALONE_THREADS) as ex1:
        runs = run_jobs(ex1, jobs, tasks.pinn_task, "A1 PINN x8 alone")
    fem8 = fem_alone(search.PROBLEMS, ALONE_THREADS, smoke)
    out = {}
    for p in search.PROBLEMS:
        out[p] = {"L_8threads": L_of(runs, fem8, p), "L_8thread_pinn_vs_1core_fem": L_of(runs, fem, p),
                  "best_e": best_error([r for r in runs if r["config"]["problem"] == p][0]),
                  "source_gpu_reference": GPU_REFERENCES[p]}
    return out, runs, fem8


def a2(fem, smoke, caps=None):
    """The cap stops the PINN early: the best configuration per problem, 8 threads, caps of 20, 40 and 60 min."""
    caps = caps or {"p1d": 1200.0, "p2d": 2400.0, "ac": 3600.0}
    jobs = [job(p, ranked_knobs(p)[0], 1, "A2", cap=3.0 if smoke else caps[p]) for p in search.PROBLEMS]
    with tasks.pool(1, ALONE_THREADS) as ex1:
        runs = run_jobs(ex1, shrink(jobs, smoke), tasks.pinn_task, "A2 x8 alone")
    out = {}
    for p in search.PROBLEMS:
        r = [x for x in runs if x["config"]["problem"] == p][0]
        st = [s for s in r["states"] if s["t"] >= r["t_adam"] and math.isfinite(s["e"])]
        env = np.minimum.accumulate([s["e"] for s in st]) if st else []
        late = [(s["t"], e) for s, e in zip(st, env) if s["t"] >= r["t_total"] / 10]
        pinn_slope = (np.polyfit(np.log10([t for t, _ in late]), np.log10([e for _, e in late]), 1)[0]
                      if len(late) >= 3 else None)
        rows = sorted((x for x in fem if x["problem"] == p), key=lambda x: x["e"])
        fe, ft = np.array([x["e"] for x in rows]), np.minimum.accumulate([x["t"] for x in rows])
        keep = fe <= 1e-2
        fem_slope = np.polyfit(np.log10(ft[keep]), np.log10(fe[keep]), 1)[0] if keep.sum() >= 3 else None
        out[p] = {"L": L_of([r], fem, p), "best_e": best_error(r), "t_total": r["t_total"],
                  "pinn_log_e_per_log_t_after_adam": pinn_slope, "fem_frontier_log_e_per_log_t": fem_slope,
                  "crossing": "PINN error falls faster than FEM's frontier: extrapolation needed" if (
                      pinn_slope is not None and fem_slope is not None and pinn_slope < fem_slope) else
                  "no crossing: the FEM frontier falls at least as fast"}
    return out, runs


def a3(ex, fem, smoke):
    """The optimiser: Adam only, Adam + L-BFGS, Adam + BFGS, Adam + self-scaled Broyden, 2 seeds, main caps."""
    jobs = []
    for p in search.PROBLEMS:
        k = ranked_knobs(p)[0]
        for qn in ("adam", "lbfgs", "bfgs", "ssbroyden"):
            for seed in (1, 2):
                j = job(p, {**k, "qn": qn}, seed, f"A3 {qn}")
                j["qn"] = qn
                jobs.append(j)
    runs = run_jobs(ex, by_cap(shrink(jobs, smoke)), tasks.pinn_task, "A3")
    out = {p: {qn: {"L": L_of([r for r in runs if r["qn"] == qn], fem, p),
                    "best_e": [best_error(r) for r in runs if r["qn"] == qn and r["config"]["problem"] == p]}
               for qn in ("adam", "lbfgs", "bfgs", "ssbroyden")} for p in search.PROBLEMS}
    return out, runs


def a4(ex, fem, smoke):
    """Design choices: the best configuration without its features, without its hard constraints, in float32."""
    jobs = []
    for p in search.PROBLEMS:
        k = ranked_knobs(p)[0]
        base = search.make_config(p, **k)
        variants = {"float32": {"dtype": "float32"}}
        if p == "ac":
            variants["no periodic features"] = {"inputs": "raw"}
            if base.ic == "hard":
                variants["no hard condition"] = {"ic": "soft100"}
        else:
            plain = {"p1d": "x", "p2d": "a"}[p]
            if base.inputs != plain:
                variants["no features"] = {"inputs": plain}
            variants["no hard constraints"] = {"hard": False}
        for name, over in variants.items():
            for seed in (1, 2):
                j = job(p, k, seed, f"A4 {name}", **over)
                j["variant"] = name
                jobs.append(j)
    runs = run_jobs(ex, by_cap(shrink(jobs, smoke)), tasks.pinn_task, "A4")
    out = {}
    for p in search.PROBLEMS:
        for name in {r["variant"] for r in runs if r["config"]["problem"] == p}:
            rr = [r for r in runs if r["variant"] == name and r["config"]["problem"] == p]
            out.setdefault(p, {})[name] = {"L": L_of(rr, fem, p), "best_e": [best_error(r) for r in rr]}
    return out, runs


def a5(ex, fem, smoke, force=False):
    """A larger search (48 configurations, then 4 x 3) on each problem where L(p, P2) < 1 in the main run."""
    c4 = metrics()["C4"]
    todo = [p for p in search.PROBLEMS if force or _num(c4[f"P2 {p}"]["L"]) < 1]
    out, allruns = {"triggered_on": todo}, []
    for p in todo:
        done = [k for k in search.stage1_knobs(p)]
        rest = [k for k in search.grid(p) if k not in done]
        idx = np.random.default_rng(2027).choice(len(rest), 4 if smoke else 48, replace=False)
        s1 = [job(p, rest[i], 1, "A5 stage 1", cap=search.CAPS[p] / 4) for i in idx]
        r1 = run_jobs(ex, by_cap(shrink(s1, smoke)), tasks.pinn_task, f"A5 {p} stage 1")
        top = sorted(r1, key=best_error)[:4]
        s2 = [job(p, r["knobs"], seed, "A5 stage 2") for r in top for seed in (1, 2, 3)]
        r2 = run_jobs(ex, by_cap(shrink(s2, smoke)), tasks.pinn_task, f"A5 {p} stage 2")
        out[p] = {"L": L_of(r1 + r2, fem, p), "best_e": min(best_error(r) for r in r1 + r2)}
        allruns += r1 + r2
    return out, allruns


def _num(x):
    return -math.inf if x == "-inf" else (math.inf if x == "inf" else x)


def a6(fem, p0, p2):
    """Blind FEM: solves on n0 and 2 n0, a Richardson estimate of the error constant, then the predicted mesh."""
    out = {}
    for p, n0, el, order in (("p1d", 8, "P1", 2), ("p2d", 8, "P1", 2), ("ac", 32, "BDF2", 2)):
        rows = {r["n"]: r for r in fem if r["problem"] == p and r["element"] == el}
        est = richardson(rows[n0]["values"], rows[2 * n0]["values"], order, ac=p == "ac")
        C = est * n0**order
        ladder = sorted(n for n in rows if n >= n0)
        targets = [s for s in states_of(p0 + p2, p) if math.isfinite(s["e"])]
        ratios, met = [], 0
        for s in targets:
            n = next((m for m in ladder if C * m**-order <= s["e"]), None)
            if n is None:
                ratios.append(-math.inf)
                continue
            T = rows[n0]["t"] + rows[2 * n0]["t"] + (rows[n]["t"] if n not in (n0, 2 * n0) else 0.0)
            ok = rows[n]["e"] <= s["e"]
            met += ok
            ratios.append(math.log10(s["t"] / T) if ok else -math.inf)
        fin = [r for r in ratios if math.isfinite(r)]
        out[p] = {"n0": n0, "estimated_constant": C, "targets": len(targets), "share_met": met / len(targets),
                  "L_blind_over_met_targets": min(fin) if fin else None,
                  "L_blind": finite(min(ratios)) if ratios else None}
    return out


def a7(ex, fem, p0, p2, smoke):
    """Solver and element choices: P1-only frontiers; direct, CG + Jacobi and CG + AMG on the 2D P1 ladder."""
    p1 = [r for r in fem if r["element"] != "P2"]
    frontier = {f"{arm} {p}": L_of(runs, p1, p) for arm, runs in (("P2", p2), ("P0", p0))
                for p in (search.PROBLEMS if arm == "P2" else ("p1d", "p2d"))}
    ns = (100, 200) if smoke else range(100, 1001, 100)
    jobs = [{"problem": "p2d", "element": "P1", "n": n, "solver": s, "arm": f"A7 {s}"}
            for n in ns for s in ("direct", "cg_jacobi", "cg_amg")]
    rows = run_jobs(ex, sorted(jobs, key=lambda j: -j["n"]), tasks.fem_task, "A7 solvers")
    table = [{k: r[k] for k in ("n", "solver", "e", "t", "unknowns")} for r in sorted(rows, key=lambda r: (r["n"], r["solver"]))]
    return {"P1_only_frontier_L": frontier, "solvers_2d": table}


def a9(fem, p0, p2):
    """AC scored against the source's FEM reference: every e and L."""
    if pb.source_ac_reference() is None:
        return {"skipped": "data/ absent"}
    fem_src = [dict(r, e=r["e_src"]) for r in fem if r["problem"] == "ac"]
    return {"fem_e_spectral_vs_source": [(r["element"], r["n"], r["e"], r["e_src"]) for r in fem if r["problem"] == "ac"],
            "L_P2_vs_spectral": L_of(p2, fem, "ac"), "L_P2_vs_source": L_of(p2, fem_src, "ac", key="e_src")}


def a10(ex, fem, smoke):
    """The source's artefacts: P0 on P-1D resampled every epoch; the AC FEM time of the source's loop (one run / 10)."""
    jobs = []
    for w in search.P0_ARCHS["p1d"]:
        cfg = search.p0_config("p1d", w)
        for seed in (1, 2, 3):
            jobs.append({"config": {**cfg.asdict(), "resample_adam": 1}, "seed": seed, "arm": "A10",
                         "arch": str(list(w))})
    runs = run_jobs(ex, by_cap(shrink(jobs, smoke)), tasks.pinn_task, "A10")
    from .report import per_arch

    archs = per_arch(runs, "p1d")
    level = {a: statistics.fmean(r["states"][-1]["e"] for r in rs) for a, rs in archs.items()}
    ac = [{"n": r["n"], "t": r["t"], "t_source_loop": r["t"] / 10} for r in fem if r["problem"] == "ac" and r["arm"] == "F1"]
    return {"resampled_every_epoch": {"per_arch_mean_e": level, "L": L_of(runs, fem, "p1d"),
                                      "C5a_like": c5(archs, fem, "p1d")["value"]},
            "ac_fem_source_loop": ac, "source_script": "not run (optional JAX group left out)"}, runs


def a11(ex, fem, smoke):
    """The vanilla PINN on AC at the source's scale: P0 [20, 20, 20, 1], 7000 + 50,000 Adam steps, L-BFGS, 1 h cap."""
    cfg = search.p0_config("ac", (20, 20, 20))
    jobs = [{"config": cfg.asdict(), "seed": s, "arm": "P0", "arch": "[20, 20, 20]", "n_adam_ini": 7000}
            for s in (1, 2, 3)]
    if smoke:
        for j in jobs:
            j["config"].update(cap=5.0, n_adam=10)
            j["n_adam_ini"] = 5
    runs = run_jobs(ex, jobs, tasks.pinn_task, "A11")
    return {"C5c": c5({"[20, 20, 20]": runs}, fem, "ac"), "L_AC_P0": L_of(runs, fem, "ac"),
            "end_e": [r["states"][-1]["e"] for r in runs], "t_total": [r["t_total"] for r in runs]}, runs


def a8(ex, smoke):
    """FEM's home ground: Allen-Cahn with eps = 0.001 and the source's 3D Poisson problem."""
    from . import spectral

    eps = 0.001
    path = pb.ac_reference_path(eps)
    Ns = 1024 if smoke else 8192
    ref = spectral.reference(Ns, eps=eps)
    check = pb.ac_error(spectral.reference(Ns // 2, eps=eps), ref)
    np.save(path, ref)
    pb.ac_reference.cache_clear()
    fem_jobs = [{"problem": "ac_eps", "element": "BDF2", "n": n, "dt": 1e-3 * 32 / n, "arm": "F2"}
                for n in search.pow2(16, 256 if smoke else 16384)]
    fem_jobs += [{"problem": "p3d", "element": "P1", "n": n, "arm": "F2"} for n in search.pow2(4, 16 if smoke else 64)]
    fem_rows = run_jobs(ex, sorted(fem_jobs, key=search.fem_cost, reverse=True), tasks.fem_task, "A8 fem")
    k1 = search.config1_knobs("ac")
    jobs = [job("ac", {**k1, "K_f": K}, s, f"A8 ac K{K}", cap=600.0, problem="ac_eps", eps=eps)
            for K in (16, 32) for s in (1, 2, 3)]
    c3d = search.make_config("p1d", cap=600.0, **search.config1_knobs("p1d"))
    c3d = {**c3d.asdict(), "problem": "p3d", "inputs": "x", "N_f": 4000}
    jobs += [{"config": c3d, "seed": s, "arm": "A8 p3d", "stage": "A8"} for s in (1, 2, 3)]
    runs = run_jobs(ex, by_cap(shrink(jobs, smoke)), tasks.pinn_task, "A8 PINN")
    out = {"reference_Ns": Ns, "reference_check_vs_half": check}
    for p in ("ac_eps", "p3d"):
        fe = [r for r in fem_rows if r["problem"] == p]
        out[p] = {"L": L_of(runs, fe, p), "fem": [(r["n"], r["e"], r["t"]) for r in fe],
                  "pinn_best_e": [best_error(r) for r in runs if r["config"]["problem"] == p]}
    return out, runs, fem_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(LOCAL), help="comma-separated: A0..A11")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="local", help="output suffix: results/ablations_<tag>.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    names = [x.strip().upper() for x in a.only.split(",") if x.strip()]
    global RESULTS
    paths = Paths(a.smoke)
    RESULTS = paths.results
    fem = paths.load("fem")
    if fem is None:
        raise SystemExit("no FEM ladder in data/cache: run `python -m pinn_vs_finite_elements.run --part ref` and "
                         "`--part fem` first")
    p0, p2 = paths.load("p0", []), paths.load("stage1", []) + paths.load("stage2", [])
    out_path = paths.results / f"ablations_{a.tag}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    raw = paths.load(f"ablations_{a.tag}", {})
    results["env"] = env_info(a.workers)
    t_all = time.perf_counter()
    with tasks.pool(a.workers) as ex:
        for name in names:
            t0 = time.perf_counter()
            log(f"ablation {name}")
            if name == "A0":
                results[name] = a0(ex, fem, a.smoke)
            elif name == "A1":
                results[name], raw["A1"], raw["A1 fem"] = a1(fem, a.smoke)
            elif name == "A2":
                results[name], raw["A2"] = a2(fem, a.smoke)
            elif name == "A3":
                results[name], raw["A3"] = a3(ex, fem, a.smoke)
            elif name == "A4":
                results[name], raw["A4"] = a4(ex, fem, a.smoke)
            elif name == "A5":
                results[name], raw["A5"] = a5(ex, fem, a.smoke)
            elif name == "A6":
                results[name] = a6(fem, p0, p2)
            elif name == "A7":
                results[name] = a7(ex, fem, p0, p2, a.smoke)
            elif name == "A8":
                results[name], raw["A8"], raw["A8 fem"] = a8(ex, a.smoke)
            elif name == "A9":
                results[name] = a9(fem, p0, p2)
            elif name == "A10":
                results[name], raw["A10"] = a10(ex, fem, a.smoke)
            elif name == "A11":
                results[name], raw["A11"] = a11(ex, fem, a.smoke)
            else:
                raise SystemExit(f"unknown ablation {name}")
            results.setdefault("wall_seconds", {})[name] = time.perf_counter() - t0
            paths.save(f"ablations_{a.tag}", raw)
            out_path.write_text(json.dumps(results, indent=1, default=_default))
    base_arms = {}
    for name in ("A3", "A5"):
        if name in results:
            for p in search.PROBLEMS:
                v = results[name].get(p)
                if isinstance(v, dict):
                    Ls = [x["L"] for x in v.values()] if name == "A3" else [v["L"]]
                    base_arms[f"{name} {p}"] = min(_num(x) for x in Ls)
    abl = paths.load("ablations", {})
    abl["base_arms"] = {**abl.get("base_arms", {}), **base_arms}
    if "A11" in raw:
        abl["A11"] = {"runs": raw["A11"]}
    paths.save("ablations", abl)
    log(f"ablations {names} finished in {time.perf_counter() - t_all:.0f} s")


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
