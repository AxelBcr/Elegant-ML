"""The experiment, in parts:

  --part pilot     times one MS-ODIR tuning and 20 replicates of the slowest network; sets B (results/pilot.json)
  --part base      gates, arms G and Z, MS-ODIR tuning, point estimates, paired bootstrap; ablations 0, 2, 3, 5
  --part analyse   recomputes every output of the base part from its cache (no refit)
  --part abl1      ablation 1 (learning curves)
  --part abl4      ablation 4 (binning variants)
  --part abl6      ablation 6 (CIFAR-10.1 shift)
  --part testboot  sensitivity: the claim intervals with the calibration fit held fixed (test resampling only)

uv run python -m temperature_scaling_calibration.run --part base
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from importlib.metadata import version

import numpy as np
from joblib import Parallel, delayed, parallel_config

from .bootstrap import EXTRAS, LEVEL_90, METHODS, fit_all, replicate, score_all
from .calibrators import ODIR_GRID, odir_cv_loss
from .data import G_NETS, build_networks, load_logits, load_networks, save_networks, zoo_gate
from .fetch import CASE_DIR, DATA
from .metrics import METRICS, kull_uncal, width_bins

RESULTS = CASE_DIR / "results"
BASE_CACHE = DATA / "cache" / "base_results.npz"
BASE_META = DATA / "cache" / "base_meta.json"
STAGE_DIR = DATA / "cache" / "base_stage"
CHUNK = 20
FIGURE_NETS = ["c100_resnet110", "Z_c100_resnet56"]


def pmap(fn, args_list, n_jobs):
    """Parallel map over loky workers with one BLAS thread each; results in input order."""
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=n_jobs, batch_size=1)(delayed(fn)(*a) for a in args_list)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")


def gate1() -> dict:
    """C1 against Kull Tables 15, 13 and 18 in Kull's arithmetic, on every G network."""
    from .reference import KULL_ECE, KULL_ERR, KULL_NLL

    rows, ok = {}, True
    for name, file, _, _ in G_NETS:
        _, _, zt, yt = load_logits(file)
        k = kull_uncal(zt, yt)
        d = {"ece_pts": 100 * (k["ece"] - KULL_ECE[name][0]), "nll": k["nll"] - KULL_NLL[name][0],
             "err_pts": 100 * k["err"] - KULL_ERR[name]}
        match = abs(d["ece_pts"]) <= 0.02 and abs(d["nll"]) <= 0.0002 and abs(d["err_pts"]) <= 0.01
        ok &= match
        rows[name] = {"ece_pts": 100 * k["ece"], "nll": k["nll"], "err_pts": 100 * k["err"],
                      "kull": [100 * KULL_ECE[name][0], KULL_NLL[name][0], KULL_ERR[name]],
                      "diff": d, "match": match}
    return {"networks": rows, "passed": ok}


def _tune_job(name, lam, mu, fold):
    net = load_networks()[name]
    t = time.process_time()
    return odir_cv_loss(net.zc, net.yc, lam, mu, fold), time.process_time() - t


def tune_odir(names, n_jobs, job=_tune_job, cost=None) -> tuple[dict, float]:
    """Kull's two-stage 5-fold CV of MS-ODIR on calibration NLL: lam = mu over the grid, then mu with lam fixed.
    names are tuples of leading arguments of job(*name, lam, mu, fold); cost orders the jobs (largest first)."""
    cost = cost or {n: load_networks()[n[0]].K for n in names}
    cpu = 0.0
    jobs = sorted(((n, g, g, f) for n in names for g in ODIR_GRID for f in range(5)),
                  key=lambda j: (-cost[j[0]], j[1]))
    res = pmap(job, [(*n, lam, mu, f) for n, lam, mu, f in jobs], n_jobs)
    cv = {}
    for (n, lam, mu, _), (loss, c) in zip(jobs, res):
        cv.setdefault(n, {}).setdefault((lam, mu), []).append(loss)
        cpu += c
    lam1 = {n: min(ODIR_GRID, key=lambda g: np.mean(cv[n][(g, g)])) for n in names}
    jobs = sorted(((n, lam1[n], g, f) for n in names for g in ODIR_GRID if g != lam1[n] for f in range(5)),
                  key=lambda j: (-cost[j[0]], j[2]))
    res = pmap(job, [(*n, lam, mu, f) for n, lam, mu, f in jobs], n_jobs)
    for (n, lam, mu, _), (loss, c) in zip(jobs, res):
        cv[n].setdefault((lam, mu), []).append(loss)
        cpu += c
    out = {}
    for n in names:
        mu = min(ODIR_GRID, key=lambda g: np.mean(cv[n][(lam1[n], g)]))
        out[n] = {"lam": lam1[n], "mu": mu, "cv_nll": float(np.mean(cv[n][(lam1[n], mu)]))}
    return out, cpu


def _point_job(name, lam, mu):
    """Full-sample fit and test scores of one network, with reliability-bin statistics for the figure networks."""
    net = load_networks()[name]
    t = time.process_time()
    models, times = fit_all(net.zc, net.yc, lam, mu)
    M, extras, outs = score_all(models, net.zt, net.yt)
    rel = None
    if name in FIGURE_NETS:
        rel = {}
        for m, o in outs.items():
            idx = width_bins(o.conf)
            rel[m] = [np.bincount(idx, minlength=15).tolist(),
                      np.bincount(idx, weights=o.conf, minlength=15).tolist(),
                      np.bincount(idx, weights=(o.pred == net.yt).astype(float), minlength=15).tolist()]
    od = models["MS-ODIR"]
    info = {"fit_seconds": times, "ms_cal_loss": models["MS"].cal_loss, "ms_nit": models["MS"].nit,
            "odir_nit": od.nit, "vs_nit": models["VS"].nit, "se_T": models["TS"].se_T,
            "cpu_seconds": time.process_time() - t}
    return M, extras, od.theta, info, rel


def _rep_job(b, name, lam, mu, start):
    t = time.process_time()
    M, X, _ = replicate(b, name, lam, mu, start)
    return M, X, time.process_time() - t


def run_info(extra: dict) -> dict:
    return {
        "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "libraries": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "torch", "joblib", "matplotlib")},
        **extra,
    }


def part_pilot(args):
    t0 = time.perf_counter()
    g2 = zoo_gate()
    nets = build_networks(with_z=g2["passed"])
    save_networks(nets)
    names = [n.name for n in nets]
    fits = pmap(_point_job, [(n, 1e-4, 1e-4) for n in names], args.jobs)
    fit_cpu = {n: f[3]["cpu_seconds"] for n, f in zip(names, fits)}
    slowest = max(fit_cpu, key=fit_cpu.get)
    t = time.perf_counter()
    tuned, tune_cpu = tune_odir([(slowest,)], args.jobs)
    tune_wall = time.perf_counter() - t
    lam, mu = tuned[(slowest,)]["lam"], tuned[(slowest,)]["mu"]
    _, _, theta, _, _ = _point_job(slowest, lam, mu)
    t = time.perf_counter()
    reps = pmap(_rep_job, [(b, slowest, lam, mu, theta) for b in range(20)], args.jobs)
    rep_wall = time.perf_counter() - t
    rep_cpu = float(np.mean([r[2] for r in reps]))
    ratio = sum(fit_cpu[n] / fit_cpu[slowest] for n in names)

    def projected(B):
        return (tune_cpu * ratio + B * rep_cpu * ratio + sum(fit_cpu.values())) / args.jobs

    B = 200 if projected(200) <= 3600 else 100
    write_json(RESULTS / "pilot.json", {
        "slowest_network": slowest, "full_fit_cpu_seconds": fit_cpu, "odir_tuning": tuned[(slowest,)],
        "odir_tuning_wall_seconds": tune_wall, "odir_tuning_cpu_seconds": tune_cpu,
        "replicates_20_wall_seconds": rep_wall, "replicate_cpu_seconds_mean": rep_cpu,
        "cost_ratio_all_networks": ratio, "workers": args.jobs,
        "projected_main_run_minutes": {"B200": projected(200) / 60, "B100": projected(100) / 60},
        "B": B, "zoo_inference_seconds": g2["seconds"], "pilot_wall_seconds": time.perf_counter() - t0,
        "note": "time only; the pilot's metrics are discarded",
    })
    print(f"pilot: slowest {slowest}; projected main run {projected(200) / 60:.0f} min at B=200 -> B={B}")


def part_base(args):
    t0 = time.perf_counter()
    stages = {}
    g1 = gate1()
    write_json(RESULTS / "gates.json", {"gate1": g1})
    if not g1["passed"]:
        print("gate (1) failed: C1 does not match Kull; the run stops (results/gates.json)")
        sys.exit(1)
    t = time.perf_counter()
    g2 = zoo_gate()
    stages["zoo_gate_and_inference"] = time.perf_counter() - t
    write_json(RESULTS / "gates.json", {"gate1": g1, "gate2": g2})
    if not g2["passed"]:
        print("gate (2) failed: arm Z, C3a's Z rows, C9 and ablations 5 and 6 are dropped")
    nets = build_networks(with_z=g2["passed"])
    save_networks(nets)
    names = [n.name for n in nets]
    order = sorted(names, key=lambda n: -load_networks()[n].K)
    B = args.B or json.loads((RESULTS / "pilot.json").read_text())["B"]
    stages["gates"] = time.perf_counter() - t0
    # Each stage is saved as it ends, so a run cut by a time limit resumes where it stopped.
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    big = [n for n in order if load_networks()[n].K > 10]
    tuning = {"tuned": {}, "cpu": 0.0, "wall": 0.0}
    for batch in [[n] for n in big] + [[n for n in order if n not in big]]:
        f = STAGE_DIR / f"tuned_{batch[0]}.json"
        if not f.exists():
            t = time.perf_counter()
            tuned, cpu = tune_odir([(n,) for n in batch], args.jobs)
            write_json(f, {"tuned": {n[0]: v for n, v in tuned.items()}, "cpu": cpu, "wall": time.perf_counter() - t})
            print(f"MS-ODIR tuned for {', '.join(batch)} in {(time.perf_counter() - t) / 60:.1f} min", flush=True)
        part = json.loads(f.read_text())
        tuning["tuned"].update(part["tuned"])
        tuning["cpu"] += part["cpu"]
        tuning["wall"] += part["wall"]
    tuned = tuning["tuned"]

    points_file = STAGE_DIR / "points.npz"
    if not points_file.exists():
        t = time.perf_counter()
        res = pmap(_point_job, [(n, tuned[n]["lam"], tuned[n]["mu"]) for n in order], args.jobs)
        pts = dict(zip(order, res))
        np.savez(points_file, M=np.array([pts[n][0] for n in names]), X=np.array([pts[n][1] for n in names]),
                 **{f"theta_{i}": pts[n][2] for i, n in enumerate(names)})
        write_json(STAGE_DIR / "points.json", {"info": {n: pts[n][3] for n in names},
                                               "rel": {n: pts[n][4] for n in FIGURE_NETS if n in pts},
                                               "wall": time.perf_counter() - t})
    pc = np.load(points_file)
    pmeta = json.loads((STAGE_DIR / "points.json").read_text())
    theta = {n: pc[f"theta_{i}"] for i, n in enumerate(names)}

    idx = {n: i for i, n in enumerate(names)}
    rep_M = np.zeros((B, len(names), len(METHODS), len(METRICS)))
    rep_X = np.zeros((B, len(names), len(EXTRAS)))
    rep_cpu = rep_wall = 0.0
    for c0 in range(0, B, CHUNK):
        chunk_file = STAGE_DIR / f"reps_B{B}_{c0:04d}.npz"
        if not chunk_file.exists():
            t = time.perf_counter()
            jobs = [(b, n, tuned[n]["lam"], tuned[n]["mu"], theta[n]) for b in range(c0, min(c0 + CHUNK, B))
                    for n in order]
            res = pmap(_rep_job, jobs, args.jobs)
            M = np.zeros((len(jobs) // len(names), len(names), len(METHODS), len(METRICS)))
            X = np.zeros((len(jobs) // len(names), len(names), len(EXTRAS)))
            for (b, n, *_), (m, x, _) in zip(jobs, res):
                M[b - c0, idx[n]], X[b - c0, idx[n]] = m, x
            np.savez(chunk_file, M=M, X=X, cpu=sum(r[2] for r in res), wall=time.perf_counter() - t)
            print(f"replicates {c0}-{c0 + len(M) - 1} in {(time.perf_counter() - t) / 60:.1f} min", flush=True)
        ch = np.load(chunk_file)
        rep_M[c0:c0 + len(ch["M"])], rep_X[c0:c0 + len(ch["X"])] = ch["M"], ch["X"]
        rep_cpu += float(ch["cpu"])
        rep_wall += float(ch["wall"])

    np.savez(BASE_CACHE, names=np.array(names), point_M=pc["M"], point_X=pc["X"], rep_M=rep_M, rep_X=rep_X)
    stages.update({"odir_tuning": tuning["wall"], "point_estimates": pmeta["wall"], "bootstrap": rep_wall})
    stages["total_wall"] = stages["gates"] + tuning["wall"] + pmeta["wall"] + rep_wall
    write_json(BASE_META, {
        "B": B, "tuned": tuned, "info": pmeta["info"], "rel": pmeta["rel"], "stages_seconds": stages,
        "cpu_seconds": {"odir_tuning": tuning["cpu"], "bootstrap": rep_cpu}, "workers": args.jobs,
    })
    from .analysis import analyse

    analyse()
    print(f"base part done: {stages['total_wall'] / 60:.1f} min of computing (stage walls summed)")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True,
                   choices=["pilot", "base", "analyse", "abl1", "abl4", "abl6", "testboot"])
    p.add_argument("--B", type=int, default=None, help="bootstrap replicates (default: the pilot's choice)")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--nets", default=None, help="comma-separated network subset (ablation 1 smoke runs)")
    p.add_argument("--sizes", default=None, help="comma-separated calibration sizes (ablation 1 smoke runs)")
    p.add_argument("--draws", type=int, default=20, help="draws per size (ablation 1)")
    args = p.parse_args(argv)
    if args.part == "pilot":
        part_pilot(args)
    elif args.part == "base":
        part_base(args)
    elif args.part == "analyse":
        from .analysis import analyse

        analyse()
    else:
        from . import ablations

        getattr(ablations, f"part_{args.part}")(args)


if __name__ == "__main__":
    main()
