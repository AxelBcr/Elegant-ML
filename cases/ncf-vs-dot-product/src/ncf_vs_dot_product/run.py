"""Experiments of the case, one `--part` per command:

  base       E1 on MovieLens (every arm and seed, sampled and full ranking, per-epoch test logs for A6)
  synthetic  E2, the reduced Figure 3 study, and the bilinear control A10
  A3 A4 A9   MF without biases; the MF dimension curve and iALS-64; GMF with MF's SGD (A5, A6 and A11 are read
             from the base runs by `report`)
  A1 A2 A7 A8  holdout selection, then final runs on the full train file
  report     comparisons with the two-way bootstrap, targets, verdict and figures from the saved runs
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import heapq  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from . import data as D  # noqa: E402
from . import jobs, mf  # noqa: E402

EASE_GRID = [100.0, 200.0, 500.0, 1000.0, 1320.0, 2000.0, 3000.0, 5000.0, 10000.0]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def env_info():
    import numba
    import scipy
    import torch
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "numba": numba.__version__, "torch": torch.__version__, "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count()}


def run_pool(tasks, workers, out, threads=1):
    """tasks: list of (fn, kwargs). Returns the flattened records in completion order."""
    records = []
    with ProcessPoolExecutor(max_workers=workers, initializer=jobs.init_worker, initargs=(str(out), threads),
                             mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = {ex.submit(fn, **kw): (fn.__name__, kw) for fn, kw in tasks}
        for f in as_completed(futs):
            res = f.result()
            res = res if isinstance(res, list) else [res]
            records.extend(res)
            name, kw = futs[f]
            kw = {k: v for k, v in kw.items() if not isinstance(v, dict)}
            log(f"done {name} {kw}: " + "; ".join(
                f"{r.get('arm', r.get('kind', r.get('model')))} {r.get('hr', r.get('fresh', ''))}" for r in res))
    return records


def warmup_numba():
    rng = np.random.default_rng(0)
    tiny = np.array([[0, 0], [1, 1]])
    mf.train_mf(tiny, 2, 2, 3, 1, rng)
    mf.train_gmf_sgd(tiny, 2, 2, 2, 1, rng)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def lpt_makespan(durations, workers):
    loads = [0.0] * workers
    for t in sorted(durations, reverse=True):
        heapq.heapreplace(loads, loads[0] + t)
    return max(loads)


def part_base(args, out):
    smoke = args.smoke
    t_start = time.time()
    split = D.load_split(log=log)
    D.build_holdout(split, log=log)
    warmup_numba()
    workers = args.workers
    mf_epochs, ials_sweeps = (2, 1) if smoke else (256, 12)
    ncf_epochs = (1, 1, 1) if smoke else (10, 10, 10)
    mf_seeds = {192: 1, 128: 1, 64: 1} if smoke else {192: 8, 128: 4, 64: 4}
    n_pipes, n_ials = (1, 1) if smoke else (4, 10)

    log("timing one epoch of each job type with all workers busy")
    kinds = ["GMF-64", "MLP-128", "NeuMF-pre-192", "NeuMF-pre-192", "MF-192", "MF-128", "MF-64", "iALS-192"]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=jobs.init_worker, initargs=(str(out), 1),
                             mp_context=multiprocessing.get_context("spawn")) as ex:
        per_epoch = {}
        for k, sec in ex.map(jobs.timing, kinds):
            per_epoch[k] = max(per_epoch.get(k, 0.0), sec)
    timing_seconds = time.time() - t0
    pipe = sum(ncf_epochs[j] * per_epoch[k] for j, k in enumerate(["GMF-64", "MLP-128", "NeuMF-pre-192"])) + 300
    durations = {"pipeline": pipe, **{f"MF-{d}": mf_epochs * per_epoch[f"MF-{d}"] for d in mf_seeds},
                 "iALS-192": ials_sweeps * per_epoch["iALS-192"], "EASE": 120.0}
    all_jobs = [pipe] * n_pipes + [durations[f"MF-{d}"] for d, n in mf_seeds.items() for _ in range(n)] \
        + [durations["iALS-192"]] * n_ials + [durations["EASE"]]
    projected = lpt_makespan(all_jobs, workers) / 60
    threads, moved = 1, []
    if pipe / 60 > 60 and not smoke:
        threads = 2  # assumed speed-up of 1.7 on two threads
        projected = (pipe / 1.7 + lpt_makespan(all_jobs[n_pipes:], workers)) / 60
    if projected > 75 and not smoke:
        moved = ["MF-128", "MF-64"]
    timing = {"per_epoch_seconds": per_epoch, "projected_minutes": {k: v / 60 for k, v in durations.items()},
              "projected_e1_minutes": projected, "ncf_threads": threads, "moved_to_A4": moved,
              "timing_step_seconds": timing_seconds}
    log(f"projection: pipeline {pipe / 60:.1f} min, E1 {projected:.1f} min, NCF threads {threads}, moved {moved}")

    tasks_ncf = [(jobs.ncf_pipeline, {"s": s, "epochs": ncf_epochs, "threads": threads}) for s in range(n_pipes)]
    tasks = [(jobs.mf_run, {"d": d, "s": s, "epochs": mf_epochs, "log_every": 1 if smoke else 16})
             for d, n in mf_seeds.items() if f"MF-{d}" not in moved for s in range(n)]
    tasks += [(jobs.ials_run, {"d": 192, "s": s, "sweeps": ials_sweeps}) for s in range(n_ials)]
    tasks += [(jobs.ease_run, {"grid": EASE_GRID[4:5] if smoke else EASE_GRID}), (jobs.itempop, {})]
    if threads == 1:
        records = run_pool(tasks_ncf + tasks, workers, out)
    else:
        records = run_pool(tasks_ncf, workers // 2, out, threads=2) + run_pool(tasks, workers, out)
    write_json(out / "runs_base.json", {"runs": records, "env": env_info()})
    timing["e1_wall_minutes"] = (time.time() - t_start) / 60
    timing["env"] = env_info()
    write_json(out / "timing.json", timing)
    log(f"E1 wall time {timing['e1_wall_minutes']:.1f} min")


def part_synthetic(args, out):
    if args.smoke:
        grid, epochs = [(16, 4000, 1, 0)], 1
    else:
        grid, epochs = [(d, M, w, r) for d in (16, 32, 64) for M in (4000, 8000, 16000, 32000) for w in (1, 4)
                        for r in range(2)], 32
    tasks = [(jobs.synth_cell, {"d": d, "M": M, "w": w, "r": r, "epochs": epochs}) for d, M, w, r in grid]
    tasks += [(jobs.synth_cell, {"d": d, "M": M, "w": 0, "r": 0, "epochs": epochs, "model": "bilinear"})
              for d, M in sorted({(d, M) for d, M, _, _ in grid})]

    def cost(t):
        kw = t[1]
        w = max(kw["w"], 1)
        return kw["M"] * kw["d"] ** 2 * ((4 * w + 2.5 * w * w) if kw.get("model", "mlp") == "mlp" else 0.2)

    t0 = time.time()
    records = run_pool(sorted(tasks, key=cost, reverse=True), args.workers, out)
    write_json(out / "synthetic.json", {"cells": records, "wall_minutes": (time.time() - t0) / 60,
                                        "env": env_info()})
    log(f"E2 wall time {(time.time() - t0) / 60:.1f} min")


def part_short(args, out):
    """A3, A4 or A9 (A4 also trains MF-64 and MF-128 when the base run's fallback moved them there)."""
    smoke, name = args.smoke, args.part
    warmup_numba()
    ep, sweeps = (2, 1) if smoke else (256, 12)
    n = 1 if smoke else {"A3": 8, "A4": 4, "A9": 2}[name]
    if name == "A3":
        tasks = [(jobs.mf_run, {"d": 192, "s": s, "epochs": ep, "use_bias": False, "arm": "MF-192-nobias",
                                "a_id": jobs.A_ID["MF-nobias"], "log_every": 0}) for s in range(n)]
    elif name == "A4":
        timing_path = out / "timing.json"
        moved = json.loads(timing_path.read_text())["moved_to_A4"] if timing_path.exists() else []
        tasks = [(jobs.mf_run, {"d": d, "s": s, "epochs": ep, "log_every": 0})
                 for d in [int(a[3:]) for a in moved] + [96, 32, 16] for s in range(n)]
        tasks += [(jobs.ials_run, {"d": 64, "s": s, "sweeps": sweeps}) for s in range(n)]
    else:
        tasks = [(jobs.gmf_sgd, {"s": s, "penalise_w": pw, "epochs": 2 if smoke else 128})
                 for s in range(n) for pw in (False, True)]
    t0 = time.time()
    records = run_pool(tasks, args.workers, out)
    write_json(out / "ablations" / f"runs_{name}.json",
               {"part": name, "runs": records, "wall_minutes": (time.time() - t0) / 60, "env": env_info()})
    log(f"{name} wall time {(time.time() - t0) / 60:.1f} min")


def part_long(args, out):
    """A1, A2, A7 or A8: choices on the holdout (max 20 epochs), then final runs on the full train file."""
    smoke, name = args.smoke, args.part
    max_ep = 1 if smoke else 20
    n_final = 1 if smoke else (4 if name == "A2" else 2)
    t0 = time.time()
    result = {"part": name}
    if name == "A1":
        state_dir = D.DATA / "a1_states"
        lrs, negs = ([1e-3], [4]) if smoke else ([5e-4, 1e-3, 5e-3], [4, 8])
        cfgs = [(kind, lr, ng) for kind in ("MLP-128", "GMF-64") for lr in lrs for ng in negs]  # longest first
        sel = run_pool([(jobs.select_job, {"kind": kind, "opt": "adam", "lr": lr, "negatives": ng,
                                           "a_id": jobs.A_ID["A1"], "d": 64 if kind == "GMF-64" else 128, "k": k,
                                           "max_epochs": max_ep, "state_dir": str(state_dir)})
                        for k, (kind, lr, ng) in enumerate(cfgs)], args.workers, out)
        best = {kind: max((r for r in sel if r["kind"] == kind), key=lambda r: (r["hr"], r["ndcg"]))
                for kind in ("GMF-64", "MLP-128")}

        def state(kind):
            b = best[kind]
            return str(state_dir / f"{kind}_adam_{b['lr']}_{b['negatives']}.pt")

        nsel = run_pool([(jobs.select_neumf_pretrained, {"lr": lr, "gmf_state": state("GMF-64"),
                                                         "mlp_state": state("MLP-128"), "a_id": jobs.A_ID["A1"],
                                                         "k": 50 + k, "max_epochs": max_ep})
                         for k, lr in enumerate([1e-3] if smoke else [5e-4, 1e-3, 5e-3])], args.workers, out)
        best["NeuMF-pre-192"] = max(nsel, key=lambda r: (r["hr"], r["ndcg"]))
        finals = run_pool([(jobs.a1_final, {"s": s, "gmf_cfg": best["GMF-64"], "mlp_cfg": best["MLP-128"],
                                            "neumf_cfg": best["NeuMF-pre-192"]}) for s in range(n_final)],
                          args.workers, out)
        result.update(selection=sel + nsel, chosen={k: {x: v[x] for x in ("lr", "negatives", "epoch", "hr", "ndcg")}
                                                     for k, v in best.items()}, runs=finals)
    else:
        spec = {"A2": [("MF-192-ncfrecipe", "MF-192", jobs.A_ID["MF-ncfrecipe"], 192)],
                "A7": [("MLP-64-w1", "MLP-64-w1", jobs.A_ID["A7"], 64), ("MLP-64-w4", "MLP-64-w4", jobs.A_ID["A7"], 64)],
                "A8": [("NeuMF-scratch-192", "NeuMF-192", jobs.A_ID["A8"], 192)]}[name]
        sel = run_pool([(jobs.select_job, {"kind": kind, "opt": "adam", "lr": 1e-3, "negatives": 4, "a_id": a_id,
                                           "d": d, "k": k, "max_epochs": max_ep})
                        for k, (_, kind, a_id, d) in enumerate(spec)], args.workers, out)
        chosen = {r["kind"]: r for r in sel}
        finals = run_pool([(jobs.final_job, {"arm": arm, "kind": kind, "s": s, "opt": "adam", "lr": 1e-3,
                                             "epochs": chosen[kind]["epoch"], "a_id": a_id, "d": d})
                           for arm, kind, a_id, d in spec for s in range(n_final)], args.workers, out)
        result.update(selection=sel, chosen={k: {"epoch": v["epoch"], "hr": v["hr"], "ndcg": v["ndcg"]}
                                             for k, v in chosen.items()}, runs=finals)
    result.update(wall_minutes=(time.time() - t0) / 60, env=env_info())
    write_json(out / "ablations" / f"runs_{name}.json", result)
    log(f"{name} wall time {result['wall_minutes']:.1f} min")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True,
                   choices=["base", "synthetic", "A1", "A2", "A3", "A4", "A7", "A8", "A9", "report"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(D.RESULTS), help="output folder (default results/)")
    p.add_argument("--smoke", action="store_true", help="tiny epochs and seeds, to check the code runs")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.part == "report":
        from .report import report
        report(out)
    else:
        D.parse_raw()  # build data/parsed.npz once, before the workers read it
        part = {"base": part_base, "synthetic": part_synthetic}.get(args.part)
        part = part or (part_short if args.part in ("A3", "A4", "A9") else part_long)
        part(args, out)


if __name__ == "__main__":
    main()
