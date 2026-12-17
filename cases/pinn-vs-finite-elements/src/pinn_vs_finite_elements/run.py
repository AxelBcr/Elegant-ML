"""The main comparison: python -m pinn_vs_finite_elements.run [--part PART] [--workers 8] [--smoke].

Parts: ref (E0, spectral reference), fem (E1), p0 (E2), p2 (E3), score; `base` runs them all in the plan's order
(FEM first, then P0 and P2 stage 1 together, then stage 2, then the F2 extension if needed) and scores."""

import argparse
import json
import math
import os
import pickle
import platform
import sys
import time
from concurrent.futures import as_completed
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np

from . import problems as pb
from . import search, tasks

PARTS = ("ref", "fem", "p0", "p2", "score", "base")


class Paths:
    def __init__(self, smoke):
        if smoke:
            os.environ["PINN_SMOKE"] = "1"  # inherited by the workers: the smoke reference stays apart
        self.cache = pb.CACHE / ("smoke" if smoke else "base")
        self.results = (self.cache / "results") if smoke else (pb.CASE / "results")
        self.cache.mkdir(parents=True, exist_ok=True)
        self.results.mkdir(parents=True, exist_ok=True)

    def save(self, name, obj):
        tmp = self.cache / f"{name}.pkl.part"
        with tmp.open("wb") as f:
            pickle.dump(obj, f)
        tmp.replace(self.cache / f"{name}.pkl")

    def load(self, name, default=None):
        path = self.cache / f"{name}.pkl"
        if not path.exists():
            return default
        with path.open("rb") as f:
            return pickle.load(f)


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def cpu_model():
    if sys.platform == "win32":
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def env_info(workers, threads=1):
    import torch

    return {"cpu": cpu_model(), "logical_cpus": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "workers": workers, "threads_per_worker": threads,
            "torch_threads": threads, "cpu_lock": os.environ.get("ELEGANT_ML_CPU_LOCK", "not declared"),
            "versions": {m: version(m) for m in ("numpy", "scipy", "scikit-fem", "pyamg", "torch", "matplotlib")},
            "torch_build": torch.__version__,
            "loadavg_1_5_15_min": os.getloadavg() if hasattr(os, "getloadavg") else "not available (Windows)"}


def run_jobs(ex, jobs, fn, label, save=None):
    """Submit jobs in order, collect results as they finish; `save(results)` after each completion."""
    t0 = time.perf_counter()
    futs = {ex.submit(fn, j): j for j in jobs}
    out = []
    for i, f in enumerate(as_completed(futs), 1):
        r = f.result()
        out.append(r)
        if save:
            save(out)
        tag = r.get("e", r.get("states", [{}])[-1].get("e") if "states" in r else None)
        log(f"{label} {i}/{len(jobs)} done ({time.perf_counter() - t0:.0f} s): "
            f"{ {k: r[k] for k in ('problem', 'element', 'n', 'arm', 'stage', 'cfg_id', 'seed') if k in r} } e={tag}")
    return out


def part_ref(paths, smoke=False):
    from . import spectral

    path = pb.ac_reference_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    Ns, spu = (512, 300_000) if smoke else (2048, 1_200_000)
    while True:
        ref = spectral.reference(Ns, spu)
        d_N = pb.ac_error(spectral.reference(Ns // 2, spu), ref)
        d_t = pb.ac_error(spectral.reference(Ns, spu // 2), ref)
        log(f"reference Ns={Ns} dt=1/{spu}: |N/2 - N| = {d_N:.2e}, |2dt - dt| = {d_t:.2e}")
        if smoke or (d_N < 1e-9 and d_t < 1e-9):
            break
        if d_N >= 1e-9:
            Ns *= 2
        if d_t >= 1e-9:
            spu *= 2
    np.save(path, ref)
    src = pb.source_ac_reference()
    cross = None if src is None else {
        "mean": pb.ac_error(ref, src),
        "max_over_times": float((np.linalg.norm(ref - src, axis=1) / np.linalg.norm(src, axis=1)).max())}
    info = {"Ns": Ns, "dt": 1 / spu, "self_check_N": d_N, "self_check_dt": d_t, "cross_check_source": cross,
            "seconds": time.perf_counter() - t0}
    if cross and cross["mean"] >= 1e-3 and not smoke:
        raise SystemExit(f"spectral and source references differ by {cross['mean']:.2e}: recheck the PDE constants")
    paths.save("ref", info)
    log(f"reference saved: {info}")
    return info


def fem_jobs(smoke=False):
    jobs = [j for p in search.PROBLEMS for j in search.fem_ladder(p)]
    if smoke:
        jobs = [j for j in jobs if j["n"] <= (64 if j["problem"] != "p2d" else 16) or j["n"] == 100]
    return sorted(jobs, key=search.fem_cost, reverse=True)


def p0_jobs(smoke=False):
    jobs = []
    for p, archs in search.P0_ARCHS.items():
        for w in archs:
            cfg = search.p0_config(p, w)
            if smoke:
                cfg = cfg.__class__(**{**cfg.asdict(), "n_adam": 50, "cap": 3.0})
            for seed in (1, 2, 3):
                jobs.append({"config": cfg.asdict(), "seed": seed, "arm": "P0", "arch": str(list(w)), "stage": "main"})
    return jobs


def stage1_jobs(smoke=False):
    jobs = []
    for p in search.PROBLEMS:
        knobs = search.stage1_knobs(p)
        for i, k in enumerate(knobs[:2] if smoke else knobs):
            cap = 3.0 if smoke else search.CAPS[p] / 4
            cfg = search.make_config(p, cap=cap, **k)
            if smoke:
                cfg = cfg.__class__(**{**cfg.asdict(), "n_adam": 20})
            jobs.append({"config": cfg.asdict(), "seed": 1, "arm": "P2", "stage": 1, "cfg_id": i, "knobs": k})
    return jobs


def best_error(run):
    return min((s["e"] for s in run["states"] if math.isfinite(s["e"])), default=math.inf)


def stage2_jobs(stage1, smoke=False):
    jobs = []
    for p in search.PROBLEMS:
        runs = sorted((r for r in stage1 if r["config"]["problem"] == p), key=best_error)
        for r in runs[: (1 if smoke else 4)]:
            cfg = search.make_config(p, cap=3.0 if smoke else None, **r["knobs"])
            if smoke:
                cfg = cfg.__class__(**{**cfg.asdict(), "n_adam": 20})
            for seed in ((1,) if smoke else (1, 2, 3)):
                jobs.append({"config": cfg.asdict(), "seed": seed, "arm": "P2", "stage": 2, "cfg_id": r["cfg_id"],
                             "knobs": r["knobs"]})
    return jobs


def by_cap(jobs):
    return sorted(jobs, key=lambda j: -j["config"]["cap"])


def extension_jobs(fem, p2):
    """One more F2 level on a problem where some P2 state lies below F2's best error (set before the run)."""
    jobs = []
    for p in search.PROBLEMS:
        f2 = [r["e"] for r in fem if r["problem"] == p and "F2" in r["arm"]]
        lowest = min((s["e"] for r in p2 if r["config"]["problem"] == p for s in r["states"]), default=math.inf)
        if f2 and lowest < min(f2) and not any(r["problem"] == p and r["arm"] == "F2ext" for r in fem):
            jobs.append({"problem": p, "arm": "F2ext", **search.EXTENSION[p]})
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="base", choices=PARTS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="tiny ladders and caps, to check the pipeline end to end")
    a = ap.parse_args(argv)
    paths = Paths(a.smoke)
    wall = paths.load("wall", {})
    t_start = time.perf_counter()
    log(f"part {a.part}, {a.workers} workers, smoke={a.smoke}, lock={os.environ.get('ELEGANT_ML_CPU_LOCK')}")

    if a.part in ("ref", "base"):
        t0 = time.perf_counter()
        part_ref(paths, a.smoke)
        wall["ref"] = time.perf_counter() - t0
    if a.part in ("fem", "p0", "p2", "base"):
        with tasks.pool(a.workers) as ex:
            if a.part in ("fem", "base"):
                t0 = time.perf_counter()
                paths.save("fem", run_jobs(ex, fem_jobs(a.smoke), tasks.fem_task, "fem"))
                wall["fem"] = time.perf_counter() - t0
            if a.part == "p0":
                t0 = time.perf_counter()
                paths.save("p0", run_jobs(ex, by_cap(p0_jobs(a.smoke)), tasks.pinn_task, "p0"))
                wall["p0"] = time.perf_counter() - t0
            if a.part == "base":
                t0 = time.perf_counter()
                both = run_jobs(ex, by_cap(p0_jobs(a.smoke) + stage1_jobs(a.smoke)), tasks.pinn_task, "p0+stage1")
                paths.save("p0", [r for r in both if r["arm"] == "P0"])
                paths.save("stage1", [r for r in both if r["arm"] == "P2"])
                wall["p0+stage1"] = time.perf_counter() - t0
            if a.part == "p2":
                t0 = time.perf_counter()
                paths.save("stage1", run_jobs(ex, by_cap(stage1_jobs(a.smoke)), tasks.pinn_task, "stage1"))
                wall["stage1"] = time.perf_counter() - t0
            if a.part in ("p2", "base"):
                t0 = time.perf_counter()
                jobs = stage2_jobs(paths.load("stage1"), a.smoke)
                paths.save("stage2", run_jobs(ex, by_cap(jobs), tasks.pinn_task, "stage2"))
                wall["stage2"] = time.perf_counter() - t0
            if a.part in ("fem", "p2", "base"):
                fem = paths.load("fem", [])
                ext = extension_jobs(fem, paths.load("stage1", []) + paths.load("stage2", []))
                if ext:
                    t0 = time.perf_counter()
                    paths.save("fem", fem + run_jobs(ex, ext, tasks.fem_task, "fem extension"))
                    wall["fem extension"] = time.perf_counter() - t0
    if a.part != "ref":
        wall[f"{a.part} total"] = time.perf_counter() - t_start
    paths.save("wall", wall)
    env = env_info(a.workers)
    env.update(part=a.part, finished=datetime.now(timezone.utc).isoformat(timespec="seconds"), wall_seconds=wall)
    if a.part in ("base", "score"):
        from .report import score_all

        score_all(paths, env)
    if a.part == "fem":  # a FEM-only rerun (the pod) keeps the base table and writes its own beside it
        from .report import tables, write_csv

        write_csv(paths.results / "fem_runs_part_fem.csv", tables(paths.load("fem"), [], [], [])[0])
        (paths.results / "env_part_fem.json").write_text(json.dumps(env, indent=1))
    log(f"part {a.part} finished in {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
