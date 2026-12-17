"""Ablations 1 (learning curves), 4 (binning variants) and 6 (CIFAR-10.1 shift)."""

from __future__ import annotations

import csv
import json
import time

import numpy as np

from .bootstrap import LEVEL_90, METHODS, draw_indices, fit_all, score_all
from .calibrators import BBQ, HB, TS, ConfHB, ConfIso, HBMass, Iso, KeepPred, TopLabelHB, odir_cv_loss
from .data import G_NETS, Z_NETS, build_networks, cifar10_1, load_networks, save_networks, stratified_half, \
    zoo_logits
from .fetch import DATA
from .metrics import METRICS, clip_renorm, ece, nll
from .run import BASE_META, RESULTS, pmap, tune_odir, write_json

KI = {k: i for i, k in enumerate(METRICS)}
MI = {m: i for i, m in enumerate(METHODS)}
CALIBRATORS = ["TS", "HB", "Iso", "BBQ", "VS", "MS", "MS-ODIR", "conf-HB"]


def _networks():
    if not (DATA / "cache" / "networks.npz").exists():
        save_networks(build_networks())
    return load_networks()


def _base_meta():
    return json.loads(BASE_META.read_text())


def _ci(r):
    lo, hi = np.percentile(r, LEVEL_90)
    return float(lo), float(hi)


VARIANTS = {
    "TS": TS,
    "conf-HB": ConfHB,
    "HB-mass": HBMass,
    "HB-keep": lambda: KeepPred(HB()),
    "Iso-keep": lambda: KeepPred(Iso()),
    "BBQ-keep": lambda: KeepPred(BBQ()),
    "top-label-HB": TopLabelHB,
    "conf-Iso": ConfIso,
    "conf-HB-5": lambda: ConfHB(5),
    "conf-HB-10": lambda: ConfHB(10),
    "conf-HB-20": lambda: ConfHB(20),
    "conf-HB-30": lambda: ConfHB(30),
}


def _abl4_job(b, name):
    """ECE-15, NLL and error of every variant; b < 0 is the full sample, b >= 0 the main run's replicate b."""
    net = load_networks()[name]
    zc, yc, zt, yt = net.zc, net.yc, net.zt, net.yt
    if b >= 0:
        ic, it = draw_indices(b, net.d, len(yc), len(yt))
        zc, yc, zt, yt = zc[ic], yc[ic], zt[it], yt[it]
    out = []
    for make in VARIANTS.values():
        o = make().fit(zc, yc).predict(zt)
        out.append([ece(o.conf, (o.pred == yt).astype(float)), nll(o.q, yt), float((o.pred != yt).mean())])
    return np.array(out)


def part_abl4(args):
    t0 = time.perf_counter()
    nets = _networks()
    names = list(nets)
    B = args.B or _base_meta()["B"]
    order = sorted(names, key=lambda n: -nets[n].K)
    jobs = [(-1, n) for n in order] + [(b, n) for b in range(B) for n in order]
    res = dict(zip(jobs, pmap(_abl4_job, jobs, args.jobs)))
    P = np.array([res[(-1, n)] for n in names])
    R = np.array([[res[(b, n)] for n in names] for b in range(B)])
    V = list(VARIANTS)
    arms = {"G": [names.index(n) for n, *_ in G_NETS], "Z": [names.index(n) for n, *_ in Z_NETS if n in names]}
    out = {"B": B, "statistic": "mean over the arm's networks of ECE-15(variant) - ECE-15(TS), points",
           "variants": {}}
    rows = []
    for v_i, v in enumerate(V):
        out["variants"][v] = {}
        for arm, idx in arms.items():
            if not idx:
                continue
            p = 100 * (P[idx, v_i, 0] - P[idx, 0, 0]).mean()
            r = 100 * (R[:, idx, v_i, 0] - R[:, idx, 0, 0]).mean(axis=1)
            lo, hi = _ci(r)
            entry = {"dbar_pts": p, "lo": lo, "hi": hi,
                     "mean_ece_pts": float(100 * P[idx, v_i, 0].mean()),
                     "mean_err_change_pts": float(100 * (P[idx, v_i, 2] - P[idx, 0, 2]).mean()),
                     "beats_ts_on": int((P[idx, v_i, 0] < P[idx, 0, 0]).sum()), "of": len(idx)}
            out["variants"][v][arm] = entry
            rows.append([v, arm, f"{p:.3f}", f"{lo:.3f}", f"{hi:.3f}", f"{entry['mean_ece_pts']:.3f}",
                         f"{entry['mean_err_change_pts']:.3f}", entry["beats_ts_on"], entry["of"]])
    out["per_network_ece_pts"] = {n: {v: float(100 * P[i, j, 0]) for j, v in enumerate(V)} for i, n in enumerate(names)}
    out["wall_seconds"] = time.perf_counter() - t0
    write_json(RESULTS / "ablation4.json", out)
    with open(RESULTS / "ablation4.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "arm", "dbar_pts", "lo90", "hi90", "mean_ece_pts", "err_change_pts", "beats_ts_on",
                    "of"])
        w.writerows(rows)
    print(f"ablation 4 done in {out['wall_seconds'] / 60:.1f} min")


def _abl6_job(name, lam, mu):
    net = load_networks()[name]
    arch = name.split("_")[-1]
    z11 = zoo_logits("c10", arch, "c10_1").astype(np.float64)
    _, y11 = cifar10_1()
    models, _ = fit_all(net.zc, net.yc, lam, mu)
    out = {}
    for label, z, y in [("evaluation_half", net.zt, net.yt), ("cifar10_1", z11, y11)]:
        M, _, _ = score_all(models, z, y)
        rows = {m: {"ece_pts": 100 * M[MI[m], KI["ece"]], "nll": M[MI[m], KI["nll"]],
                    "acc_pts": 100 * (1 - M[MI[m], KI["err"]])} for m in ["Uncal"] + CALIBRATORS}
        for k in ("ece_pts", "nll"):
            ranked = sorted(CALIBRATORS, key=lambda m: rows[m][k])
            rows[f"ts_rank_{k}"] = ranked.index("TS") + 1
        out[label] = rows
    return out


def part_abl6(args):
    t0 = time.perf_counter()
    nets = _networks()
    tuned = _base_meta()["tuned"]
    names = [n for n, ds, *_ in Z_NETS if ds == "c10" and n in nets]
    res = dict(zip(names, pmap(_abl6_job, [(n, tuned[n]["lam"], tuned[n]["mu"]) for n in names], args.jobs)))
    out = {"networks": res, "wall_seconds": time.perf_counter() - t0,
           "rank": "TS's rank among the eight calibrators (1 = lowest value)"}
    write_json(RESULTS / "ablation6.json", out)
    with open(RESULTS / "ablation6.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["network", "test_set", "method", "ece_pts", "nll", "acc_pts"])
        for n, r in res.items():
            for label, rows in r.items():
                for m in ["Uncal"] + CALIBRATORS:
                    w.writerow([n, label, m, f"{rows[m]['ece_pts']:.3f}", f"{rows[m]['nll']:.5f}",
                                f"{rows[m]['acc_pts']:.2f}"])
    print(f"ablation 6 done in {out['wall_seconds']:.0f} s")


def _testboot_job(name, lam, mu, B):
    """Fits on the full calibration set once; replicate b resamples only the test set, with the main run's indices."""
    net = load_networks()[name]
    models, _ = fit_all(net.zc, net.yc, lam, mu)
    rows = np.arange(len(net.yt))
    per_image = []
    for m in METHODS:
        o = models[m].predict(net.zt)
        q = clip_renorm(o.q)
        per_image.append((o.conf, (o.pred == net.yt).astype(float), -np.log(q[rows, net.yt])))
    point = np.array([[ece(c, a), ll.mean()] for c, a, ll in per_image])
    reps = np.zeros((B, len(METHODS), 2))
    for b in range(B):
        it = draw_indices(b, net.d, len(net.yc), len(net.yt))[1]
        reps[b] = [[ece(c[it], a[it]), ll[it].mean()] for c, a, ll in per_image]
    return point, reps


def part_testboot(args):
    """Sensitivity of the claim intervals: the main run's statistics with the calibration fit held fixed."""
    t0 = time.perf_counter()
    nets = _networks()
    m = json.loads((RESULTS / "metrics.json").read_text())
    B = args.B or m["B"]
    names = [n for n in m["networks"] if n in nets]
    order = sorted(names, key=lambda n: -nets[n].K)
    odir = {n: m["networks"][n]["odir"] for n in names}
    res = dict(zip(order, pmap(_testboot_job, [(n, odir[n]["lam"], odir[n]["mu"], B) for n in order], args.jobs)))
    P = np.array([res[n][0] for n in names])
    R = np.stack([res[n][1] for n in names], axis=1)
    arms = {a: [names.index(n) for n, *_ in table if n in names] for a, table in (("G", G_NETS), ("Z", Z_NETS))}
    out = {"B": B, "statistic": "mean over the arm's networks; ECE in points, NLL in nats",
           "interval": "test-set resampling only, calibration fit fixed", "arms": {}}
    level_base = (100 * 0.10 / 6, 100 * (1 - 0.10 / 6))
    for arm, idx in arms.items():
        if not idx:
            continue
        a = {}
        for comp in ["HB", "Iso", "BBQ", "VS", "MS", "MS-ODIR", "conf-HB"]:
            p = 100 * (P[idx, MI[comp], 0] - P[idx, MI["TS"], 0]).mean()
            r = 100 * (R[:, idx, MI[comp], 0] - R[:, idx, MI["TS"], 0]).mean(axis=1)
            lo, hi = _ci(r)
            blo, bhi = np.percentile(r, level_base)
            a[f"ece_{comp}_minus_TS"] = {"point": p, "lo": lo, "hi": hi, "lo_base": float(blo), "hi_base": float(bhi),
                                         "replicate_mean": float(r.mean())}
        p = (P[idx, MI["TS"], 1] - P[idx, MI["MS-ODIR"], 1]).mean()
        r = (R[:, idx, MI["TS"], 1] - R[:, idx, MI["MS-ODIR"], 1]).mean(axis=1)
        lo, hi = _ci(r)
        a["nll_TS_minus_MS-ODIR"] = {"point": p, "lo": lo, "hi": hi, "replicate_mean": float(r.mean())}
        out["arms"][arm] = a
    out["wall_seconds"] = time.perf_counter() - t0
    write_json(RESULTS / "test_only_bootstrap.json", out)
    print(f"test-only bootstrap done in {out['wall_seconds'] / 60:.1f} min")


SIZES = [250, 500, 1000, 2500, 5000, 10000]
ABL1_CACHE = DATA / "cache" / "abl1_pools.npz"


def allocate(counts: np.ndarray, n: int) -> np.ndarray:
    """Images per class: proportional to counts, largest-remainder rounding, at least one per class when n >= K."""
    exact = n * counts / counts.sum()
    alloc = np.floor(exact).astype(int)
    if n >= len(counts):
        alloc = np.maximum(alloc, 1)
    alloc = np.minimum(alloc, counts)
    while alloc.sum() < n:
        room = np.flatnonzero(alloc < counts)
        alloc[room[np.argmax((exact - alloc)[room])]] += 1
    while alloc.sum() > n:
        spare = np.flatnonzero(alloc > (1 if n >= len(counts) else 0))
        alloc[spare[np.argmax((alloc - exact)[spare])]] -= 1
    return alloc


def abl1_draw(pool_y: np.ndarray, n: int, r: int, j: int) -> np.ndarray:
    """Draw j of n pool indices for network r: stratified by class, without replacement."""
    if n >= len(pool_y):
        return np.arange(len(pool_y))
    rng = np.random.default_rng(np.random.SeedSequence([2026, 1, r, n, j]))
    classes, counts = np.unique(pool_y, return_counts=True)
    alloc = allocate(counts, n)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(pool_y == k), a, replace=False)
                                   for k, a in zip(classes, alloc)]))


def _abl1_pools(names):
    nets = _networks()
    arrays = {}
    for name in names:
        net = nets[name]
        a, b = stratified_half(net.yt, 0)
        arrays[f"{name}|pz"] = np.vstack([net.zc, net.zt[a]])
        arrays[f"{name}|py"] = np.concatenate([net.yc, net.yt[a]])
        arrays[f"{name}|ez"], arrays[f"{name}|ey"] = net.zt[b], net.yt[b]
    np.savez(ABL1_CACHE, **arrays)


_POOLS = {}


def _pool(name):
    if name not in _POOLS:
        c = np.load(ABL1_CACHE)
        _POOLS[name] = tuple(c[f"{name}|{k}"] for k in ("pz", "py", "ez", "ey"))
    return _POOLS[name]


def _r(name):
    return [n for n, *_ in G_NETS].index(name)


def _abl1_tune_job(name, n, lam, mu, fold):
    pz, py, _, _ = _pool(name)
    i = abl1_draw(py, n, _r(name), 0)
    t = time.process_time()
    return odir_cv_loss(pz[i], py[i], lam, mu, fold), time.process_time() - t


def _abl1_fit_job(name, n, j, lam, mu):
    pz, py, ez, ey = _pool(name)
    i = abl1_draw(py, n, _r(name), j)
    t = time.process_time()
    models, _ = fit_all(pz[i], py[i], lam, mu)
    M, _, _ = score_all(models, ez, ey)
    return M[:, [KI["ece"], KI["nll"]]], time.process_time() - t


def part_abl1(args):
    names = args.nets.split(",") if args.nets else [n for n, *_ in G_NETS]
    sizes = [int(s) for s in args.sizes.split(",")] if args.sizes else SIZES
    full = not (args.nets or args.sizes) and args.draws == 20
    stage = (DATA / "cache" / "abl1_stage") if full else (DATA / "smoke" / "abl1_stage")
    stage.mkdir(parents=True, exist_ok=True)
    _abl1_pools(names)
    K = {n: int(_pool(n)[1].max()) + 1 for n in names}
    keys = [(n, s) for n in names for s in sizes]
    # Stages are saved as they end, so a run cut by a time limit resumes where it stopped.
    if not (stage / "tuned.json").exists():
        t = time.perf_counter()
        tuned, cpu = tune_odir(keys, args.jobs, job=_abl1_tune_job, cost={k: K[k[0]] * k[1] for k in keys})
        write_json(stage / "tuned.json", {"tuned": [[n, s, v] for (n, s), v in tuned.items()], "cpu": cpu,
                                          "wall": time.perf_counter() - t})
    tj = json.loads((stage / "tuned.json").read_text())
    tuned = {(n, s): v for n, s, v in tj["tuned"]}
    t_tune, tune_cpu = tj["wall"], tj["cpu"]
    per, fit_cpu, fit_wall = {}, 0.0, 0.0
    for n in sorted(names, key=lambda n: -K[n]):
        f = stage / f"fits_{n}.npz"
        jobs = [(n, s, j, tuned[(n, s)]["lam"], tuned[(n, s)]["mu"]) for s in sizes
                for j in range(1 if s >= len(_pool(n)[1]) else args.draws)]
        if not f.exists():
            t = time.perf_counter()
            res = pmap(_abl1_fit_job, sorted(jobs, key=lambda a: -a[1]), args.jobs)
            got = {(a[1], a[2]): r for a, r in zip(sorted(jobs, key=lambda a: -a[1]), res)}
            np.savez(f, M=np.array([got[(s, j)][0] for _, s, j, *_ in jobs]),
                     cpu=sum(r[1] for r in res), wall=time.perf_counter() - t)
            print(f"ablation 1: {n} in {(time.perf_counter() - t) / 60:.1f} min", flush=True)
        c = np.load(f)
        for (_, s, *_), M in zip(jobs, c["M"]):
            per.setdefault((n, s), []).append(M)
        fit_cpu += float(c["cpu"])
        fit_wall += float(c["wall"])
    out, rows = {"sizes": sizes, "draws": args.draws, "networks": {}}, []
    for n in names:
        out["networks"][n] = {}
        for s in sizes:
            A = np.array(per[(n, s)])
            entry = {"draws": len(A), "odir": tuned[(n, s)], "methods": {}}
            for m in ["Uncal"] + CALIBRATORS:
                e = {}
                for c, metric in enumerate(["ece", "nll"]):
                    scale = 100 if metric == "ece" else 1
                    d = scale * (A[:, MI[m], c] - A[:, MI["TS"], c])
                    e[metric] = {"mean": float(scale * A[:, MI[m], c].mean()), "diff_vs_ts_mean": float(d.mean()),
                                 "diff_p5": float(np.percentile(d, 5)), "diff_p95": float(np.percentile(d, 95))}
                entry["methods"][m] = e
                rows.append([n, s, m, len(A), *(f"{e[k][f]:.5f}" for k in ("ece", "nll")
                                                for f in ("mean", "diff_vs_ts_mean", "diff_p5", "diff_p95"))])
            out["networks"][n][str(s)] = entry
        out["networks"][n]["smallest_n_below_ts"] = {
            metric: {m: next((s for s in sizes if len(per[(n, s)]) > 1 and
                              out["networks"][n][str(s)]["methods"][m][metric]["diff_p95"] < 0), None)
                     for m in CALIBRATORS if m != "TS"} for metric in ("ece", "nll")}
    out["timing"] = {"tuning_wall_seconds": t_tune, "tuning_cpu_seconds": tune_cpu, "fit_wall_seconds": fit_wall,
                     "fit_cpu_seconds": fit_cpu, "wall_seconds": t_tune + fit_wall, "workers": args.jobs}
    dest = RESULTS if full else DATA / "smoke"
    write_json(dest / "ablation1.json", out)
    with open(dest / "ablation1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["network", "n", "method", "draws", "ece_mean_pts", "ece_diff_ts", "ece_diff_p5", "ece_diff_p95",
                    "nll_mean", "nll_diff_ts", "nll_diff_p5", "nll_diff_p95"])
        w.writerows(rows)
    print(f"ablation 1 done in {out['timing']['wall_seconds'] / 60:.1f} min")
