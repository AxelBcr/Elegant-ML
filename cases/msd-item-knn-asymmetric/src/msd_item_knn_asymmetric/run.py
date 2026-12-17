"""The experiments of the README's Protocol.

    python -m msd_item_knn_asymmetric.run                  # timing check, tuning on validation (E1), E1 test sample, E2
    python -m msd_item_knn_asymmetric.run --part e2        # one part: timing, val, e1, e2, calib, ease41k, ials_large, e3
    python -m msd_item_knn_asymmetric.run --full-test      # calib, ease41k, ials_large, then E3 on all 100,000 test users
    python -m msd_item_knn_asymmetric.run --method-only    # COST check: IS grid on validation, IS* and the blend on E3

Every part reads and updates results/metrics.json; per-user AP vectors go to data/cache/ap (for paired statistics).
"""

import argparse
import ctypes
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import aggregate, data, ease, fetch, ials, knn, metrics
from .data import CACHE, log

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
APDIR = CACHE / "ap"
IALSDIR = CACHE / "ials"
METRICS_JSON = RESULTS / "metrics.json"

ALPHAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0]
QS = [1, 2, 3, 4, 5, 6]
FULL_GRID = knn.asym_grid(ALPHAS, QS)
SOURCE_SWEEP = [(0.0, q) for q in range(1, 6)] + [(0.5, q) for q in range(1, 6)] + [
    (a, 3) for a in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4)]
US_GRID = [(a, q) for a in (0.3, 0.5, 0.7) for q in (4, 5, 6)]
P_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SEEDS = [1, 2, 3, 4, 5]
EASE_LAMBDAS = [50.0, 150.0, 400.0, 1000.0, 2500.0, 6000.0]
EASE41_LAMBDAS = [150.0, 400.0, 1000.0]
IALS_ALPHAS = [10.0, 51.0]
IALS_REGS = [1.0, 10.0, 100.0]
PUB_IS = (0.15, 3)
PUB_US = (0.3, 5)
PUB_P = 0.8
COSINE = (0.5, 1)
DELTA = 0.002
TH_LO, TH_BINS = -4.05, 20  # log10 P(i|j) >= log10(10 / 110,479) = -4.04 when c_ij >= 10
REFS = {
    "C1a": 0.02262, "C1b": 0.17144, "C1c": 0.16439, "C1d": 0.17732, "C1e": 0.17896, "C1f": 0.04920,
    "C2": 0.17909, "C2b": 0.16665,
}
TOL = {
    "C1a": (0.0196, 0.0256), "C1b": (0.1634, 0.1794), "C1c": (0.1564, 0.1724), "C1d": (0.1693, 0.1853),
    "C1e": (0.1710, 0.1870), "C1f": (0.0432, 0.0552), "C2": (0.1771, 0.1811), "C2b": (0.1647, 0.1687),
}




def load_metrics() -> dict:
    return json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}


def save_metrics(m: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    METRICS_JSON.write_text(json.dumps(m, indent=1, default=float))


def save_ap(split: str, name: str, ap: np.ndarray) -> None:
    APDIR.mkdir(parents=True, exist_ok=True)
    np.save(APDIR / f"{split}__{name}.npy", ap)


def load_ap(split: str, name: str) -> np.ndarray:
    return np.load(APDIR / f"{split}__{name}.npy")


def key(cfg) -> str:
    return f"{cfg[0]:g},{cfg[1]:g}"


def free_ram_gb() -> float:
    if sys.platform == "win32":
        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
        s = MS()
        s.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.avail / 2**30
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
    return 0.0


def hardware() -> dict:
    cpu = platform.processor()
    info = Path("/proc/cpuinfo")
    if info.exists():
        cpu = next((ln.split(":", 1)[1].strip() for ln in info.read_text().splitlines() if ln.startswith("model name")),
                   cpu)
    return {"platform": platform.platform(), "processor": cpu, "cpus": os.cpu_count(),
            "numba_threads": knn.get_num_threads(), "python": platform.python_version(),
            "free_ram_gb": round(free_ram_gb(), 1)}


class Timer:
    def __init__(self, m: dict, name: str):
        self.m, self.name = m, name

    def __enter__(self):
        self.t = time.time()
        log(f"start {self.name}")

    def __exit__(self, *exc):
        dt = time.time() - self.t
        self.m.setdefault("wall_s", {})[self.name] = round(dt, 1)
        log(f"done {self.name} in {dt / 60:.1f} min")


def summary(per_user: np.ndarray) -> dict:
    """Means of the per-user metric columns (metrics.METRICS)."""
    return {k: float(v) for k, v in zip(metrics.METRICS, per_user.mean(0))}


def blend(l1, l2, p, users, hid, n_songs, seeds=SEEDS, dr=None):
    """Per-user metrics averaged over the seeds, and the per-seed mAP."""
    per, maps = [], []
    for k, s in enumerate(seeds):
        d = dr[k] if dr is not None else aggregate.draws(users, s)
        mm = metrics.list_metrics(aggregate.stochastic(l1, l2, d, p, n_songs), hid)
        per.append(mm)
        maps.append(float(mm[:, 0].mean()))
    return np.mean(per, axis=0), maps


def seed_var(maps_a, maps_b=None) -> float:
    """Variance of the seed-averaged mAP difference due to the draws."""
    a = np.asarray(maps_a) - (np.asarray(maps_b) if maps_b is not None else 0.0)
    return float(np.var(a, ddof=1) / a.size)




def part_timing(d, tr, m):
    v, h = d.valid_vis[:200], d.valid_hid[:200]
    knn.item_scores(tr, d.valid_vis[200:208], d.valid_hid[200:208], FULL_GRID[:2])
    knn.user_scores(tr, d.valid_vis[200:208], d.valid_hid[200:208], US_GRID[:1])
    t = {}
    for name, fn in [
        ("is_grid66", lambda: knn.item_scores(tr, v, h, FULL_GRID)),
        ("is_sweep16", lambda: knn.item_scores(tr, v, h, SOURCE_SWEEP)),
        ("is_lists2", lambda: knn.item_scores(tr, v, h, [PUB_IS, COSINE], K=1000, mode=1)),
        ("us_grid9", lambda: knn.user_scores(tr, v, h, US_GRID)),
        ("us_lists2", lambda: knn.user_scores(tr, v, h, [PUB_US, (0.5, 5)], K=1000, mode=1)),
    ]:
        s = time.time()
        fn()
        t[name] = (time.time() - s) / 200
        log(f"timing {name}: {t[name] * 1000:.1f} ms per user")
    hv_factor = 2.0  # HV users have 1.8 times the visible songs of evaluation users (screen: mean 23.7 vs 13.2)
    knn_e12 = (10_000 * (t["is_grid66"] + t["us_grid9"] + t["is_lists2"] + t["us_lists2"])
               + 20_000 * (2.5 * t["is_lists2"] + t["us_lists2"])
               + 20_000 * hv_factor * (t["is_sweep16"] + t["us_lists2"]))
    fixed = (8 + 20 + 5) * 60  # EASE-20K, iALS and statistics: the plan's estimates
    proj = (knn_e12 + fixed) / 60
    shrink = proj > 90
    m["timing"] = {"per_user_s": t, "projected_e1_e2_min": proj, "shrink_is_grid": shrink,
                   "rule": "shrink the IS grid to the source's 16-configuration sweep if E1 plus E2 > 90 min"}
    log(f"projected E1 plus E2: {proj:.0f} min; IS grid {'shrunk to 16' if shrink else 'kept at 66'}")


def is_grid(m):
    return SOURCE_SWEEP if m.get("timing", {}).get("shrink_is_grid") else FULL_GRID




def theory_fit(cnt, hit):
    centres = TH_LO + (np.arange(TH_BINS) + 0.5) * (-TH_LO / TH_BINS)
    keep = hit >= 100
    x, y, w = centres[keep], np.log10(hit[keep] / cnt[keep]), cnt[keep].astype(float)
    X = np.stack([np.ones_like(x), x], 1)
    beta = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
    return {"slope": float(beta[1]), "intercept": float(beta[0]), "bins_used": int(keep.sum()),
            "centres_log10": centres.tolist(), "pairs": cnt.tolist(), "hits": hit.tolist(),
            "pass": bool(0.85 <= beta[1] <= 1.15)}


def part_val(d, tr, m):
    """Tuning on the 10,000 validation users; each step is skipped when metrics.json already holds its result."""
    V, H = d.valid_vis, d.valid_hid
    val = m.setdefault("val", {})
    ch = m.setdefault("chosen", {})
    if "popularity" not in val:
        with Timer(m, "val_popularity"):
            val["popularity"] = float(knn.popularity(tr, V, H)["ap"].mean())
    if "is" not in ch:
        val_is_grid(V, H, tr, m)
    best = tuple(ch["is"])
    if "us" not in ch:
        with Timer(m, "val_us_grid"):
            u = knn.user_scores(tr, V, H, US_GRID)
        umeans = u["ap"].mean(0)
        val["us_grid"] = {key(c): float(x) for c, x in zip(US_GRID, umeans)}
        ch["us"] = list(US_GRID[int(umeans.argmax())])
        save_metrics(m)
    ubest = tuple(ch["us"])
    if "p" not in ch:
        with Timer(m, "val_blend"):
            cfgs = list(dict.fromkeys([best, PUB_IS]))
            ucfgs = list(dict.fromkeys([ubest, PUB_US]))
            isl = knn.item_scores(tr, V, H, cfgs, K=1000, mode=1)["lists"]
            usl = knn.user_scores(tr, V, H, ucfgs, K=1000, mode=1)["lists"]
            users = np.arange(V.shape[0])
            dr = [aggregate.draws(users, s) for s in SEEDS]
            val["blend_p"] = {}
            for p in P_GRID:
                per, maps = blend(isl[:, 0], usl[:, 0], p, users, H, d.n_songs, dr=dr)
                val["blend_p"][f"{p:g}"] = {"map": float(per[:, 0].mean()), "seed_maps": maps}
            per, maps = blend(isl[:, cfgs.index(PUB_IS)], usl[:, ucfgs.index(PUB_US)], PUB_P, users, H, d.n_songs,
                              dr=dr)
            val["blend_published"] = {"map": float(per[:, 0].mean()), "seed_maps": maps}
            ch["p"] = max(P_GRID, key=lambda p: val["blend_p"][f"{p:g}"]["map"])
        save_metrics(m)
    if "ease20k_lambda" not in ch:
        with Timer(m, "val_ease20k"):
            songs = ease_songs("ease20k", tr)
            G = ease.gram(d.train, songs)
            res = val.setdefault("ease20k", {})
            for lam in EASE_LAMBDAS:
                if f"{lam:g}" in res:
                    continue
                P = ease.inverse(G, lam)
                res[f"{lam:g}"] = float(metrics.list_metrics(ease.ease_lists(P, songs, V, tr.poprank), H)[:, 0].mean())
                del P
                log(f"EASE-20K lambda {lam:g}: {res[f'{lam:g}']:.5f}")
                save_metrics(m)
            del G
            ch["ease20k_lambda"] = float(max(EASE_LAMBDAS, key=lambda l: res[f"{l:g}"]))
        save_metrics(m)
    if "ials" not in ch:
        with Timer(m, "val_ials"):
            res = val.setdefault("ials", {})
            for a in IALS_ALPHAS:
                for reg in IALS_REGS:
                    ials_config(d, tr, m, 128, reg, a, False)
            best128 = max(res.values(), key=lambda x: x["map"])
            ials_config(d, tr, m, 128, best128["reg"], best128["alpha"], True)
            b = max(res.values(), key=lambda x: x["map"])
            ials_config(d, tr, m, 256, b["reg"], b["alpha"], b["logcount"])
            ch["ials"] = max(res.values(), key=lambda x: x["map"])
        save_metrics(m)


def val_is_grid(V, H, tr, m):
    val, ch = m["val"], m["chosen"]
    grid = is_grid(m)
    with Timer(m, "val_is_grid"):
        r = knn.item_scores(tr, V, H, grid, theory_bins=TH_BINS, th_lo=TH_LO, th_w=-TH_LO / TH_BINS)
    save_ap("val", "is_grid", r["ap"])
    means = r["ap"].mean(0)
    val["is_grid"] = {key(c): float(x) for c, x in zip(grid, means)}
    val["is_fill_users"] = {key(c): int((r["nfill"][:, g] > 0).sum()) for g, c in enumerate(grid)}
    best = grid[int(means.argmax())]
    row = [c for c in grid if c[1] == 1]
    col = [c for c in grid if c[0] == 0.5]
    a1 = max(row, key=lambda c: val["is_grid"][key(c)])
    q05 = max(col, key=lambda c: val["is_grid"][key(c)])
    ch.update({"is": list(best), "is_q1": list(a1), "is_a05": list(q05)})
    m["theory_transfer"] = theory_fit(r["th_cnt"], r["th_hit"])
    rng = np.random.default_rng(200)
    picks = [grid[int(r["ap"][rng.integers(0, V.shape[0], V.shape[0])].mean(0).argmax())] for _ in range(200)]
    qs = np.array([p[1] for p in picks])
    al = np.array([p[0] for p in picks])
    pb = {"q_same_share": float((qs == best[1]).mean()),
          "alpha_within_005_share": float((np.abs(al - best[0]) <= 0.05 + 1e-12).mean()),
          "picks": {key(c): int(sum(1 for p in picks if p == c)) for c in set(picks)}}
    pb["stable"] = bool(pb["q_same_share"] >= 0.8 and pb["alpha_within_005_share"] >= 0.8)
    m["params_bootstrap"] = pb
    val["C2b_is_0.15_3"] = val["is_grid"].get(key(PUB_IS))
    log(f"IS best {best}: {means.max():.5f}; (0.15, 3): {val['C2b_is_0.15_3']}")
    save_metrics(m)


def ials_name(f, reg, a, lc):
    return f"f{f}_r{reg:g}_a{a:g}_{'log' if lc else 'bin'}"


def ials_config(d, tr, m, factors, reg, alpha, logcount):
    name = ials_name(factors, reg, alpha, logcount)
    if name in m["val"]["ials"]:
        return
    s = time.time()
    mod = ials.fit(d.train, factors, reg, alpha, logcount)
    fit_s = time.time() - s
    IALSDIR.mkdir(parents=True, exist_ok=True)
    np.save(IALSDIR / f"{name}.npy", mod.item_factors)
    lists = ials.ials_lists(mod, ials.fold_in(mod, d.valid_vis, logcount), d.valid_vis, tr.n > 0, tr.poprank)
    mp = float(metrics.list_metrics(lists, d.valid_hid)[:, 0].mean())
    m["val"]["ials"][name] = {"factors": factors, "reg": reg, "alpha": alpha, "logcount": logcount, "map": mp,
                              "fit_s": round(fit_s, 1), "name": name}
    log(f"iALS {name}: {mp:.5f} (fit {fit_s:.0f} s)")
    save_metrics(m)


def ials_model(d, cfg):
    path = IALSDIR / f"{cfg['name']}.npy"
    if not path.exists():  # a clean clone has results/metrics.json but no data/cache: refit the chosen config
        IALSDIR.mkdir(parents=True, exist_ok=True)
        np.save(path, ials.fit(d.train, cfg["factors"], cfg["reg"], cfg["alpha"], cfg["logcount"]).item_factors)
    Y = np.load(path)
    mod = ials.AlternatingLeastSquares(factors=Y.shape[1], regularization=cfg["reg"], alpha=cfg["alpha"],
                                       num_threads=knn.get_num_threads())
    mod.item_factors = Y
    return mod




def test_users(full: bool) -> np.ndarray:
    perm = np.random.default_rng(2012).permutation(100_000)
    return np.arange(100_000) if full else perm[:20_000]


def ease_songs(name, tr):
    """EASE item sets in popularity order: the 20,000 most popular songs, or the 41,140 with 200 listeners."""
    if name == "ease20k":
        return tr.pop_order[:20_000]
    songs = tr.pop_order[: int((tr.n >= 200).sum())]
    assert songs.size == 41_140 and tr.n[songs].min() >= 200
    return songs


def score_baseline(name, d, tr, m, vis, hid):
    """Lists of a pool baseline on the given users (name: ease20k, ease41k, or an iALS config name)."""
    if name.startswith("ease"):
        lam = m["chosen"][f"{name}_lambda"]
        songs = ease_songs(name, tr)
        dtype = np.float64 if name == "ease20k" else np.dtype(m["ease41k"]["dtype"])
        P = ease.inverse(ease.gram(d.train, songs), lam, dtype)
        return ease.ease_lists(P, songs, vis, tr.poprank)
    cfg = next(c for c in all_ials(m) if c["name"] == name)
    mod = ials_model(d, cfg)
    return ials.ials_lists(mod, ials.fold_in(mod, vis, cfg["logcount"]), vis, tr.n > 0, tr.poprank)


def all_ials(m):
    return list(m.get("val", {}).get("ials", {}).values()) + list(m.get("ials_large", {}).get("val", {}).values())


def pool(m) -> dict:
    """C4's baseline pool with validation mAP; members not yet run are listed as missing."""
    out = {"ease20k": m["val"]["ease20k"][f"{m['chosen']['ease20k_lambda']:g}"]}
    for c in all_ials(m):
        out[c["name"]] = c["map"]
    if "ease41k" in m:
        out["ease41k"] = m["ease41k"]["val"][f"{m['chosen']['ease41k_lambda']:g}"]
    missing = []
    if "ease41k" not in m:
        missing.append("ease41k (A4 b)")
    if not any(c["factors"] >= 512 for c in all_ials(m)):
        missing.append("iALS 512 and 1,024 factors (A6)")
    return {"members": out, "missing": missing}


def part_test(d, tr, m, full: bool):
    split = "e3" if full else "e1"
    users = test_users(full)
    V, H = d.test_vis[users], d.test_hid[users]
    res = m.setdefault(split, {"n_users": int(users.size)})
    arms = res.setdefault("arms", {})
    ch = m["chosen"]
    best, ubest = tuple(ch["is"]), tuple(ch["us"])

    def record(name, per, extra=None):
        save_ap(split, name, per[:, 0])
        arms[name] = {**summary(per), **(extra or {})}

    with Timer(m, f"{split}_popularity"):
        pp = knn.popularity(tr, V, H)
        record("popularity", metrics.list_metrics(pp["lists"], H))
    is_cfgs = list(dict.fromkeys([best, PUB_IS, COSINE] + ([] if full else [tuple(ch["is_q1"]),
                                                                            tuple(ch["is_a05"])])))
    with Timer(m, f"{split}_is"):
        r = knn.item_scores(tr, V, H, is_cfgs, K=1000, mode=1)
        for g, c in enumerate(is_cfgs):
            record(f"is_{key(c)}", metrics.list_metrics(r["lists"][:, g], H),
                   {"fill_users": int((r["nfill"][:, g] > 500).sum())})
        isl = {c: r["lists"][:, g] for g, c in enumerate(is_cfgs)}
        del r
    us_cfgs = list(dict.fromkeys([ubest, PUB_US]))
    with Timer(m, f"{split}_us"):
        r = knn.user_scores(tr, V, H, us_cfgs, K=1000, mode=1)
        for g, c in enumerate(us_cfgs):
            record(f"us_{key(c)}", metrics.list_metrics(r["lists"][:, g], H),
                   {"fill_users": int((r["nfill"][:, g] > 500).sum())})
        usl = {c: r["lists"][:, g] for g, c in enumerate(us_cfgs)}
        del r
    with Timer(m, f"{split}_blends"):
        dr = [aggregate.draws(users, s) for s in SEEDS] if not full else None  # 0.8 GB per seed on E3
        per, maps = blend(isl[PUB_IS], usl[PUB_US], PUB_P, users, H, d.n_songs, dr=dr)
        record("blend_published", per, {"seed_maps": maps, "seed_sd": float(np.std(maps, ddof=1))})
        per, maps = blend(isl[best], usl[ubest], ch["p"], users, H, d.n_songs, dr=dr)
        record("blend_tuned", per, {"seed_maps": maps, "p": ch["p"]})
        if full and (CACHE / "h_cal.npy").exists():
            h_cal = np.load(CACHE / "h_cal.npy")
            rc = knn.item_scores(tr, V, H, [PUB_IS], K=1000, mode=3, h_cal=h_cal)
            record("is_calibrated", metrics.list_metrics(rc["lists"][:, 0], H))
            per, maps = blend(rc["lists"][:, 0], usl[PUB_US], PUB_P, users, H, d.n_songs, dr=dr)
            record("blend_calibrated", per, {"seed_maps": maps})
            del rc
    del isl, usl
    save_metrics(m)

    pl = pool(m) if full else {"members": {"ease20k": m["val"]["ease20k"][f"{ch['ease20k_lambda']:g}"],
                                           ch["ials"]["name"]: ch["ials"]["map"]}, "missing": []}
    names = ["ease20k", ch["ials"]["name"]]
    best_base = max(pl["members"], key=pl["members"].get)
    if best_base not in names:
        names.append(best_base)
    with Timer(m, f"{split}_baselines"):
        for nm in names:
            if nm in arms:
                continue
            record(nm, metrics.list_metrics(score_baseline(nm, d, tr, m, V, H), H))
            save_metrics(m)
    res["pool"] = {**pl, "best": best_base}
    res["comparisons"] = comparisons(split, m, best_base, full)
    save_metrics(m)


def comparisons(split, m, best_base, full):
    ch = m["chosen"]
    a = lambda n: load_ap(split, n)  # noqa: E731
    e = m[split]["arms"]
    isb = f"is_{key(tuple(ch['is']))}"
    pub = f"is_{key(PUB_IS)}"
    out = {}
    out["C3"] = metrics.paired(a(isb), a(f"is_{key(COSINE)}"))
    c4 = metrics.paired(a(isb), a(best_base))
    out["C4"] = {**c4, "reading": metrics.c4_reading(c4, DELTA), "base_score": metrics.base_score(c4),
                 "baseline": best_base}
    out["C5"] = metrics.paired(a("blend_published"), a(pub), seed_var=seed_var(e["blend_published"]["seed_maps"]))
    for n in sorted(set(m[split]["arms"]) - {isb}):
        if n.startswith(("ease", "f")) or n == "popularity":
            out[f"IS*_vs_{n}"] = metrics.paired(a(isb), a(n), n_boot=200)
    out["published_IS_vs_best_baseline"] = metrics.paired(a(pub), a(best_base), n_boot=200)
    out["blend_vs_best_baseline"] = metrics.paired(a("blend_published"), a(best_base), n_boot=200)
    if not full:
        corners = {"cos": a(f"is_{key(COSINE)}"), "asym": a(f"is_{key(tuple(ch['is_q1']))}"),
                   "loc": a(f"is_{key(tuple(ch['is_a05']))}"), "both": a(isb)}
        mm = {k: float(v.mean()) for k, v in corners.items()}
        out["A1"] = {"corners": {"cosine (0.5,1)": mm["cos"], f"asymmetry {ch['is_q1']}": mm["asym"],
                                 f"locality {ch['is_a05']}": mm["loc"], f"both {ch['is']}": mm["both"]},
                     "main_asymmetry": (mm["asym"] - mm["cos"] + mm["both"] - mm["loc"]) / 2,
                     "main_locality": (mm["loc"] - mm["cos"] + mm["both"] - mm["asym"]) / 2,
                     "interaction": (mm["both"] - mm["loc"]) - (mm["asym"] - mm["cos"]),
                     "asymmetry_at_q1": metrics.paired(corners["asym"], corners["cos"], n_boot=200),
                     "locality_at_a05": metrics.paired(corners["loc"], corners["cos"], n_boot=200)}
    if full and "blend_calibrated" in e:
        out["C5_calibrated"] = metrics.paired(a("blend_calibrated"), a("is_calibrated"),
                                              seed_var=seed_var(e["blend_calibrated"]["seed_maps"]))
    return out




def part_e2(d, tr, m):
    with Timer(m, "e2_split"):
        ho, sample = data.hv_split(d.train)
        trh = data.make_train(ho.train)
        V, H = ho.vis[sample], ho.hid[sample]
        uid = ho.users[sample]
    res = m.setdefault("e2", {"n_users": int(sample.size), "n_train_users": int(ho.train.shape[0])})
    arms = res.setdefault("arms", {})
    with Timer(m, "e2_popularity"):
        ap = knn.popularity(trh, V, H)["ap"]
        save_ap("e2", "popularity", ap)
        arms["popularity"] = float(ap.mean())
    with Timer(m, "e2_is"):
        r = knn.item_scores(trh, V, H, SOURCE_SWEEP)
        for g, c in enumerate(SOURCE_SWEEP):
            save_ap("e2", f"is_{key(c)}", r["ap"][:, g])
            arms[f"is_{key(c)}"] = float(r["ap"][:, g].mean())
        isl = knn.item_scores(trh, V, H, [PUB_IS], K=1000, mode=1)["lists"][:, 0]
    save_metrics(m)
    with Timer(m, "e2_us_blend"):
        r = knn.user_scores(trh, V, H, [PUB_US], K=1000, mode=1)
        save_ap("e2", f"us_{key(PUB_US)}", r["ap"][:, 0])
        arms[f"us_{key(PUB_US)}"] = float(r["ap"][:, 0].mean())
        per, maps = blend(isl, r["lists"][:, 0], PUB_P, uid, H, d.n_songs)
        save_ap("e2", "blend_published", per[:, 0])
        arms["blend_published"] = float(per[:, 0].mean())
        res["blend_seed_maps"] = maps
    hist = np.diff(V.indptr) + np.diff(H.indptr)
    short = hist <= 106
    res["short_users"] = int(short.sum())
    res["arms_short"] = {n: float(load_ap("e2", n)[short].mean()) for n in arms}
    gain = load_ap("e2", f"is_{key((0.0, 3))}") - load_ap("e2", f"is_{key((0.0, 1))}")
    res["C"] = {
        "C1a": arms["popularity"], "C1b": arms[f"is_{key((0.0, 3))}"], "C1c": arms[f"is_{key(COSINE)}"],
        "C1d": arms[f"is_{key(PUB_IS)}"], "C1e": arms["blend_published"], "C1f": float(gain.mean()),
    }
    res["C1f_interval"] = metrics.paired(load_ap("e2", f"is_{key((0.0, 3))}"), load_ap("e2", f"is_{key((0.0, 1))}"))
    save_metrics(m)




def part_calib(d, tr, m):
    with Timer(m, "calib_h"):
        users, vis, hid = data.calibration_users(d.train)
        r = knn.item_scores(tr, vis, hid, [PUB_IS], mode=2, skip=users)
        sums = np.bincount(hid.indices, weights=r["hscore"], minlength=d.n_songs)
        cnts = np.bincount(hid.indices, minlength=d.n_songs)
        h = np.full(d.n_songs, np.nan)
        h[cnts > 0] = sums[cnts > 0] / cnts[cnts > 0]
        np.save(CACHE / "h_cal.npy", h)
    m["calibration"] = {"users": int(users.size), "positive_pairs": int(hid.nnz), "songs_with_h": int((cnts > 0).sum()),
                        "h_median": float(np.nanmedian(h)), "h_mean": float(np.nanmean(h))}
    save_metrics(m)


def ensure_e1(d, tr, m):
    """The per-user AP of E1 lives in data/cache; rebuild it when a clean clone runs a later part."""
    if not (APDIR / f"e1__is_{key(tuple(m['chosen']['is']))}.npy").exists():
        part_test(d, tr, m, False)


def part_ease41k(d, tr, m):
    ensure_e1(d, tr, m)
    songs = ease_songs("ease41k", tr)
    need64 = 41_140**2 * (4 + 8) / 2**30 + 3.0  # float32 Gram, its float64 copy, scoring batches
    free = free_ram_gb()
    dtype = np.float64 if free >= need64 else np.float32
    out = m.setdefault("ease41k", {"dtype": np.dtype(dtype).name, "free_ram_gb": round(free, 1), "val": {}})
    with Timer(m, "ease41k_val"):
        if dtype == np.float32:
            out["float32_check"] = float32_check(d, tr)
        G = ease.gram(d.train, songs)
        for lam in EASE41_LAMBDAS:
            P = ease.inverse(G, lam, dtype)
            out["val"][f"{lam:g}"] = float(metrics.list_metrics(
                ease.ease_lists(P, songs, d.valid_vis, tr.poprank), d.valid_hid)[:, 0].mean())
            log(f"EASE-41K lambda {lam:g}: {out['val'][f'{lam:g}']:.5f}")
            del P
            save_metrics(m)
        del G
    m["chosen"]["ease41k_lambda"] = float(max(EASE41_LAMBDAS, key=lambda l: out["val"][f"{l:g}"]))
    with Timer(m, "ease41k_e1"):
        users = test_users(False)
        lists = score_baseline("ease41k", d, tr, m, d.test_vis[users], d.test_hid[users])
        per = metrics.list_metrics(lists, d.test_hid[users])
        save_ap("e1", "ease41k", per[:, 0])
        m["e1"]["arms"]["ease41k"] = summary(per)
        isb = load_ap("e1", f"is_{key(tuple(m['chosen']['is']))}")
        out["e1_IS*_minus_ease41k"] = metrics.paired(isb, per[:, 0])
        out["e1_ease41k_minus_ease20k"] = metrics.paired(per[:, 0], load_ap("e1", "ease20k"))
    save_metrics(m)


def float32_check(d, tr):
    """EASE on the 5,000 most popular songs in float32 and float64: P agreement and validation mAP."""
    songs = tr.pop_order[:5_000]
    G = ease.gram(d.train, songs)
    lam = 400.0
    p64, p32 = ease.inverse(G, lam), ease.inverse(G, lam, np.float32)
    l64 = ease.ease_lists(p64, songs, d.valid_vis, tr.poprank)
    l32 = ease.ease_lists(p32, songs, d.valid_vis, tr.poprank)
    a64 = metrics.list_metrics(l64, d.valid_hid)[:, 0]
    a32 = metrics.list_metrics(l32, d.valid_hid)[:, 0]
    return {"max_rel_err_P": float(np.abs(p32 - p64).max() / np.abs(p64).max()),
            "identical_lists_share": float((l64 == l32).all(1).mean()),
            "map64": float(a64.mean()), "map32": float(a32.mean()), "lambda": lam}


def part_ials_large(d, tr, m):
    ensure_e1(d, tr, m)
    b = max(m["val"]["ials"].values(), key=lambda x: x["map"])
    out = m.setdefault("ials_large", {"val": {}})
    for f in (512, 1024):
        with Timer(m, f"ials_{f}"):
            name = ials_name(f, b["reg"], b["alpha"], b["logcount"])
            s = time.time()
            mod = ials.fit(d.train, f, b["reg"], b["alpha"], b["logcount"])
            fit_s = time.time() - s
            np.save(IALSDIR / f"{name}.npy", mod.item_factors)
            lists = ials.ials_lists(mod, ials.fold_in(mod, d.valid_vis, b["logcount"]), d.valid_vis, tr.n > 0,
                                    tr.poprank)
            mp = float(metrics.list_metrics(lists, d.valid_hid)[:, 0].mean())
            out["val"][name] = {"factors": f, "reg": b["reg"], "alpha": b["alpha"], "logcount": b["logcount"],
                                "map": mp, "fit_s": round(fit_s, 1), "name": name}
            users = test_users(False)
            lists = ials.ials_lists(mod, ials.fold_in(mod, d.test_vis[users], b["logcount"]), d.test_vis[users],
                                    tr.n > 0, tr.poprank)
            per = metrics.list_metrics(lists, d.test_hid[users])
            save_ap("e1", name, per[:, 0])
            m["e1"]["arms"][name] = summary(per)
            out[f"e1_IS*_minus_{name}"] = metrics.paired(load_ap("e1", f"is_{key(tuple(m['chosen']['is']))}"),
                                                         per[:, 0])
            save_metrics(m)




def method_only():
    t0 = time.time()
    fetch.main()
    tf = time.time()
    d = data.load()
    tr = data.make_train(d.train)
    tl = time.time()
    grid = is_grid(load_metrics())
    r = knn.item_scores(tr, d.valid_vis, d.valid_hid, grid)
    best = grid[int(r["ap"].mean(0).argmax())]
    t1 = time.time()
    V, H = d.test_vis, d.test_hid
    cfgs = list(dict.fromkeys([best, PUB_IS]))
    ri = knn.item_scores(tr, V, H, cfgs, K=1000, mode=1)
    ru = knn.user_scores(tr, V, H, [PUB_US], K=1000, mode=1)
    g_pub = cfgs.index(PUB_IS)
    per, maps = blend(ri["lists"][:, g_pub], ru["lists"][:, 0], PUB_P, np.arange(V.shape[0]), H, d.n_songs)
    wall = time.time() - t0
    arms = {f"is_{key(best)}": metrics.list_metrics(ri["lists"][:, 0], H),
            f"is_{key(PUB_IS)}": metrics.list_metrics(ri["lists"][:, g_pub], H),
            f"us_{key(PUB_US)}": metrics.list_metrics(ru["lists"][:, 0], H), "blend_published": per}
    for n, a in arms.items():
        save_ap("e3", n, a[:, 0])
    out = {"grid_size": len(grid), "is_best": list(best), "val_is_best": float(r["ap"].mean(0).max()),
           "arms": {n: summary(a) for n, a in arms.items()}, "seed_maps": maps,
           "C5": metrics.paired(per[:, 0], arms[f"is_{key(PUB_IS)}"][:, 0], seed_var=seed_var(maps)),
           "wall_s_total": round(wall, 1), "wall_s_validation": round(t1 - t0, 1),
           "wall_s_fetch": round(tf - t0, 1), "wall_s_load": round(tl - tf, 1), "hardware": hardware()}
    # 8 threads is the plan's COST definition; other counts (the rubric's 4-thread stand-in) are kept beside it
    n = knn.get_num_threads()
    name = "method_only" if n == 8 else f"method_only_threads{n}"
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=1, default=float))
    m = load_metrics()
    m[name] = out
    save_metrics(m)
    log(f"method only ({n} threads): {wall / 60:.1f} min, blend {out['arms']['blend_published']['map500']:.5f}")


def calib_support():
    """Positive pairs behind A5's h_i per song, and the share of hidden test entries on thinly supported songs."""
    d = data.load()
    _, _, hid = data.calibration_users(d.train)
    cnt = np.bincount(hid.indices, minlength=d.n_songs)
    share = np.bincount(d.test_hid.indices, minlength=d.n_songs) / d.test_hid.nnz
    few = (cnt > 0) & (cnt < 5)
    m = load_metrics()
    m["calibration_support"] = {
        "songs_with_h": int((cnt > 0).sum()), "songs_one_pair": int((cnt == 1).sum()),
        "songs_under_5_pairs": int(few.sum()), "test_hidden_share_no_h": float(share[cnt == 0].sum()),
        "test_hidden_share_one_pair": float(share[cnt == 1].sum()), "test_hidden_share_under_5_pairs": float(share[few].sum())}
    save_metrics(m)
    log(f"calibration support: {m['calibration_support']}")




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["timing", "val", "e1", "e2", "calib", "ease41k", "ials_large", "e3"])
    ap.add_argument("--full-test", action="store_true")
    ap.add_argument("--method-only", action="store_true")
    ap.add_argument("--calib-support", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.method_only:
        return method_only()
    if a.calib_support:
        return calib_support()
    parts = [a.part] if a.part else (["calib", "ease41k", "ials_large", "e3"] if a.full_test
                                     else ["timing", "val", "e1", "e2"])
    m = load_metrics()
    m["hardware"] = hardware()
    d = data.load()
    tr = data.make_train(d.train)
    fns = {"timing": part_timing, "val": part_val, "e1": lambda d, tr, m: part_test(d, tr, m, False),
           "e2": part_e2, "calib": part_calib, "ease41k": part_ease41k, "ials_large": part_ials_large,
           "e3": lambda d, tr, m: part_test(d, tr, m, True)}
    for p in parts:
        with Timer(m, f"part_{p}"):
            fns[p](d, tr, m)
        save_metrics(m)
    from .report import write_report

    write_report(m)


if __name__ == "__main__":
    main()
