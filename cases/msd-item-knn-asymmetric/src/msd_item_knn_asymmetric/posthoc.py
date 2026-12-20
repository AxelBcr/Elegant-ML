"""Post hoc iALS runs after the independent verified pass of 2026-12-17, outside the pre-set plan.

    python -m msd_item_knn_asymmetric.posthoc tune             # 512 factors: alpha past 51 at reg 1, then reg at that alpha
    python -m msd_item_knn_asymmetric.posthoc fit 2048 2012    # one factor count and seed: validation and all test users
    python -m msd_item_knn_asymmetric.posthoc report           # IS (alpha*, q*) minus iALS per factor count, seeds pooled

Results go to results/posthoc_ials_xl.json, apart from results/metrics.json; every step skips the work the file
already holds, so a rerun resumes. Tuning rule, fixed before these runs: on the 10,000 validation users, alpha over
51, 100, 200 at reg 1, doubled past the top while the top wins (at most twice); then reg over 0.1, 0.3, 1, 3 at the
chosen alpha, extended by a factor 3 past whichever end wins (at most twice); the larger factor counts reuse the
chosen pair. Users are folded in with the exact float64 user step (`ials.fold_in_exact`).
"""

import argparse
import json
import time

import numpy as np

from . import data, ials, knn, metrics
from .data import log
from .run import RESULTS, hardware, key, load_ap, load_metrics, save_ap, seed_var, summary

OUT = RESULTS / "posthoc_ials_xl.json"
LABEL = "post hoc: run after the verified pass of 2026-12-17, outside the pre-set plan; the verified scores stay as set"
TUNE_F = 512
ALPHAS = [51.0, 100.0, 200.0]
REGS = [0.1, 0.3, 1.0, 3.0]
SEEDS = [2012, 2013, 2014]
MAX_EXT = 2


def load() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {"label": LABEL}


def save(r: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(r, indent=1, default=float))


def peak_rss_gb():
    try:
        import resource
    except ImportError:  # Windows: no getrusage
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)


def name(f, reg, alpha, seed) -> str:
    return f"f{f}_r{reg:g}_a{alpha:g}_s{seed}"


def evaluate(tr, mod, vis, hid):
    """Per-user metrics with the exact fold-in; seconds for the fold-in and for the ranking."""
    s = time.time()
    U = ials.fold_in_exact(mod, vis)
    t = time.time()
    per = metrics.list_metrics(ials.ials_lists(mod, U, vis, tr.n > 0, tr.poprank), hid)
    return per, round(t - s, 1), round(time.time() - t, 1)


def fit(d, f, reg, alpha, seed):
    s = time.time()
    mod = ials.fit(d.train, f, reg, alpha, seed=seed, limit_all_blas=False)
    return mod, round(time.time() - s, 1)


def step_tune(d, tr, r):
    t = r.setdefault("tune", {})

    def val_map(alpha, reg):
        n = name(TUNE_F, reg, alpha, SEEDS[0])
        if n not in t:
            mod, fit_s = fit(d, TUNE_F, reg, alpha, SEEDS[0])
            per, fold_s, rank_s = evaluate(tr, mod, d.valid_vis, d.valid_hid)
            t[n] = {"factors": TUNE_F, "reg": reg, "alpha": alpha, "seed": SEEDS[0], "val_map": float(per[:, 0].mean()),
                    "fit_s": fit_s, "fold_s": fold_s, "rank_s": rank_s, "peak_rss_gb": peak_rss_gb()}
            log(f"tune {n}: {t[n]['val_map']:.5f} (fit {fit_s:.0f} s)")
            save(r)
        return t[n]["val_map"]

    alphas = list(ALPHAS)
    while True:
        a = max(alphas, key=lambda x: val_map(x, 1.0))
        if a != alphas[-1] or len(alphas) == len(ALPHAS) + MAX_EXT:
            break
        alphas.append(2 * alphas[-1])
    regs = list(REGS)
    while True:
        g = max(regs, key=lambda x: val_map(a, x))
        if len(regs) == len(REGS) + MAX_EXT or g not in (regs[0], regs[-1]):
            break
        if g == regs[0]:
            regs.insert(0, regs[0] / 3)
        else:
            regs.append(regs[-1] * 3)
    preset = load_metrics()["ials_large"]["val"]["f512_r1_a51_bin"]["map"]
    r["chosen"] = {"alpha": a, "reg": g, "val_map": val_map(a, g), "alphas_tried": alphas, "regs_tried": regs,
                   "same_config_as_preset_512": {"preset_val_map": preset, "posthoc_val_map": val_map(51.0, 1.0)}}
    log(f"chosen alpha {a:g}, reg {g:g}: {r['chosen']['val_map']:.5f}")
    save(r)


def step_fit(d, tr, r, f, seed):
    ch = r["chosen"]
    n = name(f, ch["reg"], ch["alpha"], seed)
    fits = r.setdefault("fits", {})
    if n in fits:
        return
    mod, fit_s = fit(d, f, ch["reg"], ch["alpha"], seed)
    pv, fold_v, rank_v = evaluate(tr, mod, d.valid_vis, d.valid_hid)
    pt, fold_t, rank_t = evaluate(tr, mod, d.test_vis, d.test_hid)
    save_ap("e3", f"posthoc_{n}", pt[:, 0])
    fits[n] = {"factors": f, "seed": seed, "reg": ch["reg"], "alpha": ch["alpha"], "val_map": float(pv[:, 0].mean()),
               "e3": summary(pt), "fit_s": fit_s, "fold_s": fold_v + fold_t, "rank_s": rank_v + rank_t,
               "peak_rss_gb": peak_rss_gb(), "hardware": hardware()}
    log(f"fit {n}: validation {fits[n]['val_map']:.5f}, E3 {fits[n]['e3']['map500']:.5f} (fit {fit_s:.0f} s)")
    save(r)


def is_star_e3(m):
    """Per-user AP of IS (alpha*, q*) on all test users, from the method-only run when present."""
    best = tuple(m["chosen"]["is"])
    try:
        return load_ap("e3", f"is_{key(best)}")
    except FileNotFoundError:
        d = data.load()
        ap = knn.item_scores(data.make_train(d.train), d.test_vis, d.test_hid, [best])["ap"][:, 0]
        save_ap("e3", f"is_{key(best)}", ap)
        return ap


def step_report(r):
    m = load_metrics()
    is_ap = is_star_e3(m)
    by_f = {}
    for n, c in r.get("fits", {}).items():
        by_f.setdefault(c["factors"], []).append(n)
    comp = dict(r.get("compare", {}))
    for f, names in sorted(by_f.items()):
        have = []
        for n in names:
            try:
                have.append(load_ap("e3", f"posthoc_{n}"))
            except FileNotFoundError:
                pass
        if not have:  # fitted on an earlier pod, whose per-user vectors were not carried over: keep its comparison
            continue
        if len(have) != len(names):
            raise FileNotFoundError(f"per-user vectors for {len(names) - len(have)} of {len(names)} fits at {f} factors")
        maps = [r["fits"][n]["e3"]["map500"] for n in names]
        ap = np.mean(have, axis=0)
        p = metrics.paired(is_ap, ap, seed_var=seed_var(maps) if len(maps) > 1 else 0.0)
        comp[str(f)] = {"seeds": [r["fits"][n]["seed"] for n in names], "e3_maps": maps, "e3_map_mean": float(ap.mean()),
                        "val_maps": [r["fits"][n]["val_map"] for n in names], "IS_minus_iALS": p,
                        "reading": metrics.c4_reading(p), "base_score": metrics.base_score(p)}
    r["compare"] = comp
    members = {"ease41k": m["ease41k"]["val"][f"{m['chosen']['ease41k_lambda']:g}"]}
    members.update({k: float(np.mean(v["val_maps"])) for k, v in ((f"ials_{f}", c) for f, c in comp.items())})
    best = max(members, key=members.get)
    r["pool_with_posthoc"] = {"validation_maps": members, "best": best,
                              "reading": "C4 unchanged" if best == "ease41k" else comp[best[5:]]["reading"]}
    save(r)
    log(f"report: {json.dumps(comp, default=float)[:400]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tune", "fit", "report"])
    ap.add_argument("factors", nargs="?", type=int)
    ap.add_argument("seed", nargs="?", type=int)
    a = ap.parse_args()
    r = load()
    r.setdefault("hardware", hardware())
    if a.step == "report":
        return step_report(r)
    d = data.load()
    tr = data.make_train(d.train)
    if a.step == "tune":
        step_tune(d, tr, r)
    else:
        step_fit(d, tr, r, a.factors, a.seed)


if __name__ == "__main__":
    main()
