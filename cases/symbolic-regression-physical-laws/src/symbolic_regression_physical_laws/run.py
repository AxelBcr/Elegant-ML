"""Main comparison (--part base), short ablations (--part short: A1, A2, A7, A8, A9, A10, A11, A12) and long ablations
(--part a3, a4, a5, a6). Fits are cached in data/runs/<part>/ (ignored by git); summaries go to results/.
"""

import argparse
import json
import os
import platform
import time
import warnings
from importlib import metadata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sympy as sp  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from . import baselines, data, exact, laws, srbench_ref, stats  # noqa: E402
from .baselines import clip  # noqa: E402
from .data import NOISES  # noqa: E402
from .fetch import CASE, DATA  # noqa: E402

RES = CASE / "results"
RUNS = DATA / "runs"
LAWS = laws.subset()
E = len(LAWS)
SEEDS = (0, 1)
WORKERS = 8
_CELLS, _CACHE = {}, []


def cache():
    if not _CACHE:
        _CACHE.append(exact.ScoreCache(DATA / "cache" / "scores.json"))
    return _CACHE[0]


def cell(e, s):
    if (e, s) not in _CELLS:
        _CELLS[(e, s)] = data.cell(LAWS[e], e, s)
    return _CELLS[(e, s)]


def run_info(steps):
    pk = ("pysr", "juliacall", "numpy", "pandas", "scipy", "scikit-learn", "sympy", "gplearn", "joblib")
    return {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(), "versions": {p: metadata.version(p) for p in pk},
            "cpu_lock": os.environ.get("CPU_LOCK", "not held; machine shared with other runs, times are upper bounds"),
            "julia_threads": os.environ.get("PYTHON_JULIACALL_THREADS"), "worker_processes": WORKERS,
            "date": time.strftime("%Y-%m-%d %H:%M"), "step_seconds": {k: round(v, 1) for k, v in steps.items()}}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


def pysr_grid(part, specs, **fitkw):
    """specs: list of (e, gamma, s, X, y); one search each, run in order and cached per cell."""
    d = RUNS / part / "fits"
    d.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for e, g, s, X, y in specs:
        p = d / f"{e}_{g}_{s}.json"
        if p.exists():
            out[(e, g, s)] = json.loads(p.read_text())
        else:
            todo.append((p, e, g, s, X, y))
    if todo:
        from . import pysr_arm

        t0 = time.perf_counter()
        rng = np.random.default_rng(0)
        Xw = rng.uniform(1, 2, size=(200, 2))
        pysr_arm.fit(Xw, Xw[:, 0] * Xw[:, 1], seed=0, timeout=10.0)
        print(f"warm-up search (compile): {time.perf_counter() - t0:.1f} s", flush=True)
        for i, (p, e, g, s, X, y) in enumerate(todo):
            r = pysr_arm.fit(X, y, seed=1000 * e + s, **fitkw)
            p.write_text(json.dumps(r))
            out[(e, g, s)] = r
            print(f"[{part} {i + 1}/{len(todo)}] {laws.short(LAWS[e].name)} gamma={g} seed={s} "
                  f"{r['wall']:.1f} s cpu {r['cpu']:.0f} s early={r['early_stop']} {r['front'][r['chosen']]['equation']}",
                  flush=True)
    return out


def base_specs():
    return [(e, g, s, cell(e, s).X, cell(e, s).y_noisy(g)) for e in range(E) for s in SEEDS for g in NOISES]


def score(items):
    """items: dicts with e, s and formula. Adds in-range and extrapolation R2, the numeric check and the symbolic
    check (in WORKERS processes, cached)."""
    for it in items:
        c, law = cell(it["e"], it["s"]), LAWS[it["e"]]
        try:
            it["r2_in"] = exact.r2(c.yte, exact.evaluate(it["formula"], c.Xte))
            it["r2_ext"] = exact.r2(c.yext, exact.evaluate(it["formula"], c.Xext))
            P = exact.numeric_points(law, it["e"])
            it["numeric_hit"], it["numeric_dev"] = exact.numeric_check(law.f(P), exact.evaluate(it["formula"], P))
        except Exception as ex:  # an unparsable formula is a miss with no scores
            it.update(r2_in=-np.inf, r2_ext=-np.inf, numeric_hit=False, numeric_dev=np.inf, error=str(ex)[:200])
        it["clipped"] = clip(it["r2_ext"])
    res = cache().score([(it["formula"], LAWS[it["e"]].name, it["r2_in"]) for it in items], WORKERS)
    for it, r in zip(items, res):
        it.update(hit=r["hit"], strict=r["strict"], score_timeout=bool(r.get("timeout", False)),
                  simplified=r.get("simplified"))
    return items


def selected_rows(fits, arm="PySR"):
    rows = []
    for (e, g, s), r in sorted(fits.items()):
        m = r["front"][r["chosen"]]
        rows.append({"e": e, "s": s, "law": LAWS[e].name, "gamma": g, "seed": s, "arm": arm, "formula": m["equation"],
                     "complexity": m["complexity"], "wall": r["wall"], "cpu": r.get("cpu"), "early_stop": r["early_stop"]})
    return score(rows)


def per_law(df, arm, col, g, laws_=None):
    sub = df[(df.arm == arm) & np.isclose(df.gamma, g)]
    v = sub.groupby("e")[col].mean().reindex(range(E))
    return v.to_numpy(float) if laws_ is None else v.reindex(laws_).to_numpy(float)


def recovery(df, arm="PySR", col="hit", laws_=None, lo=0.0, hi=0.1):
    r = {g: per_law(df, arm, col, g, laws_) for g in NOISES if (df.arm == arm).any()
         and np.isclose(df[df.arm == arm].gamma, g).any()}
    out = {f"R({g})": stats.boot_mean(v) for g, v in r.items()}
    if lo in r and hi in r:
        out[f"D({lo}->{hi})"] = stats.boot_mean(r[lo] - r[hi])
    return out


def delta_ext(df, a, b, g, col="clipped", laws_=None):
    return per_law(df, a, col, g, laws_) - per_law(df, b, col, g, laws_)


def claims(df, audit_laws):
    r = {g: per_law(df, "PySR", "hit", g) for g in NOISES}
    seeds = {f"seed {s}": float(np.mean([df[(df.arm == "PySR") & (df.e == e) & (df.seed == s) & (df.gamma == 0)].hit.mean()
                                         - df[(df.arm == "PySR") & (df.e == e) & (df.seed == s)
                                              & np.isclose(df.gamma, 0.1)].hit.mean() for e in range(E)]))
             for s in SEEDS}
    c1 = stats.boot_mean(r[0.0])
    c2 = {**stats.boot_mean(r[0.0] - r[0.1]), **stats.paired_tests(r[0.0] - r[0.1]), "per_seed": seeds}
    c2b = {**stats.boot_mean(r[0.0] - r[0.01]), **stats.paired_tests(r[0.0] - r[0.01])}
    c3 = stats.boot_mean(delta_ext(df, "PySR", "Best-ML", 0.0))
    c3b = stats.boot_mean(delta_ext(df, "PySR", "LogLin", 0.0))
    c3_01 = stats.boot_mean(delta_ext(df, "PySR", "Best-ML", 0.1))
    c4 = stats.boot_mean(delta_ext(df, "PySR", "Best-ML", 0.0) - delta_ext(df, "PySR", "Best-ML", 0.1))
    out = {
        "C1": {**c1, "threshold": 0.59, "match": c1["est"] >= 0.59},
        "C2": {**c2, "match": c2["est"] >= 0.25 and c2["lo"] > 0},
        "C2b": c2b,
        "C3": {**c3, "match": c3["lo"] > 0},
        "C3b": {**c3b, "reading": "beats" if c3b["lo"] > 0 else "loses" if c3b["hi"] < 0 else "ties"},
        "C3_at_0.1": c3_01,
        "C4": {**c4, "match": c4["lo"] > 0},
        "R": {str(g): stats.boot_mean(v) for g, v in r.items()},
    }
    ext = {}
    for arm in ("PySR", "Best-ML", "GBM", "MLP", "LogLin"):
        for g in NOISES:
            sub = df[(df.arm == arm) & np.isclose(df.gamma, g)]
            ext[f"{arm}|{g}"] = {"median_r2_ext": float(sub.r2_ext.median()), "share_r2_ext_0.99": float((sub.r2_ext >= 0.99).mean()),
                                 "median_r2_in": float(sub.r2_in.median()), "mean_clipped": float(sub.clipped.mean())}
    out["P_and_extrapolation"] = ext
    keep = [e for e in range(E) if LAWS[e].name not in audit_laws]
    out["without_audit_laws"] = {"laws": len(keep), **recovery(df, laws_=keep)}
    t = out
    if t["C2"]["lo"] <= 0 or t["C1"]["est"] < 0.40 or t["C3"]["hi"] < 0:
        verdict = "not-reproduced"
    elif t["C1"]["match"] and t["C2"]["match"] and t["C3"]["match"]:
        verdict = "reproduced"
    else:
        verdict = "partly-reproduced"
    if c3["hi"] < 0 or c3b["hi"] < 0:
        base = 0
    elif c3["lo"] > 0 and c3b["lo"] > 0 and c3_01["lo"] > 0:
        base = 2
    else:
        base = 1
    out["verdict"], out["BASE_verified"] = verdict, base
    return out


def scorer_audit():
    rows = []
    for e, law in enumerate(LAWS):
        for form, f in exact.audit_forms(law).items():
            rows.append({"e": e, "s": 0, "law": law.name, "form": form, "formula": f})
    score(rows)
    df = pd.DataFrame(rows)[["law", "form", "formula", "r2_in", "numeric_hit", "hit", "strict", "simplified"]]
    df.to_csv(RES / "scorer_audit.csv", index=False)
    return df, sorted(df[~df.hit].law.unique())


def baseline_rows(part, **kw):
    p = RUNS / part / "baselines.json"
    if p.exists():
        return json.loads(p.read_text())
    gammas = kw.pop("gammas", NOISES)
    jobs = Parallel(n_jobs=WORKERS, backend="loky")(delayed(baselines.job)(e, g, **kw) for e in range(E) for g in gammas)
    rows = [r for j in jobs for r in j]
    for r in rows:
        r["law"] = LAWS[r["e"]].name
    write_json(p, rows)
    return rows


def part_base():
    steps, t = {}, time.perf_counter()
    max_err = max(data.table(law)[2] for law in LAWS)
    counts, eligible, drawn = laws.subset_rule()
    assert drawn == list(laws.SUBSET)
    steps["data checks and subset rule"] = time.perf_counter() - t
    t = time.perf_counter()
    audit, audit_laws = scorer_audit()
    steps["scorer audit"] = time.perf_counter() - t
    t = time.perf_counter()
    df_srb = srbench_ref.runs()
    srb = {"R0": srbench_ref.r0(df_srb), "R1": srbench_ref.r1(df_srb), "C2_paired": srbench_ref.paired_drop(df_srb)}
    steps["SRBench rescoring"] = time.perf_counter() - t
    t = time.perf_counter()
    brows = baseline_rows("base")
    steps["baselines (48 jobs on 8 processes)"] = time.perf_counter() - t
    t = time.perf_counter()
    fits = pysr_grid("base", base_specs())
    steps["PySR searches (96)"] = time.perf_counter() - t
    t = time.perf_counter()
    prows = selected_rows(fits)
    ll = [dict(r) for r in brows if r["arm"] == "LogLin"]
    llsc = score([{"e": r["e"], "s": r["seed"], "formula": r["formula"]} for r in ll])
    for r, sc in zip(ll, llsc):
        r.update(hit=sc["hit"], strict=sc["strict"], numeric_hit=sc["numeric_hit"])
    steps["scoring"] = time.perf_counter() - t
    df = pd.DataFrame(prows + [r for r in brows if r["arm"] != "LogLin"] + ll)
    df.drop(columns=["s"], errors="ignore").to_csv(RES / "cells.csv", index=False)
    fronts = [{"law": LAWS[e].name, "gamma": g, "seed": s, "chosen": i == r["chosen"], **m}
              for (e, g, s), r in sorted(fits.items()) for i, m in enumerate(r["front"])]
    (RES / "fronts").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fronts).to_csv(RES / "fronts" / "base.csv", index=False)
    cl = claims(df, audit_laws)
    figures(df, srb)
    walls, cpus = df[df.arm == "PySR"].wall, df[df.arm == "PySR"].cpu
    out = {"run_info": run_info(steps), "data": {"max_formula_error_rms": max_err, "subset_counts": counts},
           "srbench": srb, "scorer_audit": {"laws_missed": audit_laws, "forms_scored": len(audit)},
           "pysr_fits": {"wall_median": float(walls.median()), "wall_max": float(walls.max()),
                         "cpu_s_median": float(cpus.median()), "cpu_s_min": float(cpus.min()),
                         "cpu_s_median_timeout_fits": float(cpus[~df[df.arm == "PySR"].early_stop.astype(bool)].median()),
                         "early_stops": int(df[df.arm == "PySR"].early_stop.sum()),
                         "score_timeouts": int(df[df.arm == "PySR"].score_timeout.sum())},
           "claims": cl}
    write_json(RES / "metrics.json", out)
    print(json.dumps({k: cl[k] for k in ("C1", "C2", "C3", "C3b", "C4", "verdict", "BASE_verified")}, indent=1,
                     default=float))


def figures(df, srb):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    xs = np.arange(len(NOISES))
    r = [df[(df.arm == "PySR") & np.isclose(df.gamma, g)].groupby("e").hit.mean().mean() for g in NOISES]
    ax.plot(xs, r, "o-", color="k", lw=2, label="PySR (this case)")
    for m in ("AIFeynman", "GP-GOMEA", "Operon", "DSR", "gplearn"):
        ax.plot(xs, [srb["R1"][f"{m}|{g}"]["rate"] for g in NOISES], ".--", lw=1, label=f"{m} (SRBench runs)")
    ax.set_xticks(xs, [str(g) for g in NOISES])
    ax.set_xlabel("target noise gamma (share of RMS)")
    ax.set_ylabel("exact recovery rate, 16 laws")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "recovery.png", dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, g in zip(axes, (0.0, 0.1)):
        for k, (arm, mk) in enumerate((("PySR", "o"), ("Best-ML", "s"), ("LogLin", "^"))):
            v = per_law(df, arm, "clipped", g)
            ax.plot(np.arange(E) + (k - 1) * 0.2, v, mk, ms=5, label=arm)
        ax.set_xticks(range(E), [laws.short(law.name) for law in LAWS], rotation=90, fontsize=7)
        ax.set_title(f"gamma = {g}", fontsize=9)
        ax.axhline(0, color="grey", lw=0.5)
    axes[0].set_ylabel("extrapolation R2, clipped at -1")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "extrapolation.png", dpi=120)
    plt.close(fig)


def load_base():
    fits = pysr_grid("base", [(e, g, s, None, None) for e in range(E) for s in SEEDS for g in NOISES])
    return fits, pd.read_csv(RES / "cells.csv"), baseline_rows("base")


def n_constants(eq):
    return len(sp.parse_expr(eq, local_dict=exact.xsyms(4)).atoms(sp.Float))


def bic_index(front, n=1000):
    """A2: the member minimising N ln(loss) + (k + 1) ln N, k its number of numeric constants."""
    b = [n * np.log(max(m["loss"], 1e-300)) + (n_constants(m["equation"]) + 1) * np.log(n) for m in front]
    return int(np.argmin(b))


def part_short():
    steps, t = {}, time.perf_counter()
    fits, df, brows = load_base()
    out = {}
    members = []
    for (e, g, s), r in sorted(fits.items()):
        P = exact.numeric_points(LAWS[e], e)
        fP = LAWS[e].f(P)
        for i, m in enumerate(r["front"]):
            try:
                ok, dev = exact.numeric_check(fP, exact.evaluate(m["equation"], P), tol=1e-2)
            except Exception:
                ok, dev = False, np.inf
            members.append({"e": e, "gamma": g, "seed": s, "s": s, "i": i, "formula": m["equation"], "screen": ok,
                            "dev": dev, "chosen": i == r["chosen"]})
    surv = score([dict(e=m["e"], s=m["s"], formula=m["formula"]) for m in members if m["screen"]])
    it = iter(surv)
    for m in members:
        m["hit"] = next(it)["hit"] if m["screen"] else False
    mem = pd.DataFrame(members)
    front = mem.groupby(["e", "gamma", "seed"]).hit.max().reset_index().assign(arm="PySR-front")
    out["A1"] = {"recovery": recovery(front, arm="PySR-front"),
                 "selection_misses": int(((front.hit.values) & ~df[df.arm == "PySR"].sort_values(
                     ["e", "gamma", "seed"]).hit.values.astype(bool)).sum()),
                 "screened_members": int(mem.screen.sum()), "members": len(mem)}
    steps["A1"] = time.perf_counter() - t
    t = time.perf_counter()
    bic_rows = []
    for (e, g, s), r in sorted(fits.items()):
        i = bic_index(r["front"])
        bic_rows.append({"e": e, "s": s, "seed": s, "gamma": g, "arm": "PySR-BIC", "formula": r["front"][i]["equation"],
                         "same_as_best": i == r["chosen"]})
    score(bic_rows)
    bic = pd.DataFrame(bic_rows)
    both = pd.concat([df, bic.drop(columns=["s"])], ignore_index=True)
    out["A2"] = {"recovery": recovery(bic, arm="PySR-BIC"), "same_as_best": int(bic.same_as_best.sum()),
                 "C3_BIC": stats.boot_mean(delta_ext(both, "PySR-BIC", "Best-ML", 0.0))}
    steps["A2"] = time.perf_counter() - t
    t = time.perf_counter()
    mono = [e for e in range(E) if LAWS[e].name in laws.MONOMIAL]
    other = [e for e in range(E) if e not in mono]
    out["A7"] = {name: {"laws": len(ls), "C3": stats.boot_mean(delta_ext(df, "PySR", "Best-ML", 0.0, laws_=ls)),
                        "C3b": stats.boot_mean(delta_ext(df, "PySR", "LogLin", 0.0, laws_=ls))}
                 for name, ls in (("monomial", mono), ("other", other))}
    a10 = []
    for (e, g, s), r in sorted(fits.items()):
        f = r["front"][r["chosen"]]["equation"]
        row = {"e": e, "gamma": g, "seed": s, "arm": "PySR"}
        for w, (X, y) in baselines.ext_sets(cell(e, s)).items():
            try:
                row[f"clipped_w{w}"] = clip(exact.r2(y, exact.evaluate(f, X)))
            except Exception:
                row[f"clipped_w{w}"] = -1.0
        a10.append(row)
    a10 = pd.concat([pd.DataFrame(a10), pd.DataFrame(brows)], ignore_index=True)
    out["A10"] = {f"width {w}": {f"gamma {g}": {
        "PySR-Best-ML": stats.boot_mean(delta_ext(a10, "PySR", "Best-ML", g, col=f"clipped_w{w}")),
        "PySR-LogLin": stats.boot_mean(delta_ext(a10, "PySR", "LogLin", g, col=f"clipped_w{w}"))}
        for g in (0.0, 0.1)} for w in (0.25, 1.0)}
    out["A11"] = {"recovery": recovery(df, col="strict")}
    steps["A7, A10, A11"] = time.perf_counter() - t
    t = time.perf_counter()
    snap_sel = [{"e": e, "s": s, "seed": s, "gamma": g, "arm": "PySR-snap",
                 "formula": exact.snap(r["front"][r["chosen"]]["equation"], LAWS[e].d)}
                for (e, g, s), r in sorted(fits.items())]
    score(snap_sel)
    snap_front = [dict(e=m["e"], s=m["s"], gamma=m["gamma"], seed=m["seed"],
                       formula=exact.snap(m["formula"], LAWS[m["e"]].d)) for m in members if m["screen"]]
    score(snap_front)
    sf = pd.DataFrame(snap_front)
    sf = (sf.groupby(["e", "gamma", "seed"]).hit.max().reindex(
        pd.MultiIndex.from_tuples(sorted(fits), names=["e", "gamma", "seed"]), fill_value=False)
        .reset_index().assign(arm="PySR-snap-front"))
    sel = pd.DataFrame(snap_sel)
    out["A12"] = {"recovery_selected": recovery(sel, arm="PySR-snap"),
                  "recovery_front": recovery(sf, arm="PySR-snap-front"),
                  "changed_hits_selected": int((sel.sort_values(["e", "gamma", "seed"]).hit.values
                                                != df[df.arm == "PySR"].sort_values(["e", "gamma", "seed"]).hit.values
                                                ).sum())}
    sel.drop(columns=["s"]).to_csv(RES / "ablations" / "a12_snapped.csv", index=False)
    steps["A12"] = time.perf_counter() - t
    t = time.perf_counter()
    a8 = pd.DataFrame(baseline_rows("a8", logspace=True))
    a8all = pd.concat([df, a8], ignore_index=True)
    ls8 = sorted(a8.e.unique())
    out["A8"] = {"laws": len(ls8), **{f"gamma {g}": {
        "PySR-MLPlog": stats.boot_mean(delta_ext(a8all, "PySR", "MLP-log", g, laws_=ls8)),
        "MLPlog-MLP": stats.boot_mean(delta_ext(a8all, "MLP-log", "MLP", g, laws_=ls8))} for g in NOISES}}
    steps["A8"] = time.perf_counter() - t
    t = time.perf_counter()
    a9 = pd.DataFrame(baseline_rows("a9", n_gbm=32, n_mlp=24, gammas=(0.0, 0.1))).assign(
        arm=lambda d: d.arm.map(lambda a: a + "-A9"))
    a9all = pd.concat([df, a9], ignore_index=True)
    out["A9"] = {f"gamma {g}": {"PySR-BestML_A9": stats.boot_mean(delta_ext(a9all, "PySR", "Best-ML-A9", g)),
                                "BestML_A9-BestML": stats.boot_mean(delta_ext(a9all, "Best-ML-A9", "Best-ML", g))}
                 for g in (0.0, 0.1)}
    steps["A9"] = time.perf_counter() - t
    out["run_info"] = run_info(steps)
    write_json(RES / "ablations" / "short.json", out)
    mem.drop(columns=["s"]).to_csv(RES / "ablations" / "a1_members.csv", index=False)
    print(json.dumps({k: v for k, v in out.items() if k != "run_info"}, indent=1, default=float)[:6000])


def refit_part(part, specs, **fitkw):
    fits = pysr_grid(part, specs, **fitkw)
    rows = selected_rows(fits, arm=f"PySR-{part}")
    snap = score([{"e": r["e"], "s": r["seed"], "seed": r["seed"], "gamma": r["gamma"], "arm": f"PySR-{part}-snap",
                   "formula": exact.snap(r["formula"], LAWS[r["e"]].d)} for r in rows])
    df = pd.DataFrame(rows + snap)
    df.drop(columns=["s"], errors="ignore").to_csv(RES / "ablations" / f"{part}_cells.csv", index=False)
    return df


def part_a3():
    """N = 10,000 training rows at gamma 0.01 and 0.1, batching with batch size 1,000."""
    specs = []
    for e in range(E):
        for s in SEEDS:
            X, y, z = data.big_train(cell(e, s))
            for g in (0.01, 0.1):
                specs.append((e, g, s, X, y + g * data.rms(y) * z))
    t = time.perf_counter()
    df = refit_part("a3", specs, batching=True, batch_size=1000)
    base = pd.read_csv(RES / "cells.csv")
    out = {"recovery": recovery(df, arm="PySR-a3", lo=0.01), "recovery_snap": recovery(df, arm="PySR-a3-snap", lo=0.01),
           "D_base0_to_a3_0.1": stats.boot_mean(per_law(base, "PySR", "hit", 0.0) - per_law(df, "PySR-a3", "hit", 0.1)),
           "run_info": run_info({"a3": time.perf_counter() - t})}
    write_json(RES / "ablations" / "a3.json", out)


def part_a4():
    """100 s per search at gamma 0.1 (all 32 cells) and at gamma 0 for the cells the base run missed."""
    base = pd.read_csv(RES / "cells.csv")
    p = base[base.arm == "PySR"]
    missed0 = set(map(tuple, p[(p.gamma == 0) & ~p.hit.astype(bool)][["e", "seed"]].to_numpy()))
    specs = [(e, 0.1, s, cell(e, s).X, cell(e, s).y_noisy(0.1)) for e in range(E) for s in SEEDS]
    specs += [(e, 0.0, s, cell(e, s).X, cell(e, s).y) for e, s in sorted(missed0)]
    t = time.perf_counter()
    df = refit_part("a4", specs, timeout=100.0)
    merged0 = p[p.gamma == 0].set_index(["e", "seed"]).hit.astype(bool).copy()
    for r in df[(df.arm == "PySR-a4") & (df.gamma == 0)].itertuples():
        merged0[(r.e, r.seed)] = bool(r.hit)
    r0 = merged0.groupby(level=0).mean().reindex(range(E)).to_numpy(float)
    r01 = per_law(df, "PySR-a4", "hit", 0.1)
    out = {"R(0) with missed cells refit at 100 s": stats.boot_mean(r0), "R(0.1) at 100 s": stats.boot_mean(r01),
           "D_a4": stats.boot_mean(r0 - r01), "missed_gamma0_cells": len(missed0),
           "R(0.1) snapped": stats.boot_mean(per_law(df, "PySR-a4-snap", "hit", 0.1)),
           "run_info": run_info({"a4": time.perf_counter() - t})}
    write_json(RES / "ablations" / "a4.json", out)


def part_a5():
    """PySR's denoise=True at gamma 0.01 and 0.1."""
    specs = [(e, g, s, cell(e, s).X, cell(e, s).y_noisy(g)) for e in range(E) for s in SEEDS for g in (0.01, 0.1)]
    t = time.perf_counter()
    df = refit_part("a5", specs, denoise=True)
    base = pd.read_csv(RES / "cells.csv")
    out = {"recovery": recovery(df, arm="PySR-a5", lo=0.01),
           "D_base0_to_a5_0.1": stats.boot_mean(per_law(base, "PySR", "hit", 0.0) - per_law(df, "PySR-a5", "hit", 0.1)),
           "run_info": run_info({"a5": time.perf_counter() - t})}
    write_json(RES / "ablations" / "a5.json", out)


def part_a6():
    """gplearn 0.4.3 with SRBench's settings plus sin and cos, seed 0, all noise levels, about 60 s per fit."""
    from . import gplearn_arm

    t = time.perf_counter()
    gens = gplearn_arm.calibrate(cell(0, 0).X, cell(0, 0).y, seconds=60.0)
    rows = []
    d = RUNS / "a6"
    d.mkdir(parents=True, exist_ok=True)
    for e in range(E):
        for g in NOISES:
            p = d / f"{e}_{g}_0.json"
            if not p.exists():
                c = cell(e, 0)
                p.write_text(json.dumps(gplearn_arm.fit(c.X, c.y_noisy(g), gens, seed=e)))
            r = json.loads(p.read_text())
            rows.append({"e": e, "s": 0, "seed": 0, "gamma": g, "arm": "gplearn", "formula": r["formula"],
                         "wall": r["wall"]})
            print(f"[a6] {laws.short(LAWS[e].name)} gamma={g} {r['wall']:.1f} s {r['formula'][:80]}", flush=True)
    score(rows)
    df = pd.DataFrame(rows)
    df.drop(columns=["s"]).to_csv(RES / "ablations" / "a6_cells.csv", index=False)
    out = {"generations": gens, "recovery": recovery(df, arm="gplearn"),
           "run_info": run_info({"a6": time.perf_counter() - t})}
    write_json(RES / "ablations" / "a6.json", out)


def part_smoke(search=True):
    """Dry run of the pipeline: 2 laws, seed 0, noise 0 and 0.1, 5 s searches (skipped with search=False),
    2 configurations per baseline. Writes out/smoke.json only."""
    t = time.perf_counter()
    es, gs = (9, 12), (0.0, 0.1)
    rows = [r for e in es for g in gs for r in baselines.job(e, g, n_gbm=2, n_mlp=2)]
    fits = pysr_grid("smoke", [(e, g, 0, cell(e, 0).X, cell(e, 0).y_noisy(g)) for e in es for g in gs],
                     timeout=5.0) if search else {}
    write_json(CASE / "out" / "smoke.json", {"pysr": selected_rows(fits), "baselines": rows,
                                             "run_info": run_info({"smoke": time.perf_counter() - t})})


PARTS = {"base": part_base, "short": part_short, "a3": part_a3, "a4": part_a4, "a5": part_a5, "a6": part_a6,
         "smoke": part_smoke}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", default="base", choices=[*PARTS, "all"])
    ap.add_argument("--workers", type=int, default=8, help="processes for the baselines and the sympy checks")
    ap.add_argument("--no-search", action="store_true", help="smoke part without PySR (no Julia needed)")
    a = ap.parse_args()
    if a.no_search:
        PARTS["smoke"] = lambda: part_smoke(search=False)
    global WORKERS
    WORKERS = a.workers
    warnings.filterwarnings("ignore")
    RES.mkdir(exist_ok=True)
    (RES / "ablations").mkdir(exist_ok=True)
    for name in ([p for p in PARTS if p != "smoke"] if a.part == "all" else [a.part]):
        t = time.perf_counter()
        PARTS[name]()
        print(f"part {name}: {time.perf_counter() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
