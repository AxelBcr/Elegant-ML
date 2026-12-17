"""Targets, comparisons (two-way bootstrap), verdict, verified-scorecard readings and figures from the saved runs."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

from .bootstrap import TwoWayBootstrap
from .data import N_USERS

FIG2_MF = {16: (0.6887, 0.4123), 32: (0.7135, 0.4366), 64: (0.7257, 0.4470), 96: (0.7273, 0.4500),
           128: (0.7284, 0.4519), 192: (0.7294, 0.4523)}
MS = (4000, 8000, 16000, 32000)
FIG3 = {(16, 1): (0.0573, 0.0528, 0.0484, 0.0483), (32, 1): (0.0589, 0.0545, 0.0493, 0.0469),
        (64, 1): (None, 0.0743, 0.0538, 0.0503), (16, 4): (0.0271, 0.0188, 0.0133, 0.0087),
        (32, 4): (0.0898, 0.0526, 0.0317, 0.0209), (64, 4): (None, None, 0.0795, 0.0418)}  # None: above 0.10
E1_ARMS = ["ItemPop", "MF-192", "MF-128", "MF-64", "iALS-192", "EASE-holdout", "EASE-1320", "GMF-64", "MLP-128",
           "NeuMF-pre-192"]


def _load(out: Path):
    runs, extra = {}, {}
    for p in [out / "runs_base.json", *sorted((out / "ablations").glob("runs_*.json"))]:
        if p.exists():
            obj = json.loads(p.read_text())
            for r in obj.get("runs", []):
                runs.setdefault(r["arm"], []).append(r)
            if "chosen" in obj:
                extra[obj["part"]] = {"chosen": obj["chosen"], "wall_minutes": obj["wall_minutes"]}
    for v in runs.values():
        v.sort(key=lambda r: r["seed"])
    return runs, extra


def _values(out, runs, arm, key):
    return np.stack([np.load(out / "per_user" / f"{arm}_s{r['seed']}.npz")[key].astype(np.float64)
                     for r in runs[arm]])


def summarise(runs):
    out = {}
    for arm, rs in runs.items():
        if "hr_full" not in rs[0]:
            continue
        col = lambda k: np.array([r[k] for r in rs], dtype=float)  # noqa: E731
        out[arm] = {"seeds": len(rs), "hr": col("hr").mean(), "hr_sd": col("hr").std(ddof=1) if len(rs) > 1 else 0.0,
                    "ndcg": col("ndcg").mean(), "ndcg_sd": col("ndcg").std(ddof=1) if len(rs) > 1 else 0.0,
                    "hr_full": col("hr_full").mean(), "ndcg_full": col("ndcg_full").mean(), "auc": col("auc").mean(),
                    "loss": col("loss").mean(), "seconds": col("seconds").mean(), "n_params": rs[0]["n_params"]}
    return out


def _within(x, centre, tol):
    return abs(x - centre) <= tol + 1e-12


def report(out: Path):
    runs, extra = _load(out)
    summ = summarise(runs)
    boot = TwoWayBootstrap(N_USERS, B=2000)
    comps = {}

    def compare(name, a, b, full=False):
        if a not in runs or b not in runs:
            return None
        keys = ("hf", "nf") if full else ("h", "n")
        res = {m: boot.compare(a, _values(out, runs, a, k), b, _values(out, runs, b, k))
               for m, k in zip(("hr", "ndcg"), keys)}
        comps[name] = {"a": a, "b": b, "ranking": "full" if full else "sampled", **res}
        return res

    order = [("C3", "MF-192", "NeuMF-pre-192"), ("C4", "MF-128", "MLP-128"), ("C5", "MF-64", "GMF-64"),
             ("C6-reported", "iALS-192", "MF-192"), ("C7b", "iALS-192", "EASE-holdout"),
             ("MF-192 - EASE-holdout", "MF-192", "EASE-holdout"), ("MF-192 - EASE-1320", "MF-192", "EASE-1320"),
             ("A3 MF-192 - MF-192-nobias", "MF-192", "MF-192-nobias"), ("A4 MF-192 - MF-96", "MF-192", "MF-96"),
             ("A11 EASE-holdout - EASE-1320", "EASE-holdout", "EASE-1320"),
             ("A1 MF-192 - NeuMF-A1", "MF-192", "NeuMF-A1"),
             ("A2 MF-192-ncfrecipe - NeuMF-pre-192", "MF-192-ncfrecipe", "NeuMF-pre-192"),
             ("A2 MF-192 - MF-192-ncfrecipe", "MF-192", "MF-192-ncfrecipe"),
             ("A7 MF-64 - MLP-64-w1", "MF-64", "MLP-64-w1"), ("A7 MF-64 - MLP-64-w4", "MF-64", "MLP-64-w4"),
             ("A8 NeuMF-pre-192 - NeuMF-scratch-192", "NeuMF-pre-192", "NeuMF-scratch-192")]
    for name, a, b in order:
        compare(name, a, b)
    for name, a, b in order[:3]:
        compare(f"A5 {name} full ranking", a, b, full=True)
    for name, a, b in order[4:6]:  # appended after the planned ones, so their intervals stay as they were
        compare(f"A5 {name} full ranking", a, b, full=True)
    compare("outside plan: MF-192-ncfrecipe - NeuMF-scratch-192", "MF-192-ncfrecipe", "NeuMF-scratch-192")

    ablation_levels = {}
    for arm, (hr0, nd0, tol_hr, tol_nd, src) in {
            "MF-96": (*FIG2_MF[96], 0.007, 0.005, "Rendle Fig. 2"), "MF-32": (*FIG2_MF[32], 0.007, 0.005, "Rendle Fig. 2"),
            "MF-16": (*FIG2_MF[16], 0.007, 0.005, "Rendle Fig. 2"),
            "iALS-64": (0.722, 0.445, 0.007, 0.005, "Rendle 2022 Sec. 4.2"),
            "NeuMF-scratch-192": (0.705, 0.426, 0.0, 0.0, "NCF Table 2 without pretraining; Anelli 0.695 / 0.421")}.items():
        if arm in summ:
            s = summ[arm]
            ablation_levels[arm] = {"hr": s["hr"], "ndcg": s["ndcg"], "target": [hr0, nd0], "source": src,
                                    "within": bool(_within(s["hr"], hr0, tol_hr) and _within(s["ndcg"], nd0, tol_nd))
                                    if tol_hr else None}

    syn = json.loads((out / "synthetic.json").read_text()) if (out / "synthetic.json").exists() else None
    cells, a10 = {}, {}
    if syn:
        for r in syn["cells"]:
            if r["model"] == "mlp":
                cells.setdefault((r["d"], r["w"], r["M"]), []).append(r["fresh"])
            else:
                floor = 0.85 * r["d"] ** 2 / (180 * r["M"])
                a10[(r["d"], r["M"])] = {"error": r["fresh"], "floor": floor,
                                         "within": abs(r["fresh"] - floor) <= 0.002}
    cell = {k: float(np.mean(v)) for k, v in cells.items()}

    rows = []

    def row(claim, metric, source, reproduced, tolerance, match):
        rows.append({"claim": claim, "metric": metric, "source": source, "reproduced": reproduced,
                     "tolerance": tolerance, "match": match})
        return match

    def level(claim, arm, hr0, nd0, tol_hr, tol_nd, source):
        if arm not in summ:
            return row(claim, arm, source, "pending", f"±{tol_hr} HR, ±{tol_nd} NDCG", "pending")
        s = summ[arm]
        ok = _within(s["hr"], hr0, tol_hr) and _within(s["ndcg"], nd0, tol_nd)
        return row(claim, f"{arm}, {s['seeds']} seeds, HR / NDCG", f"{hr0} / {nd0} ({source})",
                   f"{s['hr']:.4f} / {s['ndcg']:.4f} (seed SD {s['hr_sd']:.4f} / {s['ndcg_sd']:.4f})",
                   f"±{tol_hr} HR, ±{tol_nd} NDCG", "yes" if ok else "no")

    def delta_row(claim, name, source, need_both=True):
        c = comps.get(name)
        if c is None:
            return row(claim, name, source, "pending", "", "pending")
        txt = "; ".join(f"{m.upper()} {c[m]['delta']:+.4f} [{c[m]['lo']:+.4f}, {c[m]['hi']:+.4f}] {c[m]['reading']}"
                        for m in ("hr", "ndcg"))
        ok = all(c[m]["reading"] == "superior" for m in (("hr", "ndcg") if need_both else ("hr",)))
        tol = "both 95 % intervals above 0" if need_both else "HR interval above 0; NDCG reported"
        return row(claim, f"Δ = {c['a']} − {c['b']}", source, txt, tol, "yes" if ok else "no")

    m = {}
    m["pipeline"] = level("Pipeline", "ItemPop", 0.4535, 0.2543, 0.0005, 0.0005, "Rendle Table 1")
    m["C1a"] = level("C1a", "MF-192", 0.7294, 0.4523, 0.007, 0.005, "Rendle Table 1")
    m["C1b"] = level("C1b", "MF-128", 0.7284, 0.4519, 0.007, 0.005, "Fig. 2")
    m["C1c"] = level("C1c", "MF-64", 0.7257, 0.4470, 0.007, 0.005, "Fig. 2")
    if "NeuMF-pre-192" in summ:
        s = summ["NeuMF-pre-192"]
        ok = s["hr"] >= 0.6893 and s["ndcg"] >= 0.4169
        m["C2"] = row("C2", f"NeuMF-pre-192, {s['seeds']} seeds, HR / NDCG", "0.7093 / 0.4349 (Dacrema Table 7)",
                      f"{s['hr']:.4f} / {s['ndcg']:.4f} (seed SD {s['hr_sd']:.4f} / {s['ndcg_sd']:.4f})",
                      "HR ≥ 0.6893 and NDCG ≥ 0.4169", "yes" if ok else "no")
    m["C3"] = delta_row("C3 (key)", "C3", "+0.0201 / +0.0174 (Rendle Table 1)")
    m["C4"] = delta_row("C4", "C4", "+0.026 / +0.026 (Fig. 2)")
    m["C5"] = delta_row("C5", "C5", "about +0.021 / +0.017 (Fig. 2; NCF Fig. 4)")
    m["C6"] = level("C6", "iALS-192", 0.730, 0.453, 0.007, 0.005, "Rendle 2022 Table 5")
    c6r = comps.get("C6-reported")
    if c6r:
        row("C6, reported", "Δ = iALS-192 − MF-192", "+0.001 / +0.001 (Table 5)",
            "; ".join(f"{k.upper()} {c6r[k]['delta']:+.4f} [{c6r[k]['lo']:+.4f}, {c6r[k]['hi']:+.4f}]"
                      for k in ("hr", "ndcg")), "reported with interval", "n/a")
    m["C7a"] = level("C7a", "EASE-1320", 0.7192, 0.4494, 0.002, 0.002, "Dacrema Table 7")
    m["C7b"] = delta_row("C7b", "C7b", "+0.011 / +0.004 (Rendle 2022 Table 5)", need_both=False)

    if cell:
        w1 = [cell[(d, 1, M)] for d in (16, 32, 64) for M in MS]
        m["S1"] = row("S1", "approximation error, w = 1, 12 cells", "0.0469 to > 0.10 (Fig. 3)",
                      f"{min(w1):.4f} to {max(w1):.4f}", "above 0.01 in all 12 cells",
                      "yes" if min(w1) > 0.01 else "no")
        hits, detail = 0, {}
        for (d, w), targets in FIG3.items():
            for M, t in zip(MS, targets):
                v = cell[(d, w, M)]
                ok = v > 0.08 if t is None else abs(v - t) <= max(0.01, 0.25 * t)
                hits += ok
                detail[f"d{d} w{w} M{M}"] = {"value": v, "target": t, "match": bool(ok)}
        m["S2"] = row("S2", "approximation error, 24 cells", "Fig. 3 table", f"{hits} of 24 cells match",
                      "at least 20 of 24 cells", "yes" if hits >= 20 else "no")
        rho = {d: spearmanr(MS, [cell[(d, 4, M)] for M in MS])[0] for d in (16, 32, 64)}
        order_ok = cell[(64, 4, 32000)] > cell[(32, 4, 32000)] > cell[(16, 4, 32000)]
        width_ok = all(cell[(d, 4, 32000)] < cell[(d, 1, 32000)] for d in (16, 32))
        s3 = all(r <= -0.8 for r in rho.values()) and order_ok and width_ok
        m["S3"] = row("S3", "scaling", "Sec. 4.2, Fig. 3",
                      f"Spearman (w = 4) {', '.join(f'd{d} {r:.2f}' for d, r in rho.items())}; d order at 32,000 "
                      f"{'holds' if order_ok else 'fails'}; width at 32,000 {'helps' if width_ok else 'fails'}",
                      "Spearman ≤ −0.8 per d; error(64) > error(32) > error(16); error(w4) < error(w1) for d 16, 32",
                      "yes" if s3 else "no")
    else:
        detail = {}

    needed = ["C1a", "C2", "C3", "C4", "C5", "C6", "C7a", "S1", "S3"]
    c3 = comps.get("C3")
    if c3 is None or any(m.get(k) in (None, "pending") for k in needed):
        verdict = "pending"
    elif any(c3[k]["reading"] == "contradicted" for k in ("hr", "ndcg")) or \
            (m["C3"] == "no" and any(c3[k]["delta"] <= 0 for k in ("hr", "ndcg"))):
        verdict = "not-reproduced"
    elif all(m[k] == "yes" for k in needed):
        verdict = "reproduced"
    elif m["C3"] == "yes" or all(c3[k]["delta"] > 0 for k in ("hr", "ndcg")):
        verdict = "partly-reproduced"
    else:
        verdict = "not-reproduced"

    present = [a for a in E1_ARMS if a in summ]
    a5 = {k: float(kendalltau([summ[a][k] for a in present], [summ[a][k + "_full"] for a in present])[0])
          for k in ("hr", "ndcg")} if len(present) > 2 else {}

    a6 = {}
    for arm in ("GMF-64", "MLP-128", "NeuMF-pre-192", "MF-192"):
        gaps = []
        for r in runs.get(arm, []):
            p = out / "test_curves" / f"{arm}_s{r['seed']}.json"
            if p.exists():
                curve = json.loads(p.read_text())
                gaps.append(max(c["hr"] for c in curve) - curve[-1]["hr"])
        if gaps:
            a6[arm] = {"mean_optimism_hr": float(np.mean(gaps)), "per_seed": gaps}

    a9 = {}
    for variant in ("free", "penalised"):
        for r in runs.get(f"GMF-SGD-{variant}", []):
            w, e = np.array(r["w_norm"]), np.array(r["emb_sq"])
            ep = np.arange(1, len(w) + 1)
            rel = lambda x: float(abs(x[-1] - x[-33]) / abs(x[-33])) if len(x) > 32 else float("nan")  # noqa: E731
            a9[f"{variant} s{r['seed']}"] = {"spearman_w": float(spearmanr(ep, w)[0]),
                                             "spearman_emb": float(spearmanr(ep, e)[0]), "w_norm_end": float(w[-1]),
                                             "emb_sq_end": float(e[-1]), "rel_change_w_last32": rel(w),
                                             "rel_change_emb_last32": rel(e), "hr": r["hr"], "ndcg": r["ndcg"]}
    if a9:
        free = [v for k, v in a9.items() if k.startswith("free")]
        pen = [v for k, v in a9.items() if k.startswith("penalised")]
        a9["mechanism_confirmed"] = bool(
            all(v["spearman_w"] >= 0.9 and v["spearman_emb"] <= -0.9 for v in free)
            and all(v["rel_change_w_last32"] < 0.05 and v["rel_change_emb_last32"] < 0.05 for v in pen))

    readings = {}
    timing = json.loads((out / "timing.json").read_text()) if (out / "timing.json").exists() else {}
    if "e1_wall_minutes" in timing:
        readings["COST"] = 2 if timing["e1_wall_minutes"] <= 60 else 1
    gain = comps.get("A4 MF-192 - MF-96")
    mf_ease = [comps.get(k) for k in ("MF-192 - EASE-holdout", "MF-192 - EASE-1320")]
    if gain and all(mf_ease) and cell and a10:
        cond1 = m.get("S1") == "yes" and m.get("S3") == "yes" and all(v["within"] for v in a10.values())
        cond2 = gain["hr"]["hi"] < 0.005 and not any(c[k]["reading"] == "contradicted" for c in mf_ease
                                                     for k in ("hr", "ndcg"))
        readings["THEORY"] = {"score": 2 if cond1 and cond2 else 1, "i": cond1, "ii": cond2}
    a1 = comps.get("A1 MF-192 - NeuMF-A1")
    ease_h = comps.get("MF-192 - EASE-holdout")
    if c3 and ease_h:
        lower = [c for c in (c3, a1, ease_h) if c]
        if any(c[k]["reading"] == "contradicted" for c in lower for k in ("hr", "ndcg")):
            base = 0
        elif a1 and all(c[k]["reading"] == "superior" for c in (c3, a1, ease_h) for k in ("hr", "ndcg")):
            base = 2
        else:
            base = 1
        readings["BASE"] = {"score": base, "A1_present": a1 is not None}

    result = {"verdict": verdict, "matches": m, "comparisons": comps, "a5_kendall_tau": a5, "a6": a6, "a9": a9,
              "a10": {f"d{d} M{M}": v for (d, M), v in a10.items()}, "s2_cells": detail,
              "synthetic_cells": {f"d{d} w{w} M{M}": v for (d, w, M), v in cell.items()},
              "verified_readings": readings, "long_ablation_choices": extra, "ablation_levels": ablation_levels}
    (out / "comparisons.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "metrics.json").write_text(json.dumps(summ, indent=1) + "\n")
    with (out / "targets.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    _figures(out, summ, cell, a10)
    print(f"verdict: {verdict}")
    for r in rows:
        print(f"{r['claim']:<14} {r['match']:<8} {r['reproduced']}")
    return result


def _figures(out, summ, cell, a10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    ds = sorted(FIG2_MF)
    refs = {"GMF-64": (64, 0.705, 0.430), "MLP-128": (128, 0.702, 0.426), "NeuMF-pre-192": (192, 0.730, 0.447)}
    for ax, k, j in ((axes[0], "hr", 0), (axes[1], "ndcg", 1)):
        ax.plot(ds, [FIG2_MF[d][j] for d in ds], "k--", label="MF, Rendle Fig. 2")
        got = [d for d in ds if f"MF-{d}" in summ]
        if got:
            ax.errorbar(got, [summ[f"MF-{d}"][k] for d in got], yerr=[summ[f"MF-{d}"][k + "_sd"] for d in got],
                        fmt="o-", color="C0", label="MF, reproduced (mean, seed SD)")
        for i, (arm, (d, hr, nd)) in enumerate(refs.items()):
            ax.plot(d, (hr, nd)[j], "x", color=f"C{i + 1}", ms=9, label=f"{arm}, NCF published (test-selected)")
            if arm in summ:
                ax.plot(d, summ[arm][k], "s", color=f"C{i + 1}", label=f"{arm}, reproduced")
        for arm, mk in (("iALS-192", "^"), ("EASE-holdout", "v")):
            if arm in summ:
                ax.plot(192, summ[arm][k], mk, color="gray", label=f"{arm}, reproduced")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ds, [str(d) for d in ds])
        ax.set_xlabel("embedding dimension d")
        ax.set_ylabel(f"{k.upper()}@10 (sampled, 100 candidates)")
        ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7)
    fig.suptitle("MovieLens 1M, NCF protocol: dot product against learned similarities")
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(figs / "fig2_mf_vs_ncf.png", dpi=110)
    plt.close(fig)
    if not cell:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, d in zip(axes, (16, 32, 64)):
        for w, c in ((1, "C0"), (4, "C1")):
            ax.plot(MS, [cell.get((d, w, M), np.nan) for M in MS], "o-", color=c, label=f"MLP w = {w}, reproduced")
            tg = [np.nan if t is None else t for t in FIG3[(d, w)]]
            ax.plot(MS, tg, "--", color=c, alpha=0.7, label=f"MLP w = {w}, Rendle Fig. 3")
        if a10:
            ax.plot(MS, [a10.get((d, M), {}).get("error", np.nan) for M in MS], "s-", color="C2",
                    label="bilinear control (A10)")
            ax.plot(MS, [0.85 * d * d / (180 * M) for M in MS], ":", color="C2", label="least-squares floor")
        ax.axhline(0.01, color="gray", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(f"d = {d}")
        ax.set_xlabel("users M (= items)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("RMSE(model) − RMSE(dot product), fresh set")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "fig3_synthetic.png", dpi=110)
    plt.close(fig)
