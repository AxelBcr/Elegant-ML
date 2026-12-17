"""Claims, verified-score readings and ablations 0, 2, 3 and 5 from the base part's cache; writes results/."""

from __future__ import annotations

import csv
import json

import numpy as np

from .bootstrap import EXTRAS, LEVEL_90, LEVEL_BASE, METHODS
from .data import G_NETS, Z_NETS
from .metrics import METRICS
from .reference import GUO_DBAR, KULL_ECE, KULL_NLL
from .run import BASE_CACHE, BASE_META, RESULTS, run_info, write_json

MI = {m: i for i, m in enumerate(METHODS)}
KI = {k: i for i, k in enumerate(METRICS)}
XI = {k: i for i, k in enumerate(EXTRAS)}
C4_COMPETITORS = ["HB", "Iso", "BBQ", "VS", "MS"]


def ci(r, level=LEVEL_90):
    lo, hi = np.percentile(r, level)
    return float(lo), float(hi)


def sign(lo, hi):
    return "above 0" if lo > 0 else "below 0" if hi < 0 else "contains 0"


class Data:
    def __init__(self):
        c = np.load(BASE_CACHE)
        self.names = [str(n) for n in c["names"]]
        self.P, self.R, self.PX, self.RX = c["point_M"], c["rep_M"], c["point_X"], c["rep_X"]
        self.meta = json.loads(BASE_META.read_text())
        self.B = self.R.shape[0]
        ix = {n: i for i, n in enumerate(self.names)}
        self.G = [ix[n] for n, *_ in G_NETS]
        self.Z = [ix[n] for n, *_ in Z_NETS if n in ix]
        self.ix = ix

    def mean_diff(self, nets, m1, m2, metric, scale=1.0):
        """Mean over nets of metric(m1) - metric(m2): (point, replicate values)."""
        k = KI[metric]
        p = (self.P[nets, MI[m1], k] - self.P[nets, MI[m2], k]).mean() * scale
        r = (self.R[:, nets, MI[m1], k] - self.R[:, nets, MI[m2], k]).mean(axis=1) * scale
        return float(p), r

    def one(self, net, method, metric, scale=1.0):
        return float(self.P[net, MI[method], KI[metric]] * scale), self.R[:, net, MI[method], KI[metric]] * scale


def stat(p, r, level=LEVEL_90):
    lo, hi = ci(r, level)
    return {"point": p, "lo": lo, "hi": hi, "sign": sign(lo, hi), "replicate_mean": float(np.mean(r))}


def dbar_block(d: Data, nets, metric="ece", scale=100.0, competitors=C4_COMPETITORS, level=LEVEL_90):
    return {m: stat(*d.mean_diff(nets, m, "TS", metric, scale), level) for m in competitors}


def c4_reading(block):
    holds = all(block[m]["lo"] > 0 for m in ("HB", "Iso", "BBQ", "MS")) and block["VS"]["hi"] >= 0
    contradicted = any(v["hi"] < 0 for v in block.values())
    return "reproduced" if holds else "contradicted" if contradicted else "not established"


def s_share(nll_u, nll_ts, nll_vs, nll_od):
    return (nll_u - nll_ts) / (nll_u - min(nll_vs, nll_od))


def claims(d: Data) -> dict:
    gates = json.loads((RESULTS / "gates.json").read_text())
    names = d.names
    g_c100 = [d.ix[n] for n, _, ds, _ in G_NETS if ds == "c100"]
    nonlenet_c100 = [i for i in g_c100 if "lenet" not in names[i]]
    nonlenet_cifar = [d.ix[n] for n, _, ds, _ in G_NETS if ds != "svhn" and "lenet" not in n]
    lenets = [d.ix[n] for n, *_ in G_NETS if "lenet" in n]
    out = {"B": d.B, "interval": "paired bootstrap, 5th and 95th percentiles", "units": {
        "ece": "points (percent)", "nll": "nats", "err": "points (percent)"}}

    rows = {}
    for i in nonlenet_c100:
        ece = d.one(i, "Uncal", "ece", 100)[0]
        rows[names[i]] = {"uncal_ece_pts": ece, "gap_conf_minus_acc_pts": stat(*d.one(i, "Uncal", "gap", 100))}
    c1_ok = gates["gate1"]["passed"] and all(
        r["uncal_ece_pts"] >= 10 and r["gap_conf_minus_acc_pts"]["lo"] > 0 for r in rows.values())
    out["C1"] = {"kull_match_in_kull_arithmetic": gates["gate1"]["networks"], "non_lenet_c100": rows,
                 "match": bool(c1_ok)}

    rows, ok = {}, True
    for i in d.G:
        n = names[i]
        e, l = d.P[i, MI["TS"], KI["ece"]], d.P[i, MI["TS"], KI["nll"]]
        de, dl = 100 * (e - KULL_ECE[n][1]), l - KULL_NLL[n][1]
        m = abs(de) <= 0.2 and abs(dl) <= 0.002 and (i not in nonlenet_c100 or 100 * e < 3)
        ok &= m
        rows[n] = {"ts_ece_pts": 100 * e, "ts_nll": l, "kull_ece_pts": 100 * KULL_ECE[n][1],
                   "kull_nll": KULL_NLL[n][1], "diff_ece_pts": de, "diff_nll": dl, "match": bool(m)}
    out["C2"] = {"networks": rows, "match": bool(ok)}

    changed = {names[i]: int(d.P[i, MI["TS"], KI["changed"]]) for i in range(len(names))}
    out["C3a"] = {"changed_predictions_under_TS": changed, "networks": len(changed),
                  "match": all(v == 0 for v in changed.values())}
    rows = {}
    for i in g_c100:
        p_hb, r_hb = d.one(i, "HB", "err", 100)
        p_u, r_u = d.one(i, "Uncal", "err", 100)
        rows[names[i]] = stat(p_hb - p_u, r_hb - r_u)
    out["C3b"] = {"hb_minus_uncal_error_pts": rows,
                  "above_0": sum(v["lo"] > 0 for v in rows.values()),
                  "match": sum(v["lo"] > 0 for v in rows.values()) >= 4}

    blk = dbar_block(d, d.G)
    out["C4"] = {"dbar_pts": blk, "guo_dbar_pts": GUO_DBAR, "reading": c4_reading(blk),
                 "match": c4_reading(blk) == "reproduced",
                 "sensitivity_without_lenets": dbar_block(d, [i for i in d.G if i not in lenets])}

    rows = {}
    for i in d.G:
        n = names[i]
        nl = {m: d.P[i, MI[m], KI["nll"]] for m in ("Uncal", "TS", "VS", "MS-ODIR")}
        rows[n] = {"S": s_share(nl["Uncal"], nl["TS"], nl["VS"], nl["MS-ODIR"]),
                   "S_kull": s_share(*KULL_NLL[n]), "vs_w_cv": float(d.PX[i, XI["vs_w_cv"]])}
    c5a = {names[i]: rows[names[i]] for i in nonlenet_cifar}
    c5b = {names[i]: rows[names[i]] for i in lenets}
    c5a_ok, c5b_ok = all(v["S"] >= 0.90 for v in c5a.values()), all(v["S"] < 0.70 for v in c5b.values())
    out["C5"] = {"networks": rows, "C5a_match": c5a_ok, "C5b_match": c5b_ok, "match": c5a_ok and c5b_ok}

    rows = {}
    for i in g_c100:
        pe, re_ = d.mean_diff([i], "MS", "TS", "ece", 100)
        pn, rn = d.mean_diff([i], "MS", "TS", "nll")
        rows[names[i]] = {"ece_pts": stat(pe, re_), "nll": stat(pn, rn)}
    out["C6"] = {"networks": rows,
                 "match": all(v["ece_pts"]["lo"] > 0 and v["nll"]["lo"] > 0 for v in rows.values())}

    p, r = d.mean_diff(d.G, "TS", "MS-ODIR", "nll")
    lower = sum(d.P[i, MI["MS-ODIR"], KI["nll"]] < d.P[i, MI["TS"], KI["nll"]] for i in d.G)
    out["C7"] = {"mean_nll_ts_minus_odir": stat(p, r), "odir_lower_on": int(lower), "of": len(d.G),
                 "tuned": {names[i]: d.meta["tuned"][names[i]] for i in d.G},
                 "match": ci(r)[0] > 0}

    p, r = d.mean_diff(d.G, "TS", "conf-HB", "ece", 100)
    out["C8"] = {"mean_ece_ts_minus_confhb_pts": stat(p, r), "match": ci(r)[0] > 0}

    if d.Z:
        blk = dbar_block(d, d.Z)
        out["C9"] = {"dbar_pts": blk, "reading": c4_reading(blk), "match": c4_reading(blk) == "reproduced"}
    else:
        out["C9"] = {"reading": "arm Z dropped by gate (2)", "match": None}

    out["verified_readings"] = readings(d, out)
    return out


def readings(d: Data, cl: dict) -> dict:
    alts = ["VS", "MS-ODIR", "conf-HB"]
    blk = dbar_block(d, d.G, competitors=alts, level=LEVEL_BASE)
    strongest = min(alts, key=lambda m: blk[m]["point"])
    nll = cl["C7"]["mean_nll_ts_minus_odir"]
    beats = blk[strongest]["lo"] > 0
    loses_ece = [m for m in alts if blk[m]["hi"] < 0]
    loses_nll = nll["lo"] > 0
    base = 2 if beats and not loses_nll else 0 if loses_ece and loses_nll else 1

    T = d.PX[:, XI["T"]]
    lo, hi = np.percentile(d.RX[:, :, XI["T"]], LEVEL_90, axis=0)
    half = (hi - lo) / 2
    params = {d.names[i]: {"T": float(T[i]), "half_width": float(half[i]), "ratio": float(half[i] / T[i])}
              for i in range(len(d.names))}
    res = {}
    for i in d.G:
        p, r = float(d.PX[i, XI["residual"]]), d.RX[:, i, XI["residual"]]
        res[d.names[i]] = stat(p, r)
    contains = sum(v["sign"] == "contains 0" for v in res.values())
    return {
        "BASE": {"ece_alternatives_dbar_pts_level_1_minus_0.10/3": blk, "strongest_ece_alternative": strongest,
                 "ts_beats_strongest_beyond_noise": beats, "ts_loses_ece_to": loses_ece,
                 "nll_ts_minus_odir": nll, "ts_loses_nll_beyond_noise": loses_nll, "score": base},
        "PARAMS": {"networks": params, "all_within_5pct": bool(np.all(half / T <= 0.05)),
                   "score_2": bool(np.all(half / T <= 0.05))},
        "THEORY": {"moment_residual": res, "contains_0_on": contains, "of": len(d.G),
                   "C5a_match": cl["C5"]["C5a_match"], "score_2": bool(cl["C5"]["C5a_match"] and contains >= 9)},
    }


def ablations(d: Data, cl: dict) -> dict:
    names = d.names
    a2 = {}
    for i in d.G + d.Z:
        p, r = d.mean_diff([i], "MS-ODIR-zero", "MS-ODIR", "nll")
        pv, rv = d.mean_diff([i], "VS", "MS-ODIR", "nll")
        nl = {m: d.P[i, MI[m], KI["nll"]] for m in ("Uncal", "TS", "VS", "MS-ODIR")}
        a2[names[i]] = {"S": s_share(nl["Uncal"], nl["TS"], nl["VS"], nl["MS-ODIR"]),
                        "vs_w_cv": float(d.PX[i, XI["vs_w_cv"]]),
                        "odir_offdiag_norm": float(d.PX[i, XI["odir_offdiag"]]),
                        "nll_odirzero_minus_odir": stat(p, r), "nll_vs_minus_odir": stat(pv, rv)}
    competitors = C4_COMPETITORS + ["MS-ODIR", "conf-HB"]
    base = dbar_block(d, d.G, "ece", 100, competitors)
    a3 = {"ece15_reference": base}
    for metric in ["ece_em15", "ece_sweep", "dl2", "ece_em30", "ece_em100", "cw_ece", "brier"]:
        blk = dbar_block(d, d.G, metric, 100, competitors)
        for m in competitors:
            blk[m]["same_sign_as_ece15"] = blk[m]["sign"] == base[m]["sign"]
        a3[metric] = blk
    a3["robust"] = {m: all(a3[k][m]["same_sign_as_ece15"] for k in a3 if k not in ("ece15_reference", "robust"))
                    for m in competitors}
    a5 = {}
    for i in d.Z:
        a5[names[i]] = {"uncal_ece_pts": stat(*d.one(i, "Uncal", "ece", 100)),
                        "ts_ece_pts": stat(*d.one(i, "TS", "ece", 100)),
                        "uncal_err_pts": d.one(i, "Uncal", "err", 100)[0], "T": float(d.PX[i, XI["T"]])}
    return {"ablation2": a2, "ablation3": a3, "ablation5": a5}


def figures(d: Data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    centers = (np.arange(15) + 0.5) / 15
    for net, rel in d.meta["rel"].items():
        fig, axes = plt.subplots(2, 5, figsize=(15, 6.4), sharex=True, sharey=True)
        for ax, m in zip(axes.ravel(), METHODS):
            cnt, sc, sa = (np.array(v) for v in rel[m])
            acc = np.divide(sa, cnt, out=np.zeros(15), where=cnt > 0)
            conf = np.divide(sc, cnt, out=np.zeros(15), where=cnt > 0)
            ax.bar(centers, acc, width=1 / 15, edgecolor="black", color="#4c72b0", label="accuracy")
            ax.bar(centers, conf - acc, bottom=acc, width=1 / 15, color="#dd8452", alpha=0.5, label="gap")
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ece = d.P[d.ix[net], MI[m], KI["ece"]] * 100
            ax.set_title(f"{m}  ECE {ece:.2f}", fontsize=10)
        for ax in axes[-1]:
            ax.set_xlabel("confidence")
        for ax in axes[:, 0]:
            ax.set_ylabel("accuracy")
        axes[0, 0].legend(loc="upper left", fontsize=8)
        fig.suptitle(f"Reliability diagrams, {net}, test set (15 equal-width bins)")
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / f"reliability_{net}.png", dpi=80)
        plt.close(fig)


def analyse():
    d = Data()
    names = d.names
    metrics = {"B": d.B, "units": "ece-type metrics and error as probabilities, nll in nats, brier per image",
               "interval": "paired bootstrap 5th and 95th percentiles", "networks": {}}
    for i, n in enumerate(names):
        lo, hi = np.percentile(d.R[:, i], LEVEL_90, axis=0)
        xlo, xhi = np.percentile(d.RX[:, i], LEVEL_90, axis=0)
        metrics["networks"][n] = {
            "odir": d.meta["tuned"][n],
            "methods": {m: {k: [round(float(d.P[i, a, b]), 7), round(float(lo[a, b]), 7), round(float(hi[a, b]), 7)]
                            for b, k in enumerate(METRICS)} for a, m in enumerate(METHODS)},
            "extras": {k: [round(float(d.PX[i, b]), 7), round(float(xlo[b]), 7), round(float(xhi[b]), 7)]
                       for b, k in enumerate(EXTRAS)},
            "fit": d.meta["info"][n],
        }
    write_json(RESULTS / "metrics.json", metrics)
    cl = claims(d)
    cl["ablations"] = ablations(d, cl)
    write_json(RESULTS / "claims.json", cl)

    with open(RESULTS / "temperatures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["network", "T", "se_T", "T_lo90", "T_hi90", "grad_ok", "residual", "residual_lo90",
                    "residual_hi90"])
        for i, n in enumerate(names):
            tlo, thi = ci(d.RX[:, i, XI["T"]])
            rlo, rhi = ci(d.RX[:, i, XI["residual"]])
            w.writerow([n, f"{d.PX[i, XI['T']]:.5f}", f"{d.PX[i, XI['se_T']]:.5f}", f"{tlo:.5f}", f"{thi:.5f}",
                        int(d.PX[i, XI["grad_ok"]]), f"{d.PX[i, XI['residual']]:.5f}", f"{rlo:.5f}", f"{rhi:.5f}"])
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["network", "method", "ece_pts", "ece_lo", "ece_hi", "nll", "nll_lo", "nll_hi", "err_pts",
                    "changed"])
        for i, n in enumerate(names):
            for m in METHODS:
                pe, re_ = d.one(i, m, "ece", 100)
                pn, rn = d.one(i, m, "nll")
                w.writerow([n, m, f"{pe:.3f}", *(f"{v:.3f}" for v in ci(re_)), f"{pn:.5f}",
                            *(f"{v:.5f}" for v in ci(rn)), f"{d.one(i, m, 'err', 100)[0]:.2f}",
                            int(d.P[i, MI[m], KI["changed"]])])
    figures(d)
    write_json(RESULTS / "run_info.json", run_info({
        "B": d.B, "workers": d.meta["workers"], "stages_seconds": d.meta["stages_seconds"],
        "cpu_seconds": d.meta["cpu_seconds"]}))
    summary = {k: (v.get("match") if isinstance(v, dict) else None) for k, v in cl.items() if k.startswith("C")}
    print(json.dumps(summary))
