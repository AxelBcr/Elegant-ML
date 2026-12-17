"""Import the RunPod outputs: per-event NPP scores into data/scores/, the C2 checks into results/npp.json.

    tar xzf data/npp/npp_out_A.tgz -C data/npp/
    mkdir -p data/npp/B && tar xzf data/npp/npp_out_B.tgz -C data/npp/B/
    tar xzf data/npp/npp_out_B.tgz -C data/npp/ --wildcards 'out/SCEDC_30c_*'   (keeps batch A's environment files)
    mkdir -p data/npp/D && tar xzf data/npp/npp_out_D.tgz -C data/npp/D/
    tar xzf data/npp/npp_out_E1.tgz -C data/npp/     (and E2, C: data/npp/out_<batch>/)
    uv run python -m etas_vs_neural_point_processes.import_npp
"""

import json

import numpy as np
import pandas as pd

from . import bootstrap as bs
from . import clean
from .clean import SCORES
from .run import SEED, published, write_json

NPP = clean.DATA / "npp"
NPP_OUT = NPP / "out"
# Retrained source configs keep the names of batch A's test-only folders, so their archives live apart from NPP_OUT.
RETRAINED = (NPP / "D" / "out", NPP / "out_E1", NPP / "out_E2")
LR_ROOTS = (NPP / "out_E1", NPP / "out_C", NPP_OUT)
SEEDS = (1553, 1554, 1555)
EXPECTED = {"SanJac_10": 4399, "SCEDC_30": 2063, "WHITE_06": None}


def batch_ab(prefix):
    """Seed folders of batches A and B (the committed checkpoints' test-only passes for the source autoint names)."""
    return {s: NPP_OUT / f"{prefix}_seed_{s}" for s in SEEDS}


def finished(config, roots):
    """The first folder under ``roots`` holding a run of ``config`` that ended with exit 0 and wrote its scores."""
    for root in roots:
        d = root / config
        st = d / "status"
        if (d / "augmented_catalog.csv").exists() and st.exists() and st.read_text().startswith("exit=0 "):
            return d
    return None


def rel(d):
    return None if d is None else d.relative_to(clean.DATA).as_posix()


def read_run(d):
    f = d / "augmented_catalog.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df["time"] = pd.to_datetime(df["time"], format="ISO8601")
    return df[np.isfinite(df["LL"])].reset_index(drop=True)


def seed_means(dirs):
    out = {}
    for s, d in dirs.items():
        df = None if d is None else read_run(d)
        if df is not None:
            out[s] = {"tll": float(df["TLL"].mean()), "sll": float(df["SLL"].mean()), "n": int(len(df))}
    return out


def mean_check(runs, pub):
    """3-seed means against the published ones, tolerance max(0.10, 2 x published seed SD) (C2b, retrained C2a)."""
    tll, sll, _, sd_t, sd_s = pub
    mt, ms = np.mean([v["tll"] for v in runs.values()]), np.mean([v["sll"] for v in runs.values()])
    return {"rerun_tll": float(mt), "rerun_sll": float(ms), "published_tll": tll, "published_sll": sll,
            "tolerance_tll": max(0.10, 2 * sd_t), "tolerance_sll": max(0.10, 2 * sd_s),
            "match": bool(abs(mt - tll) <= max(0.10, 2 * sd_t) and abs(ms - sll) <= max(0.10, 2 * sd_s))}


def autostpp_arm(c2a_match, lr_check):
    """C3's AutoSTPP arm on U1 by the plan's rule: the committed checkpoints when 0.004 wins and C2a matches, the
    retrained source configs when 0.004 wins and C2a misses, the winning rate's three seeds otherwise. Without a
    complete learning-rate check the source's rate stands."""
    win = (lr_check or {}).get("winner")
    if win in (None, "0p004"):
        why = "0.004 wins" if win else "learning-rate check incomplete, the source's 0.004"
        if c2a_match:
            return f"{why}; C2a matches: committed checkpoints", batch_ab("SanJac_10_autoint_stpp")
        return (f"{why}; C2a misses: retrained source configs",
                {s: finished(f"SanJac_10_autoint_stpp_seed_{s}", RETRAINED) for s in SEEDS})
    return (f"{win} wins: its three seeds",
            {s: finished(f"SanJac_10_lr{win}_autoint_stpp_seed_{s}", LR_ROOTS) for s in SEEDS})


def matched(unit, dirs, etas_times):
    """Per-event mean over the seeds of LL, TLL, SLL, on ETAS's events (matched by origin time)."""
    runs = [None if dirs[s] is None else read_run(dirs[s]) for s in SEEDS]
    if any(r is None for r in runs):
        return None
    cols = {}
    for s, r in zip(SEEDS, runs):
        r = r.set_index("time")
        missing = ~etas_times.isin(r.index)
        if missing.any():
            raise ValueError(f"{rel(dirs[s])}: {int(missing.sum())} ETAS events without an NPP score")
        sub = r.loc[etas_times]
        for c in ("LL", "TLL", "SLL"):
            cols[(c, s)] = sub[c].to_numpy()
    out = pd.DataFrame({"time": etas_times.to_numpy()})
    for c in ("LL", "TLL", "SLL"):
        out[c] = np.mean([cols[(c, s)] for s in SEEDS], axis=0)
        for s in SEEDS:
            out[f"{c}_seed{s}"] = cols[(c, s)]
    if EXPECTED[unit] is not None:
        assert len(out) == EXPECTED[unit], (unit, prefix, len(out))
    return out


ABLATION_PAIRS = {
    "A1_SanJac_10": ("A1_no_magnitude_scaling_SanJac_10.csv", "SanJac_10",
                     {"AutoSTPP": "SanJac_10_autoint_stpp", "DeepSTPP": "SanJac_10_deep_stpp"}),
    "A1_SCEDC_30": ("A1_no_magnitude_scaling_SCEDC_30.csv", "SCEDC_30",
                    {"AutoSTPP": "SCEDC_30c_autoint_stpp", "DeepSTPP": "SCEDC_30c_deep_stpp"}),
    "A5c_SCEDC_30": ("A5c_dm001_mc300_SCEDC_30.csv", "SCEDC_30",
                     {"AutoSTPP": "SCEDC_30_autoint_stpp", "DeepSTPP": "SCEDC_30_deep_stpp"}),
    "A8_WHITE_06": ("A8_WHITE_WHITE_06.csv", "WHITE_06",
                    {"AutoSTPP": "WHITE_06_autoint_stpp", "DeepSTPP": "WHITE_06_deep_stpp"}),
}


def ablation_pairs():
    """ETAS variants of ``--part ablations`` (per-event scores in data/scores/ablations/) against the RunPod NPP runs,
    mean over seeds, paired over the test events both sets hold: A1 and A5c on the source's units, A8 on WHITE_06
    (the NPP pipeline cuts raw magnitudes, ETAS rounded ones, so the sets can differ)."""
    out = {}
    for name, (fname, unit, prefixes) in ABLATION_PAIRS.items():
        f = SCORES / "ablations" / fname
        if not f.exists():
            out[name] = "missing"
            continue
        out[name] = paired(pd.read_csv(f, parse_dates=["time"]), unit,
                           {m: batch_ab(p) for m, p in prefixes.items()})
    return out


def paired(etas, unit, arms):
    etas = etas[["time", "LL", "TLL", "SLL"]]
    t0 = pd.Timestamp(clean.UNITS[unit].timewindow_end)
    n_days = clean.test_days(unit)
    idx = bs.resample_index(n_days, 30, seed=SEED)
    out = {}
    for model, dirs in arms.items():
        runs = [None if dirs[s] is None else read_run(dirs[s]) for s in SEEDS]
        if any(r is None for r in runs):
            out[model] = "missing"
            continue
        m = etas
        for s, r in zip(SEEDS, runs):
            r = r[["time", "LL", "TLL", "SLL"]].rename(columns={c: f"{c}_{s}" for c in ("LL", "TLL", "SLL")})
            m = m.merge(r, on="time", validate="one_to_one")
        day = ((m["time"] - t0) // pd.Timedelta(days=1)).astype(int).to_numpy()
        out[model] = {"n_shared": int(len(m)), "n_etas": int(len(etas)), "n_npp": int(len(runs[0]))}
        for c in ("LL", "TLL", "SLL"):
            npp = m[[f"{c}_{s}" for s in SEEDS]].mean(axis=1)
            out[model][c] = bs.compare((m[c] - npp).to_numpy(), day, n_days, idx)
    return out


def main():
    df, means = published()
    report = {"C2a_AutoSTPP": {}, "C2a_retrained": {}, "C2b_DeepSTPP": {}, "imported": {}}
    for unit in ("SanJac_10", "SCEDC_30"):
        pub = df[df["dataset"] == unit]
        for s, v in seed_means(batch_ab(f"{unit}_autoint_stpp")).items():
            row = pub[(pub["model"] == "AutoSTPP") & (pub["seed"] == s)].iloc[0]
            report["C2a_AutoSTPP"][f"{unit}_{s}"] = {**v, "published_tll": float(row["tll"]),
                                                     "published_sll": float(row["sll"]),
                                                     "match": bool(abs(v["tll"] - row["tll"]) <= 0.001
                                                                   and abs(v["sll"] - row["sll"]) <= 0.001)}
        dm = seed_means(batch_ab(f"{unit}_deep_stpp"))
        if len(dm) == 3:
            report["C2b_DeepSTPP"][unit] = mean_check(dm, means[unit]["DeepSTPP"])
        dirs = {s: finished(f"{unit}_autoint_stpp_seed_{s}", RETRAINED) for s in SEEDS}
        rm = seed_means(dirs)
        report["C2a_retrained"][unit] = {"runs": {s: {**rm[s], "dir": rel(dirs[s])} for s in rm},
                                         **(mean_check(rm, means[unit]["AutoSTPP"]) if len(rm) == 3 else {})}
    c2a = report["C2a_AutoSTPP"]
    c2a_match = len(c2a) == 2 * len(SEEDS) and all(v["match"] for v in c2a.values())
    lr = next((r / "lr_check.json" for r in LR_ROOTS if (r / "lr_check.json").exists()), None)
    lr_check = json.loads(lr.read_text()) if lr else None
    report["lr_check"] = lr_check
    rule, arm = autostpp_arm(c2a_match, lr_check)
    complete = all(d is not None for d in arm.values())
    report["C3_AutoSTPP_arm"] = {"rule": rule, "runs": {s: rel(d) for s, d in arm.items()}, "complete": complete}
    if not complete:
        # Stats keep running on the committed checkpoints until the selected arm is back, marked as such.
        arm = batch_ab("SanJac_10_autoint_stpp")
        report["C3_AutoSTPP_arm"]["scored_instead"] = "committed checkpoints (selected arm incomplete)"
    sources = {"SanJac_10": {"DeepSTPP": batch_ab("SanJac_10_deep_stpp"), "AutoSTPP": arm},
               "SCEDC_30": {"DeepSTPP": batch_ab("SCEDC_30c_deep_stpp"), "AutoSTPP": batch_ab("SCEDC_30c_autoint_stpp")}}
    for unit, models in sources.items():
        etas = pd.read_csv(SCORES / f"ETAS_judged_{unit}.csv", parse_dates=["time"])
        for model, dirs in models.items():
            m = matched(unit, dirs, etas["time"])
            if m is None:
                report["imported"][f"{model}_{unit}"] = "missing"
                continue
            t0 = pd.Timestamp(clean.UNITS[unit].timewindow_end)
            m["day"] = ((m["time"] - t0) // pd.Timedelta(days=1)).astype(int)
            m["model"] = model
            m.to_csv(SCORES / f"{model}_{unit}.csv", index=False)
            report["imported"][f"{model}_{unit}"] = {"runs": {s: rel(d) for s, d in dirs.items()}, "n": int(len(m)),
                                                    "mean": {c: float(m[c].mean()) for c in ("LL", "TLL", "SLL")}}
    if complete and not rule.endswith("committed checkpoints"):
        etas = pd.read_csv(SCORES / "ETAS_judged_SanJac_10.csv", parse_dates=["time"])
        report["C3_AutoSTPP_committed"] = paired(etas, "SanJac_10",
                                                 {"AutoSTPP_committed": batch_ab("SanJac_10_autoint_stpp")})
    report["ablation_pairs"] = ablation_pairs()
    write_json("npp.json", report)
    print(json.dumps(report["imported"], indent=1))


if __name__ == "__main__":
    main()
