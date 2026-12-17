"""Import the RunPod outputs: per-event NPP scores into data/scores/, the C2 checks into results/npp.json.

    tar xzf data/npp/npp_out_A.tgz -C data/npp/      (and B, C, D when run)
    uv run python -m etas_vs_neural_point_processes.import_npp
"""

import json

import numpy as np
import pandas as pd

from . import bootstrap as bs
from . import clean
from .clean import SCORES
from .run import SEED, published, write_json

NPP_OUT = clean.DATA / "npp" / "out"
SEEDS = (1553, 1554, 1555)
EXPECTED = {"SanJac_10": 4399, "SCEDC_30": 2063, "WHITE_06": None}


def read_run(config):
    f = NPP_OUT / config / "augmented_catalog.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df["time"] = pd.to_datetime(df["time"], format="ISO8601")
    return df[np.isfinite(df["LL"])].reset_index(drop=True)


def seed_means(prefix):
    out = {}
    for s in SEEDS:
        df = read_run(f"{prefix}_seed_{s}")
        if df is not None:
            out[s] = {"tll": float(df["TLL"].mean()), "sll": float(df["SLL"].mean()), "n": int(len(df))}
    return out


def matched(unit, prefix, etas_times):
    """Per-event mean over the seeds of LL, TLL, SLL, on ETAS's events (matched by origin time)."""
    runs = [read_run(f"{prefix}_seed_{s}") for s in SEEDS]
    if any(r is None for r in runs):
        return None
    cols = {}
    for s, r in zip(SEEDS, runs):
        r = r.set_index("time")
        missing = ~etas_times.isin(r.index)
        if missing.any():
            raise ValueError(f"{prefix} seed {s}: {int(missing.sum())} ETAS events without an NPP score")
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
        out[name] = paired(pd.read_csv(f, parse_dates=["time"]), unit, prefixes)
    return out


def paired(etas, unit, prefixes):
    etas = etas[["time", "LL", "TLL", "SLL"]]
    t0 = pd.Timestamp(clean.UNITS[unit].timewindow_end)
    n_days = clean.test_days(unit)
    idx = bs.resample_index(n_days, 30, seed=SEED)
    out = {}
    for model, prefix in prefixes.items():
        runs = [read_run(f"{prefix}_seed_{s}") for s in SEEDS]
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
    report = {"C2a_AutoSTPP": {}, "C2b_DeepSTPP": {}, "imported": {}}
    for unit in ("SanJac_10", "SCEDC_30"):
        pub = df[df["dataset"] == unit]
        for s, v in seed_means(f"{unit}_autoint_stpp").items():
            row = pub[(pub["model"] == "AutoSTPP") & (pub["seed"] == s)].iloc[0]
            report["C2a_AutoSTPP"][f"{unit}_{s}"] = {**v, "published_tll": float(row["tll"]),
                                                     "published_sll": float(row["sll"]),
                                                     "match": bool(abs(v["tll"] - row["tll"]) <= 0.001
                                                                   and abs(v["sll"] - row["sll"]) <= 0.001)}
        dm = seed_means(f"{unit}_deep_stpp")
        if len(dm) == 3:
            tll, sll, n, sd_t, sd_s = means[unit]["DeepSTPP"]
            mt, ms = np.mean([v["tll"] for v in dm.values()]), np.mean([v["sll"] for v in dm.values()])
            report["C2b_DeepSTPP"][unit] = {
                "rerun_tll": float(mt), "rerun_sll": float(ms), "published_tll": tll, "published_sll": sll,
                "tolerance_tll": max(0.10, 2 * sd_t), "tolerance_sll": max(0.10, 2 * sd_s),
                "match": bool(abs(mt - tll) <= max(0.10, 2 * sd_t) and abs(ms - sll) <= max(0.10, 2 * sd_s))}
    lr = NPP_OUT / "lr_check.json"
    lr_check = json.loads(lr.read_text()) if lr.exists() else None
    report["lr_check"] = lr_check
    sources = {"SanJac_10": {"DeepSTPP": "SanJac_10_deep_stpp", "AutoSTPP": "SanJac_10_autoint_stpp"},
               "SCEDC_30": {"DeepSTPP": "SCEDC_30c_deep_stpp", "AutoSTPP": "SCEDC_30c_autoint_stpp"}}
    if lr_check and lr_check.get("winner") not in (None, "0p004"):
        sources["SanJac_10"]["AutoSTPP"] = f"SanJac_10_lr{lr_check['winner']}_autoint_stpp"
    for unit, models in sources.items():
        etas = pd.read_csv(SCORES / f"ETAS_judged_{unit}.csv", parse_dates=["time"])
        for model, prefix in models.items():
            m = matched(unit, prefix, etas["time"])
            if m is None:
                report["imported"][f"{model}_{unit}"] = "missing"
                continue
            t0 = pd.Timestamp(clean.UNITS[unit].timewindow_end)
            m["day"] = ((m["time"] - t0) // pd.Timedelta(days=1)).astype(int)
            m["model"] = model
            m.to_csv(SCORES / f"{model}_{unit}.csv", index=False)
            report["imported"][f"{model}_{unit}"] = {"source": prefix, "n": int(len(m)),
                                                    "mean": {c: float(m[c].mean()) for c in ("LL", "TLL", "SLL")}}
    report["ablation_pairs"] = ablation_pairs()
    write_json("npp.json", report)
    print(json.dumps(report["imported"], indent=1))


if __name__ == "__main__":
    main()
