"""Import the RunPod outputs: per-event NPP scores into data/scores/, the C2 checks into results/npp.json.

    tar xzf data/npp/npp_out_A.tgz -C data/npp/      (and B, C, D when run)
    uv run python -m etas_vs_neural_point_processes.import_npp
"""

import json

import numpy as np
import pandas as pd

from . import clean
from .clean import SCORES
from .run import published, write_json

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
    write_json("npp.json", report)
    print(json.dumps(report["imported"], indent=1))


if __name__ == "__main__":
    main()
