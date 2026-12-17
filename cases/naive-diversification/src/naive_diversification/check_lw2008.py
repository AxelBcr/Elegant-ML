"""Check after the verified pass: the C7a Sharpe-ratio tests of min-c, lw-min and vt against 1/N with the inference
Ledoit and Wolf (2008) recommend (prewhitened quadratic-spectral HAC, studentised circular block bootstrap).

Writes results/check_lw2008.json and leaves metrics.json and targets.json as they are.

uv run python -m naive_diversification.check_lw2008
"""

import json

from .run import M, PUBLIC, RESULTS, _plain, verified_base  # first: run sets one BLAS thread before numpy loads
from .data import load
from .inference import hac_qs_prewhitened, hac_tests, studentised_bootstrap_sharpe
from .metrics import backtest, sharpe

ARMS = ("min-c", "lw-min", "vt")
BLOCKS = (4, 6, 8, 10, 12)


def main() -> None:
    res = {}
    for name in PUBLIC:
        ds = load("V2024", name, 196307, 202412)  # C7a: the a_1973_2024 sample of part c7
        bt = backtest(ds, M, ["1/N", *ARMS])
        rn = bt.returns["1/N"]
        res[name] = {"eval": [int(bt.dates[0]), int(bt.dates[-1])], "sharpe_1/N": sharpe(rn), "arms": {}}
        for a in ARMS:
            r = bt.returns[a]
            bart, qs = hac_tests(r, rn), hac_tests(r, rn, lrcov=hac_qs_prewhitened)
            boot = {b: studentised_bootstrap_sharpe(r, rn, b) for b in BLOCKS}
            res[name]["arms"][a] = {
                "sharpe": sharpe(r),
                "hac_bartlett": {"z": bart["z_sharpe"], "p": bart["p_sharpe"]},
                "hac_qs_prewhitened": {"z": qs["z_sharpe"], "p": qs["p_sharpe"]},
                "studentised_bootstrap": boot}

    def view(test, block=None):
        """The C7a results under one test, in the shape verified_base reads."""
        out = {}
        for name, d in res.items():
            out[name] = {"arms": {}}
            for a, row in d["arms"].items():
                z = row["hac_qs_prewhitened"]["z"] if block else row[test]["z"]
                p = row["studentised_bootstrap"][block]["p_one"] if block else row[test]["p"]
                out[name]["arms"][a] = {"hac_z_sharpe": z, "hac_p_sharpe": p}
        return out

    tests = {"hac_bartlett (plan)": view("hac_bartlett"), "hac_qs_prewhitened": view("hac_qs_prewhitened")}
    tests |= {f"studentised_bootstrap_b{b}": view(None, b) for b in BLOCKS}
    summary = {}
    for label, v in tests.items():
        loses = {a: [n for n in PUBLIC if v[n]["arms"][a]["hac_z_sharpe"] > 0 and v[n]["arms"][a]["hac_p_sharpe"] < 0.05]
                 for a in ARMS}
        wins = {a: [n for n in PUBLIC if v[n]["arms"][a]["hac_z_sharpe"] < 0 and v[n]["arms"][a]["hac_p_sharpe"] < 0.05]
                for a in ARMS}
        summary[label] = {"1/N_loses_on": loses, "1/N_wins_on": wins,
                          "datasets_where_1/N_loses_to_lw-min_or_vt": sorted({n for a in ("lw-min", "vt")
                                                                               for n in loses[a]}),
                          "BASE_plan_rule": verified_base(v)["BASE"],
                          "BASE_with_vt": verified_base(v, ARMS)["BASE"]}
        print(f"{label:28s} 1/N loses: " + "; ".join(f"{a} {len(n)} {n}" for a, n in loses.items())
              + f" | BASE plan {summary[label]['BASE_plan_rule']}, with vt {summary[label]['BASE_with_vt']}")
    (RESULTS / "check_lw2008.json").write_text(json.dumps(_plain({"datasets": res, "summary": summary}), indent=1))


if __name__ == "__main__":
    main()
