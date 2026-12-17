"""The FEM ladders of the committed code, rerun on the pod (`run --part fem`), in place of the main run's desktop table.

Reads results/fem_runs.csv (the pod's table) and the desktop's data/cache/base/fem.pkl (the main run's FEM, solved with
smoothed-aggregation AMG, and the nodal values the Richardson table needs). Rows whose errors differ are solved again
here with the committed code for their values. Writes results/metrics_pod_fem.json: C1, C2, the P2 orders and the
Richardson table from the pod's errors; C4 to C6 with the desktop's PINN states against (a) the desktop's FEM times
with the corrected rows at their pod times, one machine apart from those rows, and (b) the pod's FEM times, faster
hardware for FEM. The main run's metrics.json stays as run. python -m pinn_vs_finite_elements.podfem"""

import csv
import json
import time

from . import fem_poisson as fp, problems as pb
from .report import (C4_PAIRS, _json_default, c1, c2, c4_pair, c5, c6, per_arch, richardson_table, states_of, theory,
                     unc_score, verdict)
from .run import Paths, env_info, log
from .score import rel_norm

SAME = 1e-4  # relative; the CSV keeps 6 significant digits


def key(r):
    return r["problem"], r["element"], int(r["n"]), r["arm"]


def corrected(row):
    """The committed code's solve of a Poisson row (AMG with the residual check and the direct fallback)."""
    p = row["problem"]
    basis, a = fp.discretise_and_solve(fp.SPECS[p], row["n"], int(row["element"][1:]))
    vals = fp.evaluate(basis, a, pb.eval_points(p))
    return {"e": rel_norm(vals, pb.truth(p)), "l2": fp.l2_error(fp.SPECS[p], basis, a), "values": vals,
            "solver_fallbacks": len(fp.FALLBACKS)}


def scores(fem, p0, p2):
    claims = {"C1a": c1(fem, "p1d"), "C1b": c1(fem, "p2d"), "C2a": c2(fem, "p1d"), "C2b": c2(fem, "p2d"),
              "C2c": c2(fem, "ac"), "C5a": c5(per_arch(p0, "p1d"), fem, "p1d"),
              "C5b": c5(per_arch(p0, "p2d"), fem, "p2d"), "C6": c6(fem, p0)}
    c4 = {f"{arm} {p}": c4_pair(states_of(p2 if arm == "P2" else p0, p), fem, p) for arm, p in C4_PAIRS}
    return claims, c4


def main():
    t0 = time.perf_counter()
    paths = Paths(False)
    pod = {key(r): r for r in csv.DictReader((paths.results / "fem_runs.csv").open())}
    desk = paths.load("fem")
    p0, p2 = paths.load("p0"), paths.load("stage1") + paths.load("stage2")
    main_claims = json.loads((paths.results / "metrics.json").read_text())["claims"]
    fem_pod, fem_desk, changed = [], [], []
    for d in desk:
        q = pod.pop(key(d))
        r = {**d, "e": float(q["e"]), "t": float(q["t_median"]), "times": [float(q["t_min"]), float(q["t_max"])],
             "t_eval": float(q["t_eval"]), "solver_fallbacks": int(q["amg_fallbacks"])}
        if abs(r["e"] / d["e"] - 1) > SAME:
            fp.FALLBACKS.clear()
            new = corrected(d)
            assert abs(new["e"] / r["e"] - 1) < SAME, (key(d), new["e"], r["e"])
            r.update(values=new["values"], l2=new["l2"])
            fem_desk.append({**d, **new, "t": r["t"], "times": r["times"]})
            changed.append({"row": key(d), "e_desktop_main_run": d["e"], "t_desktop_main_run": d["t"],
                            "e_pod": r["e"], "t_pod": r["t"], "e_here": new["e"],
                            "fallbacks_here": new["solver_fallbacks"]})
            log(f"corrected {key(d)}: e {d['e']:.4e} -> {new['e']:.4e}")
        else:
            fem_desk.append(d)
        fem_pod.append(r)
    assert not pod, f"pod rows missing on the desktop: {sorted(pod)}"
    rich = richardson_table(fem_pod)
    out = {"env_here": env_info(1), "wall_seconds_here": round(time.perf_counter() - t0, 1),
           "wall_note": "loaded machine, upper bound; not a result", "changed_rows": changed,
           "error_claims": {k: c(fem_pod, p) for k, c, p in (("C1a", c1, "p1d"), ("C1b", c1, "p2d"),
                                                             ("C2a", c2, "p1d"), ("C2b", c2, "p2d"),
                                                             ("C2c", c2, "ac"))},
           "theory": theory(fem_pod), "richardson": rich, "UNC_rule": unc_score(rich),
           "p1d_P2_floor": {f"n={n}": {"desktop": next(r["e"] for r in desk if r["problem"] == "p1d"
                                                        and r["element"] == "P2" and r["n"] == n),
                                       "pod": next(r["e"] for r in fem_pod if r["problem"] == "p1d"
                                                   and r["element"] == "P2" and r["n"] == n)} for n in (1024, 2048)}}
    for name, fem in (("desktop FEM times, corrected rows at pod times", fem_desk), ("pod FEM times", fem_pod)):
        claims, c4 = scores(fem, p0, p2)
        out[name] = {"claims": claims, "C4": c4, "verdict_rule_of_report_py": verdict({**main_claims, **claims}, c4)}
    (paths.results / "metrics_pod_fem.json").write_text(json.dumps(out, indent=1, default=_json_default))
    for name in ("desktop FEM times, corrected rows at pod times", "pod FEM times"):
        log(f"{name}: " + ", ".join(f"{k} L={v['L']}" for k, v in out[name]["C4"].items()))
    log(f"C1b {out['error_claims']['C1b']['slope']:.4f} {out['error_claims']['C1b']['ci95']}; UNC {out['UNC_rule']}")


if __name__ == "__main__":
    main()
