"""Post-hoc check outside the plan (it does not enter the verdict): P3 to P6 elements on P-1D, timed like the ladders,
and the dominance of the P2 PINN states against the frontier with them. python -m pinn_vs_finite_elements.posthoc"""

import json

from . import search, tasks
from .report import c4_pair, states_of
from .run import Paths, env_info, log, run_jobs


def main():
    paths = Paths(False)
    fem = paths.load("fem")
    p2 = paths.load("stage1", []) + paths.load("stage2", [])
    jobs = [{"problem": "p1d", "element": f"P{p}", "n": n, "arm": "post-hoc"} for p in (3, 4, 5, 6)
            for n in search.pow2(4, 64)]
    with tasks.pool(8) as ex:
        rows = run_jobs(ex, jobs, tasks.fem_task, "post-hoc high degree")
    states = states_of(p2, "p1d")
    out = {"env": env_info(8),
           "fem": sorted(({k: r[k] for k in ("element", "n", "unknowns", "e", "t")} for r in rows),
                         key=lambda r: (r["element"], r["n"])),
           "P2 p1d, planned frontier": c4_pair(states, fem, "p1d"),
           "P2 p1d, frontier with P3 to P6": c4_pair(states, fem + rows, "p1d")}
    (paths.results / "posthoc_high_degree.json").write_text(json.dumps(out, indent=1))
    log(f"post-hoc: {out['P2 p1d, frontier with P3 to P6']['L']} ({out['P2 p1d, frontier with P3 to P6']['reading']})")


if __name__ == "__main__":
    main()
