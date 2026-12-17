"""Cause of the error floor of the P-1D P2 ladder (the judge's open check, outside the plan): cond(K) times the machine
epsilon; the error after iterative refinement whose residuals are computed exactly in rational arithmetic, which
removes the round-off of the linear solve and keeps the assembled K and b; and the error under other quadrature orders,
which change only how the same integrals are rounded. python -m pinn_vs_finite_elements.floor"""

import json
import os
import time
from fractions import Fraction

import numpy as np
from scipy.sparse.linalg import splu

from . import fem_poisson as fp, problems as pb
from .run import Paths, env_info, log
from .score import rel_norm

EPS = float(np.finfo(float).eps)
STEPS = 3
INTORDERS = (6, 7, 8, 10)  # 6 is the ladder's


def exact_residual(A, b, x):
    """b - A x rounded once to float64, each entry summed exactly."""
    A = A.tocsr()
    xf = [Fraction(v) for v in x.tolist()]
    r = np.empty(len(b))
    for i in range(A.shape[0]):
        s = Fraction(b[i])
        for j in range(A.indptr[i], A.indptr[i + 1]):
            s -= Fraction(A.data[j]) * xf[A.indices[j]]
        r[i] = float(s)
    return r


def main():
    t0 = time.perf_counter()
    X, truth = pb.eval_points("p1d"), pb.truth("p1d")
    rows = []
    for n in (256, 512, 1024, 2048):
        row = {"n": n}

        def refined(A, b):
            lu = splu(A.tocsc())
            x = lu.solve(b)
            bnorm = np.linalg.norm(b)
            row["unknowns_interior"] = A.shape[0]
            lam = np.linalg.eigvalsh(A.toarray())
            row["cond_2"] = float(lam[-1] / lam[0])
            row["cond_eps"] = row["cond_2"] * EPS
            row["relres_direct"] = float(np.linalg.norm(exact_residual(A, b, x)) / bnorm)
            row["x_direct"] = x.copy()
            for _ in range(STEPS):
                d = lu.solve(exact_residual(A, b, x))
                x = x + d
            row["last_correction_rel"] = float(np.linalg.norm(d) / np.linalg.norm(x))
            row["relres_refined"] = float(np.linalg.norm(exact_residual(A, b, x)) / bnorm)
            return x

        basis, a = fp.discretise_and_solve(fp.SPECS["p1d"], n, 2, refined)
        a_direct = a.copy()
        interior = np.setdiff1d(np.arange(basis.N), basis.get_dofs().all())
        a_direct[interior] = row.pop("x_direct")
        row["e_direct"] = rel_norm(fp.evaluate(basis, a_direct, X), truth)
        row["e_refined"] = rel_norm(fp.evaluate(basis, a, X), truth)
        assert row["last_correction_rel"] <= 4 * EPS, row  # refinement converged to float64 precision
        row["e_direct_by_intorder"] = {
            q: rel_norm(fp.evaluate(*fp.discretise_and_solve(fp.SPECS["p1d"], n, 2, "direct", q), X), truth)
            for q in INTORDERS}
        rows.append(row)
        log(f"floor n={n}: {row}")
    for r in rows:
        r["e_order3_from_256"] = rows[0]["e_refined"] * (256 / r["n"]) ** 3
    out = {"env": env_info(1, os.environ.get("OMP_NUM_THREADS", "BLAS default")),
           "wall_seconds": round(time.perf_counter() - t0, 1),
           "wall_note": "loaded machine, upper bound; not a result",
           "refinement_steps": STEPS, "floor_in_fem_runs": 5.41382e-11, "rows": rows}
    (Paths(False).results / "floor_condition.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
