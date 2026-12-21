"""Parameter recovery: simulate from A3 at the real design points, refit, compare. Run: uv run python tests/test_recovery.py"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import Abrams, load

import os
REAL = "--real" in sys.argv  # --real: simulate at the fitted values from the real data
TRUE = np.array([55.67, 2.385, 0.22, 0.81, 0.62, 0.41]) if REAL else np.array([55.0, 1.2, 0.18, 0.35, 0.25, 0.6])
NAMES = ["A", "B", "m", "k_s", "k_f", "k_p"]


def main():
    _, X, _, _ = load()
    rng = np.random.default_rng(0)
    est = []
    for _ in range(20):
        m = Abrams("scm")
        y = m._f(TRUE, X) + rng.normal(0, 4.0, len(X))
        est.append(m.fit(X, y).params_)
    est = np.array(est)
    med = np.median(est, 0)
    rel = np.abs(med - TRUE) / TRUE
    out = {n: {"true": t, "median_est": float(e), "rel_err": float(r), "sd": float(s)}
           for n, t, e, r, s in zip(NAMES, TRUE, med, rel, est.std(0))}
    Path(__file__).resolve().parent.parent.joinpath("results", "recovery_realfit.json" if REAL else "recovery.json").write_text(json.dumps(out, indent=1))
    for n, v in out.items():
        print(n, v)
    bad = [n for n, v in out.items() if v["rel_err"] > 0.10]
    print("FAIL (>10% median error): ", bad if bad else "none")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
