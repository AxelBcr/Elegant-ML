"""Parameter-recovery test: simulate from the 5-parameter Abrams model on the real mixes, refit, compare."""
import json, sys, types
import numpy as np
sys.argv = ["x"]
src = open("run.py").read().split("R = {")[0]       # model definitions only (no experiments)
ns = {}; exec(compile(src, "run_defs", "exec"), ns)
Abrams, X = ns["Abrams"], ns["X"]
true = np.array([110.0, 1.4, 0.35, 0.45, 0.30])     # A, B, s, k_slag, k_ash
rng = np.random.RandomState(0); out = []
for _ in range(20):
    ys = Abrams(scm=True)._pred(true, X) + rng.normal(0, 4.0, len(X))
    out.append(Abrams(scm=True).fit(X, ys).th)
out = np.array(out)
rep = {"true": true.tolist(), "mean_est": out.mean(0).tolist(), "sd_est": out.std(0).tolist(),
       "max_abs_rel_bias": float(np.max(np.abs(out.mean(0) - true) / true))}
json.dump(rep, open("results/recovery.json", "w"), indent=1); print(rep)
