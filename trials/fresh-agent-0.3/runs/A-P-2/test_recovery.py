"""Parameter recovery on simulated data: simulate from known Abrams parameters, refit, compare."""
import json
import numpy as np
import pandas as pd
from models import Abrams, load

rng = np.random.default_rng(0)
real = load()
out = {}
for name, mk, true in [
    ("abrams3_hyper", lambda: Abrams("c", "hyper"), [140.0, 1.4, 9.0]),
    ("abrams3_power", lambda: Abrams("c", "power"), [70.0, 1.4, 0.18]),
    ("abrams5_hyper", lambda: Abrams("eff", "hyper"), [140.0, 1.4, 9.0, 0.6, 0.3]),
    ("abrams6_hyper", lambda: Abrams("eff", "hyper", sp=True), [140.0, 1.4, 9.0, 0.6, 0.3, 0.05]),
]:
    m = mk()
    m.p_ = np.array(true)
    clean = m.predict(real)
    y = clean + rng.normal(0, 4.0, len(real))  # 4 MPa noise ~ realistic
    fit = mk().fit(real, y)
    rel = np.abs(fit.p_ - true) / np.abs(true)
    out[name] = {"true": true, "fit": fit.p_.round(4).tolist(), "max_rel_err": float(rel.max())}
    print(name, out[name])
json.dump(out, open("results/recovery.json", "w"), indent=1)
assert out["abrams3_hyper"]["max_rel_err"] < 0.1 and out["abrams3_power"]["max_rel_err"] < 0.1
