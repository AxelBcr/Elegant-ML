"""Parameter recovery for A0 on simulated data (run from the project root: uv run python tests/test_recovery.py)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from models import Abrams

rng = np.random.default_rng(1)
n = 800
X = pd.DataFrame({"cement": rng.uniform(150, 540, n), "slag": 0.0, "ash": 0.0, "water": rng.uniform(120, 250, n),
                  "sp": 0.0, "coarse": 1000.0, "fine": 800.0, "age": rng.choice([3, 7, 14, 28, 56, 90, 180, 365], n)})
true = np.array([np.log(90.0), 2.0, 0.15])
y = np.exp(true[0] - true[1] * X.water / X.cement) * X.age ** true[2] * np.exp(rng.normal(0, 0.05, n))
m = Abrams("A0").fit(X, y)
print("true", true, "fit", m.theta_)
assert np.allclose(m.theta_, true, atol=[0.1, 0.15, 0.02]), "A0 parameters not recovered"
print("OK")
