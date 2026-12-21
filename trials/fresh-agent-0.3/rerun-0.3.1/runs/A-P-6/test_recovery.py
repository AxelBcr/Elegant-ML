"""Parameter recovery on simulated data: the Abrams fitter must recover known parameters."""
import numpy as np, pandas as pd
from run import Abrams

rng = np.random.RandomState(0)
n = 1000
X = pd.DataFrame(dict(cement=rng.uniform(100, 540, n), slag=rng.uniform(0, 300, n) * (rng.rand(n) < .5),
                      flyash=rng.uniform(0, 200, n) * (rng.rand(n) < .5), water=rng.uniform(120, 240, n),
                      age=rng.choice([1, 3, 7, 14, 28, 56, 90, 180, 365], n).astype(float)))
true = dict(A=110.0, b=2.2, k=0.25, s=0.4, g=0.2)
m = Abrams(True, "power")
m.p = np.log([true["A"], true["b"], true["k"], true["s"], true["g"]])
y = m.predict(X) + rng.normal(0, 3, n)
fit = Abrams(True, "power").fit(X, y)
rec = fit.params()
print("true", true, "\nrecovered", rec)
for k_true, k_rec in zip(true.values(), rec.values()):
    assert abs(k_rec / k_true - 1) < 0.1, (k_true, k_rec)
print("OK: all parameters within 10%")
