"""Descriptive: unpenalised OLR on all data (statsmodels) + 200 bootstrap refits (mord alpha=0) for coefficient stability."""
import numpy as np, pandas as pd, mord
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel

d = pd.read_csv("data/winequality-red.csv", sep=";")
cols = [c for c in d.columns if c != "quality"]
Xs = StandardScaler().fit_transform(d[cols]); y = d.quality.to_numpy() - 3
res = OrderedModel(y, Xs, distr="logit").fit(method="bfgs", maxiter=500, disp=0)
out = pd.DataFrame(dict(feature=cols, coef=res.params[:11], se=res.bse[:11], p=res.pvalues[:11]))
rng = np.random.default_rng(5); B = []
for _ in range(200):
    i = rng.integers(0, len(y), len(y))
    B.append(mord.LogisticAT(alpha=0, max_iter=2000).fit(Xs[i], y[i]).coef_)
B = np.array(B)
out["boot_sd"] = B.std(0); out["sign_agreement"] = [max((B[:, j] > 0).mean(), (B[:, j] < 0).mean()) for j in range(11)]
out["mord_full_coef"] = mord.LogisticAT(alpha=0, max_iter=2000).fit(Xs, y).coef_
out.to_csv("results/olr_coefficients.csv", index=False)
pd.DataFrame(dict(threshold_params=res.params[11:])).to_csv("results/olr_thresholds.csv", index=False)
print(out.round(3).to_string()); print("thresholds (statsmodels increments):", res.params[11:])
