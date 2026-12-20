"""Do statsmodels and mord reach the same unpenalised OLR optimum? Compare log-likelihood."""
import numpy as np, pandas as pd, mord, warnings
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel
d = pd.read_csv("data/winequality-red.csv", sep=";")
Xs = StandardScaler().fit_transform(d.drop(columns="quality")); y = d.quality.to_numpy() - 3
out = {}
for meth in ["bfgs", "lbfgs", "nm"]:
    r = OrderedModel(y, Xs, distr="logit").fit(method=meth, maxiter=5000, disp=0)
    out[f"statsmodels_{meth}"] = dict(llf=float(r.llf), fixed_acidity=float(r.params[0]), density=float(r.params[7]))
m = mord.LogisticAT(alpha=0, max_iter=5000).fit(Xs, y)
p = m.predict_proba(Xs); out["mord"] = dict(llf=float(np.log(p[np.arange(len(y)), y]).sum()), fixed_acidity=float(m.coef_[0]), density=float(m.coef_[7]))
import json; json.dump(out, open("results/olr_fit_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
