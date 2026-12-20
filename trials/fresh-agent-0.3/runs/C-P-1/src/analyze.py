"""Summaries and paired comparisons vs ordinal logit from results/folds.csv; also OL coefficients on full data."""
import numpy as np, pandas as pd
from scipy import stats

f = pd.read_csv("results/folds.csv")
MARGIN = 0.03
METRICS = ["qwk", "acc", "within1", "mae", "logloss"]
out = []

summ = f.groupby(["scheme", "model"])[METRICS].agg(["mean", "std"]).round(4)
summ.to_csv("results/summary.csv")

rows = []
for scheme, g in f.groupby("scheme"):
    piv = {m: g.pivot_table(index=["repeat", "fold"], columns="model", values=m) for m in ["qwk", "acc", "within1", "mae"]}
    n_tr = g[g.model == "ordinal_logit"].sort_values(["repeat", "fold"])
    ratio = (n_tr.n_test / n_tr.n_train).mean()
    for comp in piv["qwk"].columns:
        if comp == "ordinal_logit":
            continue
        r = dict(scheme=scheme, comparator=comp)
        for m, p in piv.items():
            d = (p[comp] - p["ordinal_logit"]).to_numpy()
            k = len(d)
            se = np.sqrt(d.var(ddof=1) * (1 / k + ratio))
            t = stats.t.ppf(0.975, k - 1)
            r[f"{m}_diff"], r[f"{m}_lo"], r[f"{m}_hi"] = d.mean(), d.mean() - t * se, d.mean() + t * se
        rows.append(r)
pd.DataFrame(rows).round(4).to_csv("results/paired_vs_ordinal_logit.csv", index=False)

# Ordinal logit full-data fit: odds ratios per 1 SD (interpretability) and proportional-odds sanity check
import warnings; warnings.filterwarnings("ignore")
from statsmodels.miscmodels.ordinal_model import OrderedModel
df = pd.read_csv("data/winequality-red.csv", sep=";")
X = df.drop(columns="quality"); Z = (X - X.mean()) / X.std()
m = OrderedModel(df["quality"].to_numpy(), Z.to_numpy(), distr="logit").fit(method="bfgs", disp=False, maxiter=1000)
k = X.shape[1]
co = pd.DataFrame({"feature": X.columns, "coef_per_sd": m.params[:k], "odds_ratio_per_sd": np.exp(m.params[:k]),
                   "se": m.bse[:k]})
co["z"] = co.coef_per_sd / co.se
co.round(4).to_csv("results/ordinal_logit_coefficients.csv", index=False)

# Duplicate stats and class counts
dup = X.duplicated(keep="first").sum()
with open("results/data_facts.txt", "w") as fh:
    fh.write(f"rows {len(df)}\nexact duplicate input rows (beyond first copy) {dup}\n")
    fh.write("grade counts\n" + df.quality.value_counts().sort_index().to_string() + "\n")
    fh.write(f"majority share {df.quality.value_counts(normalize=True).max():.4f}\n")
    fh.write(f"OL full-data log-likelihood {m.llf:.1f}, params {len(m.params)}\n")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(summ.xs("grouped", level=0)[[("qwk", "mean"), ("qwk", "std"), ("acc", "mean"), ("within1", "mean"), ("mae", "mean"), ("logloss", "mean")]])
print(summ.xs("random", level=0)[[("qwk", "mean"), ("qwk", "std"), ("acc", "mean"), ("within1", "mean"), ("mae", "mean"), ("logloss", "mean")]])
print(pd.DataFrame(rows).round(3)[["scheme", "comparator", "qwk_diff", "qwk_lo", "qwk_hi", "acc_diff", "acc_lo", "acc_hi"]])
print(co.round(3)); print(open("results/data_facts.txt").read())
