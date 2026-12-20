"""POST HOC (added after seeing results): parameter stability of the as-specified GLM across the 6 rolling folds,
using identifiable contrasts (the first stability metric in run.py was invalid: full one-hot + intercept is not identified
and tuned configs differ per fold). Usage: uv run python src/post_hoc.py data_raw"""
import sys, json, runpy, io, contextlib
import numpy as np, pandas as pd
from sklearn.linear_model import PoissonRegressor

# reuse data prep and glm_fit from run.py without executing the main block
src = open("src/run.py").read().split("# ---------------- main ----------------")[0]
ns = {"__name__": "lib"}
sys.argv = ["x", sys.argv[1]]
exec(compile(src, "run_lib", "exec"), ns)
D, rolling_folds, glm_fit, TARGETS = ns["D"], ns["rolling_folds"], ns["glm_fit"], ns["TARGETS"]

SPEC = dict(alpha=0, spline=False, dt="hr_wd")
rows = []
for fi, (tr, te, _, _) in enumerate(rolling_folds()):
    for tg in TARGETS:
        pipe = glm_fit(tr, tr[tg], SPEC)
        ct, glm = pipe[0], pipe[1]
        names = list(ct.get_feature_names_out()); co = dict(zip(names, glm.coef_))
        sc = dict(zip(["hum", "windspeed", "t"], ct.named_transformers_["l"].scale_))
        sc_temp = ct.named_transformers_["l2"].scale_[0]
        q = {}
        for v in ["hum", "windspeed", "t"]: q[f"{v}_per_unit"] = co[f"l__{v}"] / sc[v]
        q["temp_per_unit"] = co["l2__temp"] / sc_temp
        for s in (2, 3, 4): q[f"season{s}_vs_1"] = co[f"c__season_{s}"] - co["c__season_1"]
        for w in (2, 3): q[f"weather{w}_vs_1"] = co[f"c__weathersit_{w}"] - co["c__weathersit_1"]
        for wd in (0, 1):
            for h in (8, 12, 17, 3):
                q[f"hour{h}_vs_hour0_workingday{wd}"] = co[f"c__hr_wd_{h}_{wd}"] - co[f"c__hr_wd_0_{wd}"]
        rows += [dict(fold=fi, target=tg, quantity=k, value=v) for k, v in q.items()]
R = pd.DataFrame(rows)
R.to_csv("results/glm_asspecified_contrasts_posthoc.csv", index=False)
g = R.groupby(["target", "quantity"]).value
S = pd.DataFrame(dict(mean=g.mean(), sd=g.std(), min=g.min(), max=g.max(),
                      sign_stable=g.apply(lambda x: bool((x > 0).all() or (x < 0).all())))).reset_index()
S["cv_abs"] = S.sd / S["mean"].abs()
S.to_csv("results/glm_asspecified_stability_posthoc.csv", index=False)
n_params = {tg: int(len(glm_fit(D, D[tg], SPEC)[1].coef_)) + 1 for tg in TARGETS}
out = dict(n_quantities=int(len(S)), share_sign_stable=float(S.sign_stable.mean()),
           median_cv_abs=float(S.cv_abs.median()),
           n_columns_plus_intercept_per_target_full_data=n_params,
           unstable_quantities=S[~S.sign_stable][["target", "quantity"]].values.tolist())
json.dump(out, open("results/glm_stability_posthoc.json", "w"), indent=1)
print(json.dumps(out, indent=1)); print(S.round(3).to_string())
