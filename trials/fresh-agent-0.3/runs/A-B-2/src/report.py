"""Builds results/tables.md and results/claims.json from summary.json. usage: report.py results/"""
import json, sys
R = sys.argv[1]
s = json.load(open(f"{R}/summary.json"))
L = []
f = lambda x: f"{x:.2f}"
for sp, nm in [("P", "P: recipe-grouped 5-fold x5 (primary)"), ("S", "S: random-row 5-fold x5 (leaky)")]:
    L += [f"\n### Split {nm}\n", "| model | RMSE MPa | 95% CI | sd over repeats | MAE | R2 |", "|---|---|---|---|---|---|"]
    for m in ["T", "L", "E1", "E2", "R", "G"]:
        d = s[f"{sp}/{m}"]
        L.append(f"| {m} | {f(d['rmse'])} | {f(d['rmse_ci95'][0])}-{f(d['rmse_ci95'][1])} | {d['rmse_rep_sd']:.3f} | {f(d['mae'])} | {d['r2']:.3f} |")
    L += ["", "| ratio of RMSE | point | 95% CI | CI contains point |", "|---|---|---|---|"]
    for k in ["E1_over_G", "E2_over_G", "R_over_G", "E1_over_T", "E2_over_E1", "E1_over_L", "E1_over_R"]:
        d = s[f"{sp}/ratio_{k}"]
        L.append(f"| {k} | {d['point']:.3f} | {d['ci95'][0]:.3f}-{d['ci95'][1]:.3f} | {d['contains_point']} |")
L += ["\n### E1/E2 parameters across the 25 split-P refits\n", "| param | mean | sd | CV | min | max |", "|---|---|---|---|---|---|"]
for k, d in s["param_stability_P"].items():
    L.append(f"| {k} | {d['mean']:.3f} | {d['sd']:.3f} | {d['cv']:.3f} | {d['min']:.3f} | {d['max']:.3f} |")
L += ["\n### Split-conformal 90% intervals (held-out coverage)\n", "| split/model | coverage | sd over folds | half-width MPa | cov. low/mid/high strength tercile |", "|---|---|---|---|---|"]
for k, d in s["conformal90"].items():
    L.append(f"| {k} | {d['coverage_mean']:.3f} | {d['coverage_fold_sd']:.3f} | {d['halfwidth_mean']:.2f} | {d['cov_t0']:.2f}/{d['cov_t1']:.2f}/{d['cov_t2']:.2f} |")
open(f"{R}/tables.md", "w").write("\n".join(L))

tol = 1.10
def verdict(sp, a):
    lo, hi = s[f"{sp}/ratio_{a}_over_G"]["ci95"]
    return "supported" if hi <= tol else ("refuted" if lo > tol else "open")
cl = {"C1_E1_P": verdict("P", "E1"), "C2_E1_S": verdict("S", "E1"), "C6_E2_P": verdict("P", "E2"), "E2_S": verdict("S", "E2"),
      "C3_E1_beats_mean_P": s["P/ratio_E1_over_T"]["ci95"][1] < 1,
      "C4_param_cv_max": max(d["cv"] for k, d in s["param_stability_P"].items() if k.startswith("E1")),
      "C4_pass": max(d["cv"] for k, d in s["param_stability_P"].items() if k.startswith("E1")) <= 0.10,
      "C5_E1_P_cov": s["conformal90"]["P/E1"]["coverage_mean"],
      "C5_pass": 0.85 <= s["conformal90"]["P/E1"]["coverage_mean"] <= 0.95,
      "n_groups": s["n_groups"], "runtime_seconds": s["runtime_seconds_total"]}
json.dump(cl, open(f"{R}/claims.json", "w"), indent=1)
print("\n".join(L)); print(cl)
