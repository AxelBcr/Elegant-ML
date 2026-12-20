"""Apply the PLAN.md / PLAN_REVIEW.md decision rules to results/results.json -> results/claims.json."""
import json

r = json.load(open("results/results.json"))
TOL = 1.10
out = {}
for t in "PQ":
    c = r[t]["comparisons"]
    def verdict(key):
        lo, hi = c[key]["ratio_ci95"]
        return "holds" if hi <= TOL else ("fails" if lo > TOL else "undecided")
    out[t] = {
        "C1_strict_abrams_vs_gbt": {**c["abrams_vs_gbt"], "decision": verdict("abrams_vs_gbt")},
        "C1_generous_abrams_scm_vs_gbt": {**c["abrams_scm_vs_gbt"], "decision": verdict("abrams_scm_vs_gbt")},
        "C1_generous_abrams_scm_sat_vs_gbt": {**c["abrams_scm_sat_vs_gbt"], "decision": verdict("abrams_scm_sat_vs_gbt")},
        "C2_abrams_vs_mean_ratio_ci": c["abrams_vs_mean"]["ratio_ci95"],
        "C2_abrams_vs_ridge_ratio_ci": c["abrams_vs_ridge"]["ratio_ci95"],
        "C2_abrams_vs_ridge_poly_ratio_ci": c["abrams_vs_ridge_poly"]["ratio_ci95"],
        "C3_max_cv_percent": max(v["cv_percent"] for v in r[t]["abrams_param_stability"].values()),
        "C3_pass_under_10pct": all(v["cv_percent"] < 10 for v in r[t]["abrams_param_stability"].values()),
        "C4_coverage": {m: v["coverage_mean"] for m, v in r[t]["conformal90"].items()},
        "C4_overall_within_85_95": {m: 0.85 <= v["coverage_mean"] <= 0.95 for m, v in r[t]["conformal90"].items()},
    }
    # point estimate inside its interval?
    out[t]["point_inside_ci_all"] = all(v["ratio_ci95"][0] <= v["point_ratio"] <= v["ratio_ci95"][1] and
                                        v["diff_ci95"][0] <= v["point_diff"] <= v["diff_ci95"][1] for v in c.values())
strict = {t: out[t]["C1_strict_abrams_vs_gbt"]["decision"] for t in "PQ"}
gen = {t: min(out[t]["C1_generous_abrams_scm_vs_gbt"]["decision"], out[t]["C1_generous_abrams_scm_sat_vs_gbt"]["decision"]) for t in "PQ"}
out["overall"] = {"strict_by_split": strict, "generous_by_split": gen,
                  "verdict_rule": "holds if C1 holds under P and Q; holds only under conditions if exactly one; does not hold if neither"}
json.dump(out, open("results/claims.json", "w"), indent=1)
print(json.dumps(out["overall"]), out["P"]["point_inside_ci_all"], out["Q"]["point_inside_ci_all"])
