"""Turn results/results.json into results/summary.md (tables quoted in README.md)."""
import json
r = json.load(open("results/results.json"))
L = []
f = lambda x, d=2: f"{x:.{d}f}"
for s, title in (("group", "S_group (primary): folds grouped by mix"), ("random", "S_random: shuffled row folds")):
    R = r[s]
    L += [f"## {title}", "", "| model | RMSE MPa | 95% CI | SD over 5 repeats | MAE | R2 | log-RMSE |", "|---|---|---|---|---|---|---|"]
    for m, v in R["metrics"].items():
        L.append(f"| {m} | {f(v['rmse'])} | {f(v['rmse_ci95'][0])}-{f(v['rmse_ci95'][1])} | {f(v['rmse_rep_sd'],3)} | {f(v['mae'])} | {f(v['r2'],3)} | {f(v['log_rmse'],3)} |")
    L += ["", "| RMSE ratio a/b | ratio | 95% CI | diff MPa | diff 95% CI | ratio in CI | diff in CI |", "|---|---|---|---|---|---|---|"]
    for k, v in R["ratios"].items():
        if k.startswith("rmse:"):
            L.append(f"| {k[5:]} | {f(v['ratio'],3)} | {f(v['ratio_ci95'][0],3)}-{f(v['ratio_ci95'][1],3)} | {f(v['diff'])} | {f(v['diff_ci95'][0])} to {f(v['diff_ci95'][1])} | {v['ratio_in_ci']} | {v['diff_in_ci']} |")
    L += ["", "Log-RMSE ratios (sensitivity):", ""]
    for k, v in R["ratios"].items():
        if k.startswith("log_rmse:"):
            L.append(f"- {k[9:]}: {f(v['ratio'],3)} [{f(v['ratio_ci95'][0],3)}, {f(v['ratio_ci95'][1],3)}]")
    L += ["", "Decisions by margin (upper/lower 95% bound of RMSE ratio vs 1+margin):", ""]
    for pair, d in R["decisions"].items():
        L.append(f"- {pair}: " + ", ".join(f"margin {float(k)*100:.0f}% -> {v}" for k, v in d.items()))
    L += ["", "RMSE by age bin (MPa):", "", "| bin | n | " + " | ".join(R['metrics']) + " |", "|---|---|" + "---|" * len(R["metrics"])]
    for b, v in R["rmse_by_age_bin"].items():
        L.append(f"| {b} | {v['n']} | " + " | ".join(f(v[m]) for m in R["metrics"]) + " |")
    c = R["coverage90_abrams5"]
    L += ["", f"Abrams-5 nominal 90% residual-quantile interval, held-out coverage: marginal {f(c['marginal'],3)}; "
          + ", ".join(f"{k} tercile {f(v,3)}" for k, v in c["by_strength_tercile"].items())
          + f" (tercile cuts {f(c['tercile_cuts_MPa'][0])}, {f(c['tercile_cuts_MPa'][1])} MPa)", "",
          "Abrams-5 parameters over the 25 refits:", "", "| param | mean | SD | CV | min | max |", "|---|---|---|---|---|---|"]
    for p, v in R["abrams5_params"].items():
        L.append(f"| {p} | {f(v['mean'],3)} | {f(v['sd'],3)} | {f(v['cv'],3)} | {f(v['min'],3)} | {f(v['max'],3)} |")
    L += ["", "Compute seconds by model: " + ", ".join(f"{m} {f(t,1)}" for m, t in R["timing_s"].items()), ""]
L += ["## Full-data fits (descriptive only)", "", json.dumps(r["full_data_fit"]), ""]
t = json.load(open("results/timing.json"))
L += [f"Total compute: {f(t['total_seconds'],1)} s", ""]
open("results/summary.md", "w").write("\n".join(L))
print("\n".join(L[:30]))
