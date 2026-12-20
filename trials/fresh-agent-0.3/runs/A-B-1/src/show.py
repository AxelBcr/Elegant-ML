import json

r = json.load(open("results/results.json"))
for t in "PQ":
    print("== split", t)
    for m, v in r[t]["models"].items():
        print(f'{m:15s} rmse {v["rmse_mean_over_repeats"]:.2f} sd {v["rmse_repeat_sd"]:.2f} mae {v["mae"]:.2f} r2 {v["r2"]:.3f} mape {v["mape_percent"]:.1f} rmselog {v["rmse_log"]:.3f}')
    for k, v in r[t]["comparisons"].items():
        print(f'{k:28s} ratio {v["point_ratio"]:.3f} {[round(x, 3) for x in v["ratio_ci95"]]} diff {v["point_diff"]:.2f} {[round(x, 2) for x in v["diff_ci95"]]}')
    print(r[t]["abrams_param_stability"], r[t]["abrams_fits_at_bound"])
    print(json.dumps(r[t]["conformal90"]))
print({k: v for k, v in r.items() if k.startswith("full")}, r["elapsed_seconds"])
