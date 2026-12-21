"""Make results/tables.md from summary_*.json (every README number comes from these files)."""
import json
L = []
for s in ("grouped", "random"):
    r = json.load(open(f"results/summary_{s}.json"))
    L.append(f"\n## Split: {s} (5 folds x 5 repeats; {r['n_rows']} rows, {r['n_mixes']} mixes)\n")
    L.append("| model | RMSE MPa [95% CI] | MAE | R2 | RMSE ratio to G1 [95% CI] | verdict 5% / 10% / 25% margin | 90% interval coverage | SD of RMSE over 5 repeats |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m, v in r["models"].items():
        d = r["ratio_vs_G1"].get(m); dc = r["decisions"].get(m)
        ra = f"{d['ratio']:.2f} [{d['ratio_lo']:.2f}, {d['ratio_hi']:.2f}]" if d else "1 (reference)"
        dv = " / ".join(dc[f"margin_{k}pct"] for k in (5, 10, 25)) if dc else ""
        L.append(f"| {m} | {v['rmse']:.2f} [{v['rmse_lo']:.2f}, {v['rmse_hi']:.2f}] | {v['mae']:.2f} | {v['r2']:.3f} | {ra} | {dv} | {v['cov90']:.3f} | {v['rmse_repeat_sd']:.3f} |")
    if s == "grouped":
        L.append("\nRMSE difference to G1 (MPa) [95% CI]:\n")
        for m, d in r["ratio_vs_G1"].items():
            L.append(f"- {m}: {d['diff']:.2f} [{d['diff_lo']:.2f}, {d['diff_hi']:.2f}]")
        L.append("\n### Parameter stability over the 25 outer-fold fits (mean, SD, relative SD, share of fits at a bound)\n")
        for m, d in r["param_stability"].items():
            L.append(f"- {m}: " + "; ".join(
                f"{p} {v['mean']:.3f}, {v['sd']:.3f}, " + (f"{v['rel_sd']:.2f}" if v['rel_sd'] is not None else "n/a") + f", {v['frac_at_bound']:.2f}"
                for p, v in d.items()))
        nf = r["noise_floor"]
        L.append(f"\nReplicate noise floor: {nf['n_dup_groups']} groups of exact-duplicate rows (same mix and age), pooled SD of strength {nf['pooled_sd']:.2f} MPa.")
open("results/tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
