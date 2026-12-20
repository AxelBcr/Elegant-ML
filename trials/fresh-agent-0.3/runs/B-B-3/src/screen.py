"""Data screening, no model fit."""
import pandas as pd, json, sys
d = pd.read_csv(sys.argv[1] + "/hour.csv", parse_dates=["dteday"])
full = pd.date_range(d.dteday.min(), d.dteday.max() + pd.Timedelta(hours=23), freq="h")
d["ts"] = d.dteday + pd.to_timedelta(d.hr, unit="h")
r = {
 "rows": len(d), "cols": list(d.columns), "missing_total": int(d.isna().sum().sum()),
 "duplicate_rows": int(d.duplicated().sum()), "duplicate_timestamps": int(d.ts.duplicated().sum()),
 "date_min": str(d.dteday.min().date()), "date_max": str(d.dteday.max().date()),
 "hours_expected_in_span": int(len(full)), "hours_missing_from_span": int(len(full) - len(d)),
 "cnt_equals_casual_plus_registered": bool((d.cnt == d.casual + d.registered).all()),
 "is_sorted_by_time": bool(d.ts.is_monotonic_increasing),
 "ranges": d[["temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt"]].agg(["min", "max", "mean"]).round(3).to_dict(),
 "hum_zero_rows": int((d.hum == 0).sum()),
 "weathersit_counts": {int(k): int(v) for k, v in d.weathersit.value_counts().sort_index().items()},
 "rows_per_year": {int(k): int(v) for k, v in d.yr.value_counts().sort_index().items()},
 "var_over_mean_cnt": float(d.cnt.var() / d.cnt.mean()),
 "var_over_mean_casual": float(d.casual.var() / d.casual.mean()),
 "var_over_mean_registered": float(d.registered.var() / d.registered.mean()),
 "zero_casual_share": float((d.casual == 0).mean()),
 "leak_note": "casual, registered, cnt are outcomes; instant and dteday are index/time; no feature derived from the target",
}
json.dump(r, open("results/screening.json", "w"), indent=1, default=str)
print(json.dumps(r, indent=1, default=str))
