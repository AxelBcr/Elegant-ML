import pandas as pd, json
d = pd.read_csv("data/raw/hour.csv")
out = {
    "rows": len(d), "cols": list(d.columns),
    "missing_total": int(d.isna().sum().sum()),
    "duplicate_rows": int(d.duplicated().sum()),
    "duplicate_dteday_hr": int(d.duplicated(["dteday", "hr"]).sum()),
    "date_min": d.dteday.min(), "date_max": d.dteday.max(),
    "n_days": int(d.dteday.nunique()),
    "hours_possible": int(d.dteday.nunique() * 24),
    "missing_hours": int(d.dteday.nunique() * 24 - len(d)),
    "cnt_eq_casual_plus_registered": bool((d.cnt == d.casual + d.registered).all()),
    "describe": json.loads(d[["casual", "registered", "cnt", "temp", "atemp", "hum", "windspeed"]].describe().to_json()),
    "weathersit_counts": d.weathersit.value_counts().sort_index().to_dict(),
    "zero_casual_share": float((d.casual == 0).mean()),
    "zero_registered_share": float((d.registered == 0).mean()),
    "mean_var_casual": [float(d.casual.mean()), float(d.casual.var())],
    "mean_var_registered": [float(d.registered.mean()), float(d.registered.var())],
    "leakage_note": "casual+registered==cnt, so cnt must not be a feature; instant is a time index and is not used as a feature.",
}
json.dump(out, open("results/screening.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:3000])
