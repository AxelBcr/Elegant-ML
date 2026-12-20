# Frozen choices (written before any model run)

- Claim: Poisson GLM (casual and registered fitted separately, predictions summed) forecasts hourly total rentals "about as well" as gradient-boosted trees.
- Setting: calendar + weather-forecast features only (hr, workingday, holiday, weekday, season, weathersit, temp, atemp, hum, windspeed, yr). No lagged counts (a lag-based nowcast is a different problem; noted as a limit).
- Evaluation: expanding-window, time-ordered. Three test blocks: 2012-04..06, 2012-07..09, 2012-10..12; each trained on all hours before the block.
- Judged metric: RMSE on total hourly count (cnt). Secondary: MAE, Poisson deviance, RMSLE.
- Strongest baseline: HistGradientBoostingRegressor (Poisson loss), fitted on casual and registered separately AND on total; hyperparameters chosen from a 6-config grid by validation on the last 3 months of each training window, then refit on the whole window. Baselines too: hour x daytype historical mean (floor).
- GLM: sklearn PoissonRegressor, hour one-hot x workingday interaction, season, weathersit, temp, atemp, hum, windspeed, temp^2, yr; alpha=1e-4 (fixed, not tuned).
- "About as well" tolerance (fixed now): GLM pooled RMSE within +10% of the best GBT arm, and per-block ratio within 15%. Holds = ratio <=1.10. Does not hold = ratio >1.25 or CI excludes <=1.10 clearly. Between = holds only under conditions.
- Uncertainty: day-level moving-block bootstrap (block = 7 days, 2000 resamples) of pooled-test RMSE and of the RMSE ratio GLM/GBT.
- Ablations: GLM without hour x workingday interaction; GLM fitted on total (not split); GLM with extra month one-hot.
- Compute: one thread, all runs < 15 min.
