# Frozen choices (written before any model run)

- Data: UCI 275 hourly file `hour.csv`; downloaded by `fetch.py`, sha256 recorded in results/data_hash.txt.
- Task: forecast hourly `cnt` (= casual + registered). Weather/calendar of the target hour is assumed known (perfect weather forecast); no lag-of-demand features, for both arms alike.
- Evaluation: expanding-window, time-ordered. Test blocks = each calendar month Jul..Dec 2012 (6 folds); train = all hours before the block. (The Kaggle-style random/days-1-19 split is rejected: it interpolates.)
- Features (identical for all models): hour, workingday, weekday, holiday, season, weathersit, temp, atemp, hum, windspeed, t = days since 2011-01-01 (growth trend).
- Arms: (A) Poisson GLM, casual and registered fitted separately, prediction summed; hour x workingday interaction, natural splines on temp/hum/windspeed, season, weathersit, linear trend t.
  (B) Gradient-boosted trees: sklearn HistGradientBoostingRegressor, Poisson loss, casual/registered separately, summed; hyperparameters picked by a grid on the last 2 months of the first fold's train set only (fixed afterwards), then reused.
  Extra arms: GLM on total cnt (one model), GBT on total, hour x workingday historical-mean profile (naive floor), GLM without t trend (ablation), GBT with default hyperparameters.
- Metrics: RMSE (primary, count scale), MAE, Poisson deviance, RMSLE, on pooled 6 test months.
- Uncertainty: day-block bootstrap (2000 resamples of test days, paired) of the RMSE ratio GLM/GBT; also per-fold values. Plus nominal-90% Poisson interval coverage of the GLM.
- Decision rule for "about as well": the 95% CI upper bound of RMSE(GLM)/RMSE(GBT) <= 1.10 -> holds. Point ratio <=1.10 but CI crossing -> inconclusive/conditions. Ratio >1.10 clearly -> does not hold.
- Compute cap: one thread, whole run < 15 min.
