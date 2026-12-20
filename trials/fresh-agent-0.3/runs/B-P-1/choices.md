# Frozen choices (written and committed before any model run)

- Data: UCI 275 hour.csv, 17,379 rows. Targets: casual, registered; judged quantity cnt = casual + registered.
- Judged metric (primary): RMSE of hourly cnt. Secondary: MAE, RMSLE (Kaggle metric), Poisson deviance.
- Evaluation: time-ordered rolling origin. Six monthly folds, Jul-Dec 2012; each fold trains on all hours before
  that month and predicts the month. Features known at forecast time include the realised weather (temp, hum,
  windspeed, weathersit): this is a "conditional on weather" forecast, stated as a limit.
- Tuning: only on data before July 2012 (fit on 2011, validate on Jan-Jun 2012). Never on test folds.
- Models: (1) hour x day-type mean (seasonal naive); (2) Poisson GLM per rider type, summed; (3) LightGBM with
  Poisson objective per rider type, summed (strongest baseline; small grid); (4) LightGBM on cnt directly.
- Claim rule, set now: "about as well" = the GLM/LightGBM RMSE ratio has a 95% day-block bootstrap upper bound
  <= 1.10. Verdict "holds" if so; "does not hold" if the lower bound > 1.10; otherwise "holds only under
  conditions" or inconclusive. Same rule on MAE as a check.
- Uncertainty: bootstrap over test days (blocks), 2000 resamples, paired. Also 80% prediction-interval coverage
  of the GLM (negative binomial with dispersion estimated on training data).
- Ablations: GLM without trend term, GLM without hour x workingday interaction, LightGBM without trend feature.
- Compute: one thread, total under 15 min.
