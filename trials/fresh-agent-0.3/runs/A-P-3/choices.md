# Frozen choices (written before any model run)
- Metric: RMSE in MPa (primary), MAE, R2. Out-of-fold, pooled.
- CV: 5-fold x 10 repeats. PRIMARY = GroupKFold by identical 7-component mix (a "new mix" is predicted; the same mix at other
  ages is not in training). SECONDARY = plain random KFold (what most papers report; leaks duplicate mixes). Same folds for all models.
- Claim "about as well": an Abrams-family model counts as matching if its RMSE is at most 10% above the best GBT RMSE, i.e. the
  upper end of the 95% CI of the RMSE ratio (Abrams / GBT) is <= 1.10. Fixed now.
- Abrams models (scipy least_squares, multi-start, bounds):
  A1  S = a exp(-b w/c) age^g                                   (3 params)
  A2  S = a exp(-b w/c) age/(age+tau)                           (3 params)
  A3  A2 with binder = c + k1 slag + k2 flyash, times exp(h sp/10)   (6 params)
- Baselines: mean; OLS on raw features; OLS on [w/c, log age, scm/c, sp/c]; GBTs with preset hyperparameters (not tuned on
  the evaluation folds): LightGBM, XGBoost, sklearn HistGradientBoosting; plus LightGBM tuned by inner 3-fold grid (first 3 repeats only, for compute).
- Uncertainty: bootstrap over mix groups of OOF squared errors (averaged over repeats), 2000 resamples, 95% percentile CI; paired for ratios.
- Compute: single thread, total < 15 min.
