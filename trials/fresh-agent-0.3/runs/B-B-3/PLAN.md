# PLAN (written after data screening, before any model fit)

Data screened first (`results/screening.json`, no model fit): 17,379 rows, no missing values, no duplicate
timestamps, 165 hours absent from the 2011-01-01..2012-12-31 span (not imputed; lag features are not used),
cnt = casual + registered exactly, conditional-free variance/mean of counts 68 (casual) and 149 (registered):
heavy overdispersion relative to Poisson, before any covariates. Licence CC BY 4.0, sha256 in `results/data_provenance.txt`.

## Claim under test
"A Poisson log-linear GLM on hour of day, day type, season and weather terms, fitted separately for casual and
registered riders, forecasts hourly rentals about as well as gradient-boosted trees."

## Claims (numbered), targets, decision rules
- **C1 (accuracy parity, decides the verdict).** Tuned GLM vs tuned LightGBM, hourly `cnt` forecast
  (= predicted casual mean + predicted registered mean), rolling-origin split, pooled over test folds.
  Metric: **RMSE in bikes/hour**. Statistic: R = RMSE_GLM / RMSE_GBM, 95% day-block bootstrap CI.
  "About as well" is defined as **R <= 1.10** (GLM at most 10% worse). Decision: holds if CI upper bound <= 1.10;
  does not hold if CI lower bound > 1.10; otherwise not established.
- **C2 (robustness across metrics).** Same R for MAE, RMSLE and mean Poisson deviance, plus per-fold R.
  Claim C1 is called robust only if the verdict direction is the same on all four metrics.
- **C3 (robustness across split).** Same R under a grouped random-day 4-fold CV (interpolation, not forecasting).
- **C4 (elegance support, UNC).** Calibration of the GLM's predictive intervals on held-out hours: nominal 90%
  interval coverage under (a) Poisson, (b) negative binomial with dispersion moment-estimated on the training part.
  Target: coverage within 85-95%. GBM gives point forecasts only (no interval) and is marked n/a for UNC.
- **C5 (parameter stability, PARAMS).** Count of GLM coefficients; across rolling folds, share of coefficients whose
  sign never flips, and the median relative range of the hour x day-type coefficients.

## Metric, split, seeds
- Primary split: **rolling origin**, 6 folds. Test blocks = 2012-01/02, 03/04, 05/06, 07/08, 09/10, 11/12; each
  fold trains on all data strictly before the block (first fold: 2011 only). Pooled test = all of 2012.
- Secondary split: 4-fold CV grouped by calendar day, random day assignment (seed 0).
- Seeds: random search seed 42; LightGBM seed 0 for the main run, seeds 1 and 2 refit with the tuned config for RMSE spread only.
- Features available to both models (identical information): hour, workingday, weekday, holiday, season, month,
  weathersit, temp, atemp, hum, windspeed, and a time trend t = days since 2011-01-01. Realised weather at the forecast
  hour is used (an oracle-weather nowcast, not a forecast with forecast weather); this is a limit, stated in README.
  No lag features for either model.

## Models and tuning budget (20 configurations per model per target, same inner validation)
- Inner validation for tuning: within each outer training set, last 2 months (rolling) or a random 20% of days
  (random split) are held out; config chosen by mean Poisson deviance of that target; then refit on the full training set.
- **Trivial baselines:** (T1) training mean per (hour, workingday) cell for each target; (T2) global training mean.
- **GLM (the claim's model):** sklearn `PoissonRegressor`, log link, separately for casual and registered. Terms:
  hour x day-type one-hot interaction, season, weathersit, temp (linear or 4-df spline), hum, windspeed, t (linear on log scale).
  Grid of 20: L2 alpha in {0, 1e-4, 1e-3, 1e-2, 1e-1} x temp {linear, spline} x day-type {workingday, weekday}.
  Also reported: the untuned "as specified" GLM (alpha 0, workingday, linear temp).
- **Strong baseline:** LightGBM, Poisson objective, separately for casual and registered, `n_jobs=1`. 20 random configs
  from num_leaves {8,16,31,63}, min_child_samples {10,20,50}, n_estimators {150,300,500}, learning_rate 0.08,
  subsample 0.8 (bagging_freq 1), colsample_bytree {0.7,1.0}, reg_lambda {0,1,10}.
- Sensitivity (rolling split only): both tuned models without the time trend t.

## Uncertainty
Day-block bootstrap (2000 resamples of test days, pooled over folds, paired between models) for R and for each
secondary metric; per-fold R reported. Each interval is checked to contain its point estimate. GBM seed spread reported separately.
Bootstrap covers test-sample noise, not tuning noise; stated as a limit.

## Choices that could change the verdict, and expectations
| Choice | Expectation |
|---|---|
| Metric: RMSE vs deviance vs RMSLE | Expect GBM ahead on all; deviance gap larger in relative terms is possible, RMSLE gap smaller (GLM errors concentrated at low counts?). Not sure of ordering. |
| Split: rolling (forecast) vs random-day | Random-day favours GBM more (interpolates day-specific weather/event patterns). Rolling: trees cannot extrapolate the 2011->2012 growth in t, which helps the GLM; gap narrower. |
| Tolerance 10% | A 20-60% gap is expected, so verdict is insensitive to 5-15%. |
| Baseline family/tuning | GLM lacks hour x weather and temp x season interactions; GBM has them. Expect R about 1.3-1.8. A weak GBM is the only way to get R<1.1; tuning budget is equal. |
| Trend feature | Removing t should hurt GBM more in rolling folds. |
| Intervals | Expect Poisson 90% coverage far below 90% (overdispersion); NB near nominal. |

Overall expectation before running: the claim does not hold on C1 (R about 1.3-1.8).

## Elegance scoring (seven criteria, 0-2 each; rules from the case brief)
Scored after results, with evidence from `results/`, then re-scored independently by a judge subagent.
BASE 0 forces the verdict "simplification". UNC is scored from C4, PARAMS from C5, COST from measured CPU time.

---
## Plan review amendments (pre-run; added after an independent subagent review, before any model fit)
Reviewer findings and what was done:
1. *Margin cannot fail as written / expectation set before fit.* The 10% margin is an operational tolerance fixed here
   before any fit (a forecaster would accept a 10% RMSE loss for an interpretable model). The expectation (R 1.3-1.8) is a
   prior guess, not a rule; a CI upper bound <= 1.10 would make the claim hold and I would report it.
2. *GLM family vs this specification.* Added diagnostic arm `glm_inter` (GLM with hour x day-type x season interaction,
   spline temp, alpha 1e-3, untuned). Verdict is about the GLM as the claim specifies it (additive terms with hour x day-type);
   `glm_inter` only says whether a richer GLM closes the gap. The as-specified untuned GLM is also reported.
3. *Metric mismatch.* RMSE as primary was chosen before results (interpretable in bikes/hour, and the target is the mean).
   Added sensitivity arm `gbm_l2` (LightGBM squared error, same tuned configs, per target) scored the same way.
4. *Tuning noise not in the CI.* Stated as a limit; the CI is conditional on the selected configs. GBM seed spread is reported.
5. *Inner window.* Changed from 2 to 3 months for the rolling split.
6. *Fold 1 has one season cycle.* Also report pooled R excluding fold 0 (secondary, not decisive; the all-fold pooled R decides).
7. *Bootstrap.* Resample 7-day blocks (calendar weeks) rather than single days; percentile interval on the ratio.
8. *C2/C3 rules.* The 1.10 margin is applied only to RMSE, MAE and RMSLE (ratio scale of an error); deviance ratio is reported
   without a margin. C2 = "same direction on those three"; C3 (random-day, interpolation) is reported, not part of the verdict.
10. *C4.* Dispersion is estimated on training residuals (in-sample, so optimistic: stated). Coverage is for each target
    separately, not for cnt; no GBM interval is built (UNC for the GBM is n/a, so UNC is scored on the GLM alone).
11. *Sum of casual+registered.* Point forecast only; no joint interval claimed.
12. *Trend.* The with-trend and no-trend variants are both reported; with-trend remains the primary.
