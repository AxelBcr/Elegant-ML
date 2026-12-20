# PLAN (written before any model fit; edits after the first model run go only in "Post hoc")

## Claim under test
A Poisson log-linear GLM (hour of day, day type, season, weather terms), fitted separately for casual and registered
riders, forecasts hourly rentals about as well as gradient-boosted trees (GBT).

## Data
UCI dataset 275, `hour.csv`, 17,379 rows, 2011-01-01 to 2012-12-31, CC BY 4.0. Screening (no model) is in
`results/data_screen.json`: no missing values, no duplicate rows, 165 hours absent from the file (no rows for hours with
zero rentals are *not* assumed; absent hours are simply not in the data and not scored). Outcomes: `casual`,
`registered`, `cnt = casual + registered`. Leakage rule: no outcome, lag of an outcome, or `instant` is a feature.
Features allowed in all models: hr, workingday, holiday, weekday, season, mnth, yr, weathersit, temp, atemp, hum,
windspeed (weather is the observed weather of the target hour, i.e. this is a conditional forecast given weather;
a true forecast would use weather forecasts, which adds error to both models equally).

## Models
- Trivial baselines: (T1) training mean of each target by hour x workingday; (T2) global training mean.
- GLM: scikit-learn `PoissonRegressor`, one model per target (casual, registered); the forecast of `cnt` is the sum.
  Tuning budget: 8 configurations = {no interaction, hr x workingday interaction} x {temp linear, temp spline (4 knots)}
  x {season, month as the calendar term}. All include hr (one-hot), workingday, holiday, weathersit, hum, windspeed, yr.
  alpha fixed at 1e-6 (essentially unpenalised, as a classical GLM).
- GBT: LightGBM, `objective=poisson`, one model per target, `n_jobs=1`. Tuning budget: 8 configurations drawn once
  by random search (seed 42) over num_leaves {8,16,31,63}, learning_rate {0.03,0.05,0.1}, n_estimators {200,400,800},
  min_child_samples {10,20,50}, colsample 0.7-1.0. Same budget (8) and same selection rule as the GLM.
- Selection rule for both: per outer fold and per target, fit each config on the training set minus its last 2 months
  (design A) or minus a random 20% of training days (design B), pick the lowest validation Poisson deviance, refit
  on the full training set.

## Metric
Primary: RMSE of `cnt` (rentals per hour), forecast = casual-model + registered-model. Secondary: mean Poisson
deviance of `cnt`, MAE, RMSLE; per-target RMSE. Hours are scored pooled over all test folds.

## Splits
- Design A (primary, forecasting): rolling origin. Test blocks of two months of 2012: May-Jun, Jul-Aug, Sep-Oct,
  Nov-Dec; each trains on all earlier data (2011-01 up to the block start). 
- Design B (secondary, interpolation): train = days 1-19 of every month, test = day 20 to month end (both years).
  Neighbouring hours and weather are correlated across the cut, so B is optimistic for both models; it is reported
  only as a robustness check.

## Seeds
Random search 42; LightGBM seed 0 (also bagging seed); bootstrap seed 1; B = 2000 resamples.

## Uncertainty
Paired bootstrap that resamples whole calendar days (the hours of a day stay together) in the pooled test set,
recomputing each metric for both models on the same resampled days. 95% percentile interval for the ratio
GLM/GBT of each metric. The interval must contain the point estimate (checked in code). Per-fold values are also
reported. GBT run-to-run noise is checked by refitting the selected GBT with seeds 0-4 and reporting the RMSE spread.

## Claims and decision rules
"About as well" is defined here as: the 95% interval of RMSE ratio GLM/GBT has its upper end below 1.10
(GLM at most 10% worse).
- C1 (decisive): design A, cnt RMSE ratio upper end < 1.10.
- C2: design B, same rule.
- C3: same rule on Poisson deviance of cnt, design A.
- C4 (sanity): GLM beats trivial T1 on design A RMSE (ratio interval upper end < 1).
- C5: GLM Poisson 90% predictive intervals (per target, then cnt by convolution is not used; per-target check) cover
  between 85% and 95% of held-out design-A hours. Compared with a negative-binomial/quasi-Poisson variant whose
  dispersion is estimated on the validation window.
Verdict: "holds" if C1 and C2 and C3 pass; "holds only under conditions" if C1 passes with something else failing, or C1
fails on RMSE but passes on deviance and the gap is explained by a stated condition; "does not hold" if C1 fails
and C3 fails. Elegance score per the seven criteria afterwards; BASE = 0 if GBT beats the GLM beyond noise (C1 fails).

## Choices that could change the verdict, and expectation
1. Metric: RMSE punishes peak-hour errors (commute hours, good weather), where GLM misspecification of
   interactions is largest. Expect GLM RMSE 20-50% above GBT. On Poisson deviance (the GLM's own loss) the gap should
   be smaller but I still expect more than 10%. If I used RMSLE, the gap may be smaller still.
2. Split: design A includes growth between years (yr) and 2012-only extrapolation of seasons; GLM and GBT both get yr.
   Under B the GBT gets more local information; expect both models to look better and the ratio similar or larger.
3. GLM tuning: with the hr x workingday interaction and a spline, the GLM improves markedly over main effects;
   without them the claim fails by a wide margin. The 8-config budget includes them, so the GLM is given a fair chance.
   Richer GLMs (hr x weather, hr x temp) are excluded by the 8-config budget; stated as a limit.
4. Tolerance: at 10%, expect fail; at 50% it might pass. Result will be reported as ratios so readers can apply theirs.
5. Scorer: summing two per-group forecasts vs one model for cnt; the claim specifies per-group, so per-group is used.
6. GBT tuning: random search of 8 draws is a modest budget; a bigger one would favour GBT further.


## Pre-run amendments after independent plan review (still before any model run)
A fresh-context reviewer raised 12 findings. Applied as follows; where this section conflicts with the text above,
this section wins.
1. Tolerance: the 10% margin is a stated convention, not derived from a cost. Each ratio is therefore also reported as a
   graded number. Status per metric: PASS = upper end < 1.10; FAIL = lower end >= 1.10; otherwise INCONCLUSIVE.
2. All forecasts are conditional on the observed weather of the target hour. The claim "adds error equally" is dropped;
   weather-forecast error is not modelled (limit).
3. A pre-declared "rich GLM" tier is added and reported separately from the plain GLM: plain GLM terms plus
   hr_x_workingday x temp, hr_x_workingday x bad-weather (weathersit >= 3), and splines on hum and windspeed; budget
   4 configs ({season, month} x alpha {1e-6, 1e-2}). The claim as written is judged on the plain GLM (the named terms).
   The rich GLM only decides "holds only under conditions".
4. A GBT sensitivity with 24 configs (the 8 plus 16 more from the same seeded stream), design A only, is reported next
   to the 8-config GBT. The headline comparison uses the 8-config GBT (equal budget with the plain GLM); the 24-config
   result is a sensitivity analysis.
5. Design B validation uses blocked days (days 14-19 of each month held out for selection), not random days.
6. Design A: GBT cannot extrapolate year growth, the GLM can via `yr`; both get `yr` and 2012 data in training. Reported
   per fold; listed as a limit.
7. Co-primary reporting: RMSE, MAE, RMSLE and Poisson deviance are all reported with intervals. C1 (RMSE) and C3
   (deviance) decide the verdict; MAE and RMSLE are context.
8. Bootstrap resamples blocks of 7 consecutive test days (not single days) to respect autocorrelation. The interval
   covers test-sample noise only, not fit/selection variance.
9. GBT seed spread is reported; if its range exceeds 25% of the width of the RMSE-ratio interval it is flagged.
10. C5 is informational and does not enter the verdict. Intervals are 90% negative-binomial intervals (dispersion
    estimated on the selection validation window) for both GLM and GBT, per target; the raw Poisson 90% coverage is also
    reported (expected to under-cover). Pass band 85-95% on design A.
11. Truth table, using the status of the plain GLM against GBT-8 on design A RMSE (C1), design B RMSE (C2), design A
    deviance (C3):
    - holds: C1, C2, C3 all PASS.
    - holds only under conditions: not all PASS, but either (a) the rich GLM has C1 and C3 PASS (condition: interaction
      terms) or (b) the plain GLM has C3 PASS and C1 not FAIL (condition: judged on deviance, not RMSE).
    - does not hold: everything else. An INCONCLUSIVE C1 is called "not established" inside the does-not-hold branch.
    BASE score: 0 if C1 or C3 is FAIL; 1 if either is INCONCLUSIVE and none FAIL; 2 if C1 and C3 PASS.
12. Limits stated: the 165 hours missing from the file are not scored (the Readme implies hours with no rentals; this
    flatters both models at night); GLM uses `temp` and not `atemp` (collinear); `hum == 0` (22 rows) is kept as is
    for both models; T1 is a weak baseline, a stronger seasonal-naive was not added. Both T1 and T2 are only sanity
    checks; the strong baseline is the tuned GBT.

## Post hoc
(none yet)
