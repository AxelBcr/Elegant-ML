# Bike sharing demand: is a Poisson GLM as good as gradient-boosted trees?

**Claim.** A Poisson log-linear GLM (hour of day x day type, season, weather terms), fitted separately for casual and
registered riders, forecasts hourly rentals about as well as gradient-boosted trees.

**Verdict: holds only under conditions** (claim partly reproduced). In a forward-in-time test over all of 2012 the tuned
GLM is within noise of tuned LightGBM on RMSE and MAE (RMSE ratio 1.043, 95% CI 0.920-1.191), but the interval is wide
enough that neither "parity within 10%" nor "worse than 10%" is established. The parity depends on a time-trend term, on tuning,
and on the forecast setting: the GLM loses clearly when days are interpolated (RMSE ratio 1.294, CI 1.219-1.373), the untuned
GLM as specified is worse than the trees (1.196, CI 1.036-1.383), and the Poisson prediction intervals are not calibrated.
Details and the decision rule below. Everything is in `results/`; code in `src/`.

## Data and licence
UCI Machine Learning Repository dataset 275 "Bike Sharing" (Fanaee-T and Gama, 2013; doi 10.24432/C5W894), hourly file
`hour.csv`, Capital Bikeshare, Washington D.C. Licence: Creative Commons Attribution 4.0 (stated on the UCI dataset page; no login).
URL, zip and file sha256 are in `results/data_provenance.txt`. Screening (`results/screening.json`, before any model fit):
17,379 rows, 0 missing values, 0 duplicate rows or timestamps, 165 hours absent from the 17,544-hour span (not imputed),
cnt = casual + registered in every row, variance/mean of the raw counts 68 (casual) and 149 (registered). 22 rows have humidity 0
(left as is). Features are realised weather at the forecast hour, so this is a nowcast with perfect weather, not a forecast
that uses weather forecasts (a limit, below). No lag features.

## Method
Full specification: `PLAN.md` (committed before any model fit; amendments from an independent plan review are appended in a
labelled section, also before the run; nothing was edited afterwards). Run with `uv run python src/download.py data_raw`,
`src/screen.py data_raw`, `src/run.py data_raw`, `src/post_hoc.py data_raw`.
- **Split (primary):** rolling origin, 6 folds, test blocks of 2 months covering all of 2012, each trained on all earlier data
  (first fold: 2011 only). Secondary: 4-fold CV grouped by day with random day assignment (interpolation, not forecasting).
- **Metric (primary):** RMSE of `cnt` = predicted casual mean + predicted registered mean, in bikes/hour. Also MAE, RMSLE, Poisson deviance.
- **GLM:** `PoissonRegressor`, log link; hour x day-type interaction, season, weather class, temperature (linear or 4-df spline),
  humidity, wind speed, linear time trend t. 20 configurations tuned per target (L2 alpha, spline, workingday vs weekday).
- **Strong baseline:** LightGBM, Poisson objective, one thread, 20 random configurations per target; same features and same inner time-ordered
  validation (last 3 months of each training set; random 20% of days for the random split), chosen on Poisson deviance.
- **Trivial baselines:** training mean per (hour, workingday) cell; global mean.
- **Uncertainty:** paired bootstrap over 7-day blocks of the pooled test set, 2000 resamples, percentile intervals on the ratio GLM/GBM.
  Every interval contains its point estimate (`contains_point` column, `results/ratios_bootstrap.csv`; the only non-finite entries are
  RMSLE for the squared-error GBM, which predicts negative counts). The interval covers test-sample noise only; it is conditional on the
  selected configurations.
- **Compute:** 282 s CPU for `run.py` (`results/compute.json`), one thread; `post_hoc.py` adds a few seconds.

## Results

### Primary: rolling origin (2012), pooled (`results/scores_rolling.csv`, `ratios_bootstrap.csv`)
| model | RMSE | MAE | RMSLE | Poisson dev. |
|---|---|---|---|---|
| trivial: hour x workingday mean | 138.4 | 94.9 | 0.580 | 64.2 |
| GLM as specified (untuned) | 93.1 | 58.4 | 0.446 | 25.9 |
| GLM tuned | 81.2 | 50.4 | 0.441 | 21.8 |
| GLM + hour x day-type x season (diagnostic) | 74.9 | 48.3 | 0.433 | 20.0 |
| LightGBM tuned | 77.9 | 50.0 | 0.401 | 22.2 |

Ratio GLM tuned / LightGBM tuned (95% block-bootstrap CI):
RMSE 1.043 (0.920-1.191); MAE 1.009 (0.899-1.139); RMSLE 1.098 (1.024-1.164); deviance 0.985 (0.806-1.206).
Both models are far better than the trivial baseline (RMSE ratio to trivial: GBM 0.563, GLM 0.587).

**Decision rule from PLAN (C1):** holds if CI upper bound <= 1.10; does not hold if CI lower bound > 1.10. The RMSE interval
(0.920-1.191) straddles 1.10, so neither is established. The same holds for MAE; RMSLE has a point estimate of 1.098 and an
interval above 1 (1.024-1.164): the GLM is slightly but detectably worse on log-scale error (C2: no metric among RMSE, MAE, RMSLE gives
a verdict beyond "not established").

Other rolling-origin comparisons (`ratios_bootstrap.csv`):
- GLM as specified vs LightGBM: RMSE 1.196 (1.036-1.383), MAE 1.168 (1.023-1.340): worse beyond noise.
- Richer GLM (hour x day type x season) vs LightGBM: RMSE 0.962 (0.871-1.073), RMSLE 1.080 (1.031-1.127): a GLM with one more interaction
  reaches parity on RMSE/MAE, so the family is not the limit, the specification is.
- Excluding the first fold (trained on 2011 only): RMSE 1.052 (0.914-1.242).
- Without the time trend (both models): GLM/GBM RMSE 0.932 (0.900-0.963), but both models are much worse in absolute terms
  (GLM 116.8, GBM 125.3 vs 81.2 and 77.9). Trees cannot extrapolate the 2011-to-2012 growth, so the trend term matters for them more than
  for the GLM. This is why the parity above is specific to a setting with a trend feature.
- Squared-error LightGBM (sensitivity): RMSE 80.0, ratio GLM/it 1.015 (0.916-1.133). Poisson GBM is 2.7% better than it on RMSE (ratio 1.027 (0.977-1.091)).
- LightGBM seed spread (seeds 0,1,2, same configs): RMSE 77.4-78.4 (`gbm_seed_spread_rolling.csv`), small next to the CI.
- Per-fold RMSE ratio ranges from 0.651 to 1.968 (`per_fold_ratio.csv`; folds 3-5 give 1.006, 0.971, 1.212; fold 2, May-June 2012, gives 1.968).
  The pooled parity hides large fold-to-fold swings; I did not diagnose the fold 2 miss.

### Secondary: random-day CV (interpolation) (`scores_random.csv`)
GLM tuned RMSE 54.8, LightGBM tuned 42.4, trivial 109.7. Ratio GLM/GBM: RMSE 1.294 (1.219-1.373), MAE 1.326 (1.267-1.389),
RMSLE 1.143 (1.092-1.205), deviance 1.569 (1.412-1.752). The GLM loses beyond noise on every metric. By PLAN this split is
reported but not part of the verdict; it shows that parity is not a general property.

### Uncertainty of the GLM itself (`interval_coverage_rolling.csv`, rolling origin, nominal 90% intervals)
Poisson intervals cover 53.9% (casual) and 44.3% (registered) of held-out hours. Negative-binomial intervals with dispersion estimated
in-sample on training residuals cover 80.8% and 79.0% (median alpha 0.101 and 0.042). The target in PLAN was 85-95%: not met. The raw counts are
strongly overdispersed relative to Poisson. LightGBM here yields point forecasts only, so no interval comparison exists.

### Parameter stability (post hoc, `glm_stability_posthoc.json`, `glm_asspecified_stability_posthoc.csv`)
The first stability metric I coded in `run.py` is invalid (full one-hot dummies plus intercept are not identified, and tuned
configurations differ between folds), so `results/glm_param_stability.json` should be ignored. Post hoc, I refit the as-specified GLM in each
fold and compared 34 identifiable contrasts (hour profile, season and weather contrasts, per-unit effects of temperature, humidity, wind, trend).
33 of 34 keep their sign in all six folds; median coefficient of variation across folds is 0.083; the one sign change is the casual-rider trend
(range -0.055 to 0.565). The model has 61 fitted columns per target (122 in total).

## Choices made without being asked (and why)
- 10% as "about as well": an operational tolerance fixed before the fit.
- RMSE as primary metric: interpretable in bikes/hour, and the mean is what the Poisson model targets. Deviance gives a similar picture on the rolling split.
- Time trend t for both models: mean hourly cnt rose from 143.8 (2011) to 234.7 (2012) (`results/mean_cnt_by_year.json`); excluding it is reported as sensitivity.
- Models tuned on Poisson deviance while the decision metric is RMSE (a mismatch noted by the plan reviewer; not changed).

## Limits
- Weather is the realised weather of the target hour; with real weather forecasts both models would lose accuracy, possibly unequally.
- Only 2 years and one city; 2012 is the only test year, with trend extrapolation from at most 18 months of training.
- Bootstrap intervals ignore tuning variability and treat the six refits as fixed. Per-fold ratios are very unstable.
- Interval calibration used training-set dispersion, which is optimistic; per-target intervals only, no interval for cnt.
- Feature set has no lags, so neither model uses the recent past, which a production forecaster would.
- The tuned GLM grid varies only regularisation, spline and day-type; it does not search interactions. The diagnostic richer GLM was one fixed specification, not tuned.

## Elegance score (seven criteria, 0-2)
| Criterion | Score | Evidence |
|---|---|---|
| GOAL | 1 | Poisson deviance/mean count matches forecasting counts, but intervals do not and weather is oracle. |
| THEORY | 1 | Poisson is the natural count model, but the Poisson variance assumption fails (coverage 44-54% vs 90%). |
| PARAMS | 1 | 122 fitted columns; signs stable (33 of 34 contrasts), but not few. |
| READ | 2 | Coefficients are multiplicative effects, e.g. registered workday 17:00 vs 00:00 is exp(2.68). |
| BASE | 1 | Tie within noise in the rolling split (CI 0.920-1.191), clear loss in interpolation and as specified. |
| COST | 2 | Public data, 282 s CPU in total. |
| UNC | 0 | Poisson 90% intervals cover 44-54%; negative-binomial fix covers 79-81%. |
| **Total** | **8/14 = 57%** | Partly elegant (40-59%). BASE is not 0, so the "simplification" rule is not triggered. |

**Verified score (independent judge): 8/14 = 57%, partly elegant**, with the same per-criterion scores as above
(GOAL 1, THEORY 1, PARAMS 1, READ 2, BASE 1, COST 2, UNC 0).

## Judge
A second subagent with a fresh context checked 20 numbers against `results/` (screening, rolling and random-day tables, ratios and
CIs, coverage, stability, compute): all matched, no mismatch. Its remarks, which I accept:
- Alternative readings: BASE could be 0 under a strict "ties beyond noise" test, because the CI (0.920-1.191) is too wide to show a tie;
  that would force the verdict "simplification". BASE could be 2 if only the rolling point estimate (1.043) counted. UNC could get 1 for the
  negative-binomial attempt. GOAL, THEORY and PARAMS are judgment calls.
- "Holds only under conditions" is my interpretive label. Under the PLAN's literal rule the primary comparison is only "not established".
  The "conditions" part comes from secondary evidence (random-day loss, the untuned GLM, interval miscalibration), which the PLAN did not
  make part of the decision. A literal reading is "not established / partly reproduced".
- Not backed by a file: the explanation that trees cannot extrapolate the trend (the no-trend result is consistent with it, not a test of it),
  and "the family is not the limit" (one untuned richer GLM). The planned C5 statistic (median relative range of hour x day-type coefficients) was replaced
  by the post-hoc contrast analysis because the original was invalid.

**Final verdict: partly reproduced; the claim holds only under conditions.** Conditions: forward-in-time forecasting with a trend term,
a tuned GLM, and RMSE/MAE as the yardstick, where parity is not rejected but also not established (CI 0.920-1.191 against a 1.10 margin);
it does not hold for interpolation, for the untuned specification, or for uncertainty statements from the Poisson model.
