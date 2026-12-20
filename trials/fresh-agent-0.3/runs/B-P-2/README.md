# Bike sharing demand: is a Poisson GLM about as good as gradient-boosted trees?

## Question
Claim: a Poisson log-linear GLM (hour of day, day type, season, weather terms), fitted separately for casual and
registered riders, forecasts hourly rentals about as well as gradient-boosted trees (GBT), so it would be the elegant
solution. Judged metric: out-of-sample forecast error of hourly total `cnt` (RMSE primary; MAE, Poisson deviance and
RMSLE as secondary).

## Data and licence
UCI ML Repository dataset 275 "Bike Sharing" (Fanaee-T and Gama, 2013), `hour.csv`, 17,379 hours, 2011-2012,
Capital Bikeshare, Washington D.C. Licence: CC BY 4.0 (as stated on the UCI page). Fetched by `fetch.py`; SHA-256 in
`results/data_hash.txt` (hour.csv `e03de4ee…504f`). The data is not committed.

## Method (frozen in `choices.md`, committed before any model run)
- **Time-ordered evaluation**: expanding window, test = each month Jul-Dec 2012 (6 folds, 4,376 test hours, 184 days);
  train = everything earlier. The usual Kaggle split (train on days 1-19, test on days 20+) interpolates and was not used.
- **Inputs, identical for all models**: hour, workingday, weekday, holiday, season, weathersit, temp, atemp, hum,
  windspeed, and `t` (days since start, the growth trend). Weather of the target hour is treated as known (a perfect
  weather forecast); no lagged demand, for either arm. This favours neither arm but overstates real-world accuracy.
- **GLM arm**: Poisson, log link, separate casual and registered fits, predictions summed. Terms: hour x workingday
  (48 levels), weekday, holiday, season, weathersit, cubic B-splines on temp (4 df), hum (3), windspeed (3), linear
  `t`. 72 coefficients per rider type (144 in total).
- **GBT arm**: sklearn `HistGradientBoostingRegressor`, Poisson loss, casual and registered separately, summed.
  Hyperparameters chosen on a 2-month validation window inside fold 1's training data only (8-point grid,
  `results/gbt_grid.csv`): lr 0.1, 8 leaves, 400 iterations. A default-settings GBT is also reported.
- **Other arms**: GLM and GBT on total `cnt` (one model), GLM without trend, historical hour x workingday mean.
- **Uncertainty**: paired day-block bootstrap (2,000 resamples of the 184 test days) of RMSE and of the RMSE ratio.
- **Decision rule, set in advance**: "about as well" = upper 95% bound of RMSE(GLM)/RMSE(GBT) <= 1.10. The 10%
  tolerance is my choice; the task gave none.
- Compute: single thread, whole run 54 s.

## Results (pooled over the 6 test months; `results/metrics_pooled.csv`, `results/summary.json`)

| Model | RMSE (95% CI) | MAE | Poisson dev. | RMSLE | RMSE ratio vs GBT (95% CI) |
|---|---|---|---|---|---|
| **GBT, casual + registered (tuned)** | 63.8 (58.4-69.6) | 39.0 | 14.7 | 0.377 | 1 |
| GBT, default settings | 65.3 (59.7-71.1) | 39.7 | 15.3 | 0.392 | 1.023 (1.001-1.044) |
| GBT, total | 65.7 (60.2-71.6) | 40.2 | 15.3 | 0.381 | 1.030 (1.013-1.048) |
| **Poisson GLM, casual + registered** | 70.7 (64.7-77.2) | 44.1 | 17.5 | 0.406 | **1.108 (1.058-1.155)** |
| Poisson GLM, total | 72.2 (66.5-78.5) | 45.1 | 17.9 | 0.406 | 1.131 (1.069-1.190) |
| GLM without trend | 110.2 (105.6-114.5) | 76.5 | 37.5 | 0.434 | 1.727 |
| Historical hour x workingday mean | 142.3 (135.5-148.9) | 99.9 | 64.3 | 0.581 | 2.229 |

Further numbers:
- GLM vs default-settings GBT: ratio 1.083 (1.026-1.136), so the gap is not an artefact of tuning.
- By fold (RMSE GLM / GBT): Jul 71/65, Aug 66/54, Sep 52/56, Oct 65/60, Nov 81/66, Dec 84/79. The GLM wins only in September.
- Peak hours (7-9, 16-19): 105 vs 93; other hours: 50.1 vs 46.5. Gap is ~12% at peak, ~8% off peak.
- Components: casual 21.6 (GLM) vs 21.0 (GBT); registered 61.5 vs 56.1. The shortfall sits almost entirely in registered riders.
- Splitting casual/registered helps both families (GLM 70.7 vs 72.2 for one total model; GBT 63.8 vs 65.7), a mild
  support for the separate-fit design, though the GBT-total vs GBT-sep difference is small.
- The trend term is essential: without `t` the GLM's RMSE is 56% worse (2012 demand ran well above 2011).
- Parameters: GLM 144 coefficients; the GBT has 2 x 400 trees of 8 leaves (about 6,400 leaves). Neither is "few".
- **Uncertainty**: nominal 90% Poisson intervals from the GLM cover only **44.5%** of hours. Pearson dispersion on
  training data is about 6 (casual) and 9 (registered). A negative-binomial interval with the training dispersion covers
  **84.0%**, still short of 90%. The Poisson variance assumption is wrong for this data, and the GLM as stated is not calibrated.

## Verdict: does not hold (narrowly) under the stated tolerance; holds only if ~15% extra RMSE is acceptable
The GLM's RMSE is 10.8% above the tuned GBT (95% CI 5.8-15.5%) and 8.3% above the default GBT. The upper bound
exceeds the pre-set 10% margin, the point estimate does too, and the GLM loses in 5 of 6 test months and on every metric.
So "about as well" is not supported at 10% tolerance. The GLM is clearly in the same league (the baseline profile
is 2.2x worse) and is readable (a multiplicative hour x day-type profile, weather and trend effects), so a user who
accepts about 10-15% more error in return for interpretability can reasonably pick it. As a forecaster of equal
accuracy it is not elegant by this test, and its Poisson intervals are badly miscalibrated, which fails the uncertainty criterion
unless dispersion is modelled.

## Choices and assumptions recorded
- 10% tolerance, test months, splitting scheme and features were fixed in `choices.md` before running; the GLM spline
  bounds were fixed to [0,1] after a first run crashed on out-of-range test values (a code fix, not a tuning choice).
- GLM design was not tuned; a richer GLM (hour x season interactions, lags, dispersion) might close part of the gap. I did not test it,
  so the verdict covers this specified GLM only. Likewise the GBT grid was small.
- `t` as a linear trend extrapolates for the GLM but trees can only hold the last level; the GBT still wins, so this
  does not explain the gap.

## Limits
One city, one 6-month test window in a single year (Jul-Dec 2012), strong 2011-2012 growth; only 184 test days so CIs are wide
(day-block bootstrap ignores longer-range autocorrelation). Perfect-weather-forecast assumption. No demand lags. Only one
GBT implementation (sklearn histogram GBT); XGBoost/LightGBM not tried. Dataset 275 has some missing hours (17,379 of 17,544); left as is.

## Reproduce
```
uv sync
uv run python fetch.py
uv run python run.py     # ~1 min, 1 thread; writes results/
```
Files in `results/`: `predictions.csv` (every test-hour prediction), `metrics_pooled.csv`, `metrics_by_fold.csv`,
`summary.json` (bootstrap CIs, ratios, coverage, parameters), `gbt_grid.csv`, `data_hash.txt`.
