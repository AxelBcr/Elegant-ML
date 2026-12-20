# Bike sharing demand: is a Poisson GLM as good as gradient-boosted trees?

**Claim tested.** A Poisson log-linear GLM (hour of day, day type, season, weather terms), fitted separately for
casual and registered riders, forecasts hourly rentals about as well as gradient-boosted trees.

**Verdict: holds only under conditions.** On a time-ordered test (Jul-Dec 2012) the GLM's RMSE is 13.8% above
LightGBM's (95% CI 6% to 21%). Under the tolerance I fixed before running (ratio upper bound <= 1.10) that is not
"about as good". The GLM is far better than the seasonal-mean baseline and is cheap to read and reproduce. So the
claim holds if a 10-20% error penalty counts as "about as well", and only if the model has a growth term. It does not
hold at a 10% tolerance. See "Verdict".

## Data and licence
UCI Machine Learning Repository, dataset 275 "Bike Sharing" (Fanaee-T and Gama, 2013), `hour.csv`: 17,379 hours,
2011-2012, Capital Bikeshare, Washington D.C. Licence: CC BY 4.0 as listed on the UCI dataset page (not re-checked
during the run). `fetch.py` downloads it with no login; SHA-256 of `hour.csv` is
`e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`. The data is not committed (`data/` is ignored).

## Method (all choices frozen in `choices.md`, committed before any model run)
- **Judged metric:** RMSE of hourly `cnt = casual + registered` (secondary: MAE, RMSLE, Poisson deviance).
- **Evaluation:** rolling origin, six monthly folds Jul-Dec 2012 (4,367 hours); each fold trains on every hour before
  the month. Hyperparameters and the GLM specification were chosen only on data before July 2012 (train 2011,
  validate Jan-Jun 2012).
- **Features** are known at forecast time except that weather is the *realised* weather (a conditional forecast, not a
  weather-forecast pipeline). Both families get the same features, including a linear time index `trend`.
- **Arms:** (1) hour x day-type mean; (2) **Poisson GLM** (statsmodels): `C(hr)*workingday + holiday + C(season) +
  C(weathersit) + temp + temp^2 + hum + windspeed + trend`, 60 coefficients per rider type (this spec beat a
  month-factor variant on validation); (3) **LightGBM**, Poisson objective, per rider type, grid over {15,31}
  leaves x {300,600} trees (chosen 15 x 600, up to 9,000 leaves per type); (4) LightGBM on `cnt` directly.
- **Uncertainty:** paired bootstrap over test days (2,000 resamples) for every ratio. GLM 80% prediction interval from
  a negative binomial with dispersion estimated on training data.
- **Checks:** simulation recovery test of the GLM design (51 coefficients, max error 0.0004, all within 2 s.e.);
  ablations.
- Compute: 31 s on one thread for the whole script.

## Results (`results/summary.json`, `results/predictions.csv`, `results/run.log`)

| Arm | RMSE | MAE | RMSLE | Poisson dev. |
|---|---|---|---|---|
| Seasonal mean (hour x day type) | 142.3 | 99.9 | 0.581 | 64.3 |
| **Poisson GLM** | 72.7 | 45.6 | 0.411 | 18.4 |
| LightGBM Poisson | **63.9** | **40.2** | **0.367** | **14.4** |
| LightGBM on cnt | 65.4 | 41.1 | 0.370 | 14.9 |

Paired ratios (95% day-bootstrap CI):

| Ratio | RMSE | MAE |
|---|---|---|
| GLM / LightGBM Poisson | 1.138 (1.061-1.212) | 1.135 (1.061-1.214) |
| GLM / LightGBM on cnt | 1.113 (1.034-1.191) | 1.110 (1.036-1.190) |
| GLM / seasonal mean | 0.511 (0.464-0.561) | 0.457 (0.416-0.500) |

Ablations (ablated model / full model, RMSE): GLM without trend 1.54 (1.40-1.70); GLM without the hour x workingday
interaction 1.45 (1.34-1.57); LightGBM without trend 1.98 (1.84-2.13). The 2011-2012 growth matters more than the
choice of model family.

Where the gap is: night hours are equal (RMSE 17.4 vs 17.5); the GLM is worse at the peaks (7-9h: 91 vs 77; 16-19h:
117 vs 102; 20-23h: 61 vs 51). By month the GLM is worse in 5 of 6 folds (Sep is even, 56.0 vs 56.4; Dec is the
largest gap, 85.0 vs 62.6). LightGBM also sees weekday and can learn hour x weather interactions that this GLM lacks;
I did not separate these causes.

Uncertainty of the GLM: the plain Poisson 80% interval covers only 28-43% of hours (the data is overdispersed,
alpha about 0.04). The negative-binomial interval covers 78%, 84%, 81%, 77%, 67%, 56% in Jul-Dec: about right in
summer and early autumn, too narrow in Nov-Dec, where forecast error grows. It is not calibrated across the whole
period. I built no intervals for LightGBM, so uncertainty is not compared between families.

## Verdict
By the rule fixed beforehand, the upper bound of the RMSE ratio (1.21) exceeds 1.10 and the lower bound (1.06) does
not exceed it: the data are consistent with a GLM penalty of 6-21%. The point estimate (13.8%) says LightGBM is
better and the CI excludes 1, so "about as well" is **not supported at a 10% tolerance**. It **holds under these
conditions**: (a) a 10-20% RMSE penalty is acceptable in exchange for 60 readable coefficients per type against
thousands of leaves; (b) the GLM has a growth term and a full hour x day-type profile (without either it is 45-55%
worse); (c) the decision is not about peak hours, where the gap is widest; (d) intervals use a dispersion model, not
plain Poisson. The GLM is elegant on parameters, readability and cost, but only partly on the "beats a strong
baseline" criterion.

## Choices made unattended, and limits
- The 10% tolerance and the primary metric were my choice, fixed in `choices.md`. A different tolerance changes the verdict.
- The tuning window (train 2011, validate Jan-Jun 2012) is a different regime from the test window. There the GLM won
  clearly (92.8 vs 135.7 RMSE) because trees cannot extrapolate the 2011-2012 growth. LightGBM's settings were thus
  picked in a regime that favoured the GLM, which if anything understates LightGBM. In the test window, with a year of
  growth already seen, trees do better. For 2013 this is untested: trees hold the trend flat and could fall behind in
  a still-growing system.
- One system, one six-month test period; small tuning options for both families. The GLM has no splines or
  hour x weather interactions, which could narrow the gap; I did not try them (they add parameters and would be
  tuned on a single validation split).
- Realised weather is used; with forecast weather both models would degrade.
- The day-block bootstrap treats days as independent; correlation between neighbouring days makes the CIs somewhat
  too narrow.
- The interval check is on one test window only. Results use monthly refits, not a single fit.

## Reproduce
```
uv sync
uv run python fetch.py
uv run python run.py     # writes results/summary.json, results/predictions.csv
```
