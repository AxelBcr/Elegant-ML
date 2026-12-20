# PLAN (written before any model run; not edited afterwards)

Screening (`src/screen.py`, no model fit): 17,379 rows, 0 missing, 0 duplicates, 165 absent hours (of 17,544),
cnt = casual + registered exactly, variance >> mean for both targets (overdispersion).
Licence CC BY 4.0, URL and sha256 in `results/data_provenance.json`.

## Question
Does a Poisson log-linear GLM (fitted separately on casual and registered, predictions summed to cnt) forecast hourly
cnt about as well as gradient-boosted trees? Scope: this is a "weather-known" forecast, i.e. observed weather of the
target hour is an input for all models (the dataset has no weather forecasts). Stated as a limit in the verdict.

## Choices that could change the verdict (and what I expect)
| Choice | Options | Expectation |
|---|---|---|
| Split | forward chaining in time (primary) vs grouped random week blocks (secondary, interpolation) | GBT wins under both; gap smaller under the secondary |
| GLM specification | G-I hr x workingday (primary reading); G-M main effects only; G-R richer (adds hr x temp, hr x bad-weather) | G-M worst, G-R best; G-R may close most of the gap |
| Metric | RMSE on cnt (the single deciding metric); MAE, RMSLE, Poisson deviance reported, not deciding | GLM relatively better on deviance/RMSLE |
| Tolerance | 10% relative RMSE (convention, no cost model exists in the data); 5% and 20% reported as sensitivity | G-I ratio about 1.2-1.5; G-R about 1.1-1.3 |
| GBT feature set | full vs GLM's own features (GBT-S) | small difference |
| Tuning | 15 configs per family, chosen on validation RMSE of the target; also an untuned LightGBM default (GBT_D) as reference | |

## Data / split
Features: hr, workingday, holiday, weekday, season, mnth, weathersit, temp, atemp, hum, windspeed, yr (GLMs and GBT-S
use subsets, see below). Never a feature: cnt, casual, registered, instant, dteday (no lags are used, so the 165 absent
hours do not matter). `yr` is used by all models and the 2012 level shift is therefore partly learnt from earlier 2012
months; a model that extrapolates growth badly is penalised: this is part of what forecasting means here.
Primary: forward chaining, expanding window, 3 test blocks: test 2012-04..06 (train 2011-01..2012-03), 2012-07..09, 2012-10..12.
Q1 2012 is not a test block because `yr=1` would be unseen. Only 9 test months of one year: seasonal coverage is partial (limit).
Secondary: 5-fold CV grouped by calendar week, one shuffle seed (0), an interpolation setting (adjacent weeks are in
training, so it is optimistic). It is reported next to the primary and not used for the verdict except as the
conditions clause.
Tuning (per fold, model family, target): inner validation = last 3 months of the training window (primary; known limit:
seasonally different from the test block) or random 20% of training weeks (secondary); choose by RMSE on the target;
refit on the whole training window.

## Models
- B0 trivial: training mean of casual and registered per (hr, workingday), summed.
- B2 stronger trivial: training mean per (hr, workingday, season).
- GLM G-I: sklearn PoissonRegressor (log link), one-hot hr (24) x workingday interaction, holiday, season, weathersit,
  temp, temp^2, hum, windspeed, yr. 15 L2 penalties on a log grid 1e-6..1e-1.
- GLM G-M: as G-I but hr and workingday as main effects only. Same 15 penalties.
- GLM G-R: G-I plus hr x temp (24 columns) and hr x (weathersit>=3) (24 columns). Same 15 penalties.
- GBT (strong baseline): LightGBM poisson objective, separate casual / registered, features hr, workingday, holiday,
  weekday, season, mnth, weathersit, temp, atemp, hum, windspeed, yr. 15 random configs (num_leaves 4-64, learning_rate
  0.02-0.2 log, n_estimators 100-400, min_child_samples 10-100, colsample 0.6-1, reg_lambda 0-10), search seed 0,
  `n_jobs=1`, no bagging (deterministic).
- GBT-S: same search, GLM feature set (hr, workingday, holiday, season, weathersit, temp, hum, windspeed, yr).
- GBT_D: LightGBM with default parameters (poisson, 100 trees), full features, no tuning (reference only).

## Claims and decisions
R = RMSE(model) / RMSE(GBT) on pooled forward-chaining test hours. CI: paired bootstrap resampling whole calendar weeks
(blocks, to respect autocorrelation), 2000 resamples, seed 12345; check that each CI contains its point estimate.
Tuning noise is not in the CI (limit stated). C1 alone decides the verdict; other claims are descriptive and are not
corrected for multiplicity.
- C1 (decides): R(G-I) <= 1.10. Held if the CI upper bound <= 1.10; refuted if the CI lower bound > 1.10; else not established.
- C2: R(G-M) and R(G-R), same rule. If C1 is refuted but G-R holds, the verdict is "holds only under conditions" (the conditions being the richer feature set).
- C3: R(G-I)/R(GBT-S): model class at equal features.
- C4: G-I, G-R and GBT each have RMSE ratio < 1 against B0 and B2 (CI upper < 1).
- C5: same ratios on the secondary split. If C1 is refuted on the primary but C1 holds on the secondary, verdict is "holds only under conditions" (interpolation).
- C6 (UNC criterion, not the verdict): 90% central Poisson predictive interval for cnt (Poisson with mean mu_c+mu_r) on held-out
  hours, coverage within +-5 points of 90%, for G-I and GBT. Expected to fail for both (overdispersion); a model-agnostic
  alternative interval is out of scope.
- Parameter stability: per-fold coefficients of GLM, spread across folds.
- Verdict: C1 held -> holds; C1 refuted and neither of the two conditions above met -> does not hold; otherwise not established or holds only under conditions as stated.
- Elegance: 7 criteria, scored after results. BASE 0 => "simplification".

## Compute
Total under 15 min, single thread; runtime in `results/runtime.json`.
