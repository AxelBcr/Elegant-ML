# Bike sharing demand: is a Poisson GLM as good as gradient-boosted trees?

**Claim tested.** A Poisson log-linear GLM (hour of day, day type, season, weather), fitted separately for casual and
registered riders, forecasts hourly rentals about as well as gradient-boosted trees, so it would be the elegant solution.

**Verdict: not reproduced. The claim is not established at the pre-set 10% tolerance on the primary split (strictly the plan's rule gives "not established") and is refuted at 10% on the interpolation split; the GLM is worse than tuned trees beyond noise, so it is a simplification, not an equal.** On the primary
time-forward split the plain GLM with hour x day-type interaction has 21% higher RMSE than tuned LightGBM
(ratio 1.214, 95% CI 1.091 to 1.345). The CI excludes 1, so it is worse beyond noise, but it straddles 1.10, so on the
primary split alone the 10% tolerance is "not established"; on the interpolation split it is refuted
(1.164, CI 1.126 to 1.203). A richer GLM (extra hour x temperature and hour x bad-weather terms) gets to 1.160
(1.037 to 1.289) forward and 1.107 (1.070 to 1.143) interpolated: close, still worse than the trees (RMSE CI excludes 1 on both splits), not established at 5% and 10% on the primary split, refuted at 5% and within 20% on the interpolation split only. The hour-and-weather main-effects-only GLM is far off (1.67). The
Poisson prediction intervals of every model are badly overconfident (about 40 to 46% coverage for a nominal 90%).
Scope: observed weather of the target hour is an input, so this is not a weather-forecast-driven forecast.

## Data
UCI Machine Learning Repository dataset 275 "Bike Sharing" (Fanaee-T and Gama, 2013), hourly file `hour.csv`.
Licence CC BY 4.0 (stated on the dataset page). URL `https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip`,
zip sha256 `b70182d0...e845401`; the sha256 of each file is in `results/data_provenance.json`. Downloaded by `src/download.py`
(no login). Screening (`results/screening.json`, no model fit): 17,379 rows, 0 missing values, 0 duplicate rows,
165 of 17,544 possible hours absent, cnt = casual + registered exactly, variance far above mean (casual mean 35.7, variance
about 2,400; registered 153.8 and about 22,900). The data is real, not simulated.

## Method
Everything is in `src/`: `download.py`, `screen.py`, `run.py` (all models), `analyse.py` (metrics, bootstrap).
`PLAN.md` was committed before the first model run (commit 6e09fc3) and is unchanged since; an independent fresh-context review of the
first draft led to changes (richer GLM tier G-R, a stronger trivial baseline B2, an untuned LightGBM reference, tuning
on validation RMSE, week-block bootstrap, weather-known wording, one secondary seed to respect the compute cap).
Review suggestions not adopted: a basis for the tolerance (none exists in the data, 10% is a convention, 5% and 20% are shown), rolling-origin
inner validation, a no-weather variant, a negative-binomial interval, and multiplicity correction.

- **Targets/Metric.** cnt = casual + registered predictions. Deciding metric: RMSE of cnt. MAE, RMSLE and Poisson deviance are reported, not deciding.
- **Primary split:** forward chaining; test blocks 2012 Q2, Q3, Q4 (6,558 hours), each trained on all earlier data.
  **Secondary split:** 5-fold CV grouped by calendar week, 1 seed, 17,379 out-of-fold hours (optimistic: neighbouring weeks are in training).
- **Models.** B0 (mean per hour x workingday), B2 (mean per hour x workingday x season); GLM_I (sklearn PoissonRegressor, 24 hour x
  workingday terms, holiday, season, weather class, temp, temp^2, humidity, wind, year; 62 coefficients per target); GLM_M (hour and
  workingday main effects only); GLM_R (GLM_I + hour x temp + hour x bad weather; 110 per target); GBT (LightGBM, Poisson objective, separate
  casual / registered, 12 features); GBT_S (LightGBM on the GLM's features); GBT_D (LightGBM defaults, untuned).
- **Tuning budget.** 15 candidates for every tuned family (L2 penalty grid for GLMs, random-search configs for GBT), chosen on the
  RMSE of the target on the last 3 months of the training window (random 20% of weeks in the secondary split).
- **Uncertainty.** Paired bootstrap resampling calendar weeks (2,000 draws, seed 12345; 40 weeks primary, 105 secondary). Each CI was checked to contain its point estimate (asserted in code). Tuning randomness is not in the CI.
- Compute: 145 s single thread (`results/runtime.json`).

## Results (primary, forward chaining; `results/analysis_forward.json`)
| Model | RMSE | MAE | RMSLE | Poisson deviance | RMSE ratio to GBT (95% CI) |
|---|---|---|---|---|---|
| B0 trivial | 153.1 | 109.5 | 0.61 | 77.6 | 2.414 (2.227 to 2.608) |
| B2 trivial | 137.7 | 97.5 | 0.52 | 59.3 | 2.172 (1.974 to 2.365) |
| GLM_M | 105.9 | 73.7 | 0.61 | 37.2 | 1.670 (1.562 to 1.776) |
| GLM_I | 77.0 | 49.7 | 0.39 | 17.7 | 1.214 (1.091 to 1.345) |
| GLM_R | 73.5 | 46.9 | 0.38 | 16.6 | 1.160 (1.037 to 1.289) |
| GBT_D (untuned) | 67.2 | 43.8 | 0.39 | 15.5 | 1.059 (1.023 to 1.096) |
| GBT_S (GLM features) | 66.8 | 43.2 | 0.36 | 15.2 | 1.053 (1.010 to 1.100) |
| GBT (tuned) | 63.4 | 40.7 | 0.35 | 13.6 | 1 |

Claims against the plan:
- **C1 (decides): not established at 10%, refuted at 5%.** R(GLM_I) = 1.214 (1.091 to 1.345): worse than GBT beyond noise, tolerance 10% neither confirmed nor refuted (lower bound 1.091 < 1.10); at 20% also not established.
  Other metrics for GLM_I: MAE 1.220 (1.092 to 1.355), RMSLE 1.097 (1.022 to 1.187), deviance 1.309 (1.131 to 1.518): the GLM is not better under any of them.
- **C2:** GLM_M 1.670, refuted at every tolerance. GLM_R 1.160 (1.037 to 1.289), not established at 5, 10, 20%.
- **C3 (equal features):** GLM_I / GBT_S = 1.152 (1.061 to 1.243): most of the gap is model class, not feature set. GBT_S / GBT = 1.053 (1.010 to 1.100) is the feature effect. GLM_I / GLM_R = 1.046 (1.029 to 1.067).
- **C4: held.** GLM_I / B0 = 0.503 (0.451 to 0.556), GLM_I / B2 = 0.559 (0.494 to 0.629); GBT and GLM_R also well under both.
- **C5 (random-week CV, `results/analysis_randomcv.json`):** GBT RMSE 46.5 against GLM_I 54.1; GLM_I ratio 1.164 (1.126 to 1.203) refuted at 10%, not established at 20%; GLM_R 1.107 (1.070 to 1.143), refuted at 5%, not established at 10%, held at 20%; GLM_M 1.718. GLM_I / GBT_S = 1.086 (1.056 to 1.119).
- **C6 (calibration, not in verdict): failed.** Coverage of the central 90% Poisson interval for cnt: GLM_I 0.396, GLM_R 0.424, GBT 0.459 (secondary split 0.459, 0.491, 0.557). Mean Pearson (y-mu)^2/mu is 16.8 (GLM_I), 14.2 (GBT): heavy overdispersion, so the Poisson variance assumption is false for all of them.
- **Tuned vs untuned GBT:** 5.9% RMSE (1.023 to 1.096 for GBT_D / GBT). Tuning is worth less than the model-class difference.
- **Parameter stability** (`results/glm_stability.json`): the median across-fold SD of a coefficient is 0.05 (casual) and 0.016 (registered) for GLM_I; the year effect moves from 0.49 to 0.33 (casual) across the three training windows, the max coefficient SD is 0.59.
- Per-fold RMSE (descriptive, `per_fold_rmse`): Q2 GBT 54.8 / GLM_I 91.4 / GLM_R 89.9; Q3 70.2 / 68.1 / 62.9; Q4 64.1 / 69.2 / 64.8. In Q3 the GLMs match or beat the trees; the pooled gap comes mostly from Q2, where the training window has only three months of 2012 to learn the year level shift.

## Elegance (7 criteria, 0 to 2)
| Criterion | Score | Evidence |
|---|---|---|
| GOAL | 1 | Poisson deviance fits counts; the task is RMSE of cnt, which the log-linear model does not target directly. |
| THEORY | 1 | Poisson counts with log link is a standard theory, but Pearson ratio 14 to 17 shows it does not hold here. |
| PARAMS | 1 | 62 coefficients per target (124 total) for GLM_I, not few; coefficients mostly stable, year effect not. |
| READ | 2 | Coefficients are multiplicative rate effects, readable. |
| BASE | 0 | Worse than tuned GBT beyond noise (CI of GLM_I excludes 1 on both splits; GLM_R CI excludes 1 on the secondary split and, barely, on the primary). |
| COST | 2 | Public data, 145 s CPU. |
| UNC | 0 | 40 to 46% coverage against 90% nominal. |

Own score 7/14 = 50% (partly elegant), but BASE = 0, so the label is **simplification**.
Independent-judge score: see "Independent judge" below.

## Independent judge (fresh-context subagent)
It checked 25 numbers against `results/` and found no numeric mismatch; it flagged two wording problems, now fixed: the headline had said
"does not hold" although the plan's rule gives "not established" for the primary split, and GLM_R's 5% result differs between splits. It also
noted that GLM_R's RMSLE CI on the primary split includes 1 (0.999 to 1.167), so "worse than trees" holds for RMSE, not for every metric.
**Verified score: 7/14 = 50% (partly elegant), label "simplification" because BASE = 0**, the same as my score, with GOAL 1, THEORY 1, PARAMS 1, READ 2, BASE 0, COST 2, UNC 0.
Alternative readings it gave: (a) the primary gap comes mostly from Q2 (short training window, year level shift), so it may be a nine-month single-year artefact
rather than a stable model-class gap, since in Q3 the GLMs match or beat the trees; (b) against untuned GBT the GLM_R looks closer; (c) the verdict
depends on the 10% tolerance (at 20%, GLM_R holds on the interpolation split); (d) the UNC score does not separate GLM from GBT because the trees are also overconfident (0.46 coverage).

## Limits
- One test year (9 months, 3 blocks, 40 weeks): no year-to-year variation; the 2012 level shift is learnt from `yr`.
- Weather is observed, not forecast; real forecasting would be worse for all models.
- Tuning inner validation (last 3 months) is seasonally different from the test block; tuning noise is not in the CIs; a single random-search seed.
- The tolerance is a convention. The verdict at 10% depends on the CI edge: R = 1.214 with lower bound 1.091. No multiplicity correction.
- Secondary split is interpolation (optimistic). Predictions were not compared with any negative-binomial / quasi-Poisson interval.
- The GBT is one family (LightGBM); other boosters were not tried.

## Post hoc
No plan item was changed after results. The per-fold reading (Q2 drives the gap) and the tuned/untuned GBT comparison were computed from the pre-planned outputs and are descriptive.

## Reproduce
`uv sync; uv run python src/download.py data/raw; uv run python src/screen.py; uv run python src/run.py; uv run python src/analyse.py`
