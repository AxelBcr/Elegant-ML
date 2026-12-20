# Bike sharing demand: does a Poisson GLM forecast about as well as gradient-boosted trees?

**Verdict: the claim does not hold** (verdict on the case: *not reproduced*). On the pre-registered primary test the
Poisson GLM's RMSE is 1.48 times that of tuned gradient-boosted trees (95% interval 1.26 to 1.70). The "about as well"
margin was 1.10. Elegance verdict: **simplification** (BASE = 0).

Everything below is produced by `src/01_download_screen.py`, `src/02_run.py`, `src/03_summary.py`, `src/04_posthoc.py`
(run in that order with `uv run python src/<file>`; about 211 s of one-thread compute for the model runs).
Pre-registered plan: `PLAN.md` (committed before any model run; amendments after an independent plan review are in
its section "Pre-run amendments"; nothing was edited after the first model run). Files in `results/` are named in brackets.

## 1. Question
Claim: a Poisson log-linear GLM on hour of day, day type, season and weather terms, fitted separately for casual and
registered riders, forecasts hourly rentals about as well as gradient-boosted trees (GBT). "About as well" is defined
in the plan as: the upper end of the 95% interval of the ratio RMSE(GLM)/RMSE(GBT) is below 1.10. The 10% margin is a
convention, not derived from a cost; the ratios are reported so a reader can apply another margin.

## 2. Data and licence
UCI Machine Learning Repository dataset 275 "Bike Sharing" (Fanaee-T and Gama, 2013), file `hour.csv`, Capital Bikeshare,
Washington D.C. Licence: Creative Commons Attribution 4.0 (stated on the dataset page). URL:
`https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip`, no login. sha256 of the zip
`b70182d0...e845401`; of `hour.csv` `e03de4ee...829504f` (full values in `results/data_screen.json`).
Screening without any model [data_screen.json]: 17,379 rows, 2011-01-01 to 2012-12-31, no missing values, no
duplicate rows or date-hours, `cnt = casual + registered` in every row. 165 of the 17,544 hours in the span are absent
from the file (probably hours with no rentals; this was not verified). `casual` is 0 in 1,581 rows and `registered` in 24.
Variance to mean ratio is about 68 for casual, 149 for registered (mean 35.7 / variance 2431; mean 153.8 / variance 22909),
so counts are strongly overdispersed relative to Poisson. Leakage rule: no outcome or lag of an outcome is a feature.
Weather is the observed weather of the target hour, so every result is a forecast *conditional on known weather*.

## 3. Method and baselines
- **GLM** (the claim): scikit-learn `PoissonRegressor`, one model per rider type, forecast of `cnt` = sum. Terms: hour (one-hot),
  workingday, holiday, weathersit, season or month, temp, hum, windspeed, yr, optionally hour x workingday and a temp spline.
  Budget: 8 configurations, chosen per fold by validation Poisson deviance.
- **Rich GLM** (declared before running, separate tier): adds hour x workingday x temp and hour x workingday x bad-weather
  terms and splines on temp, hum, windspeed; 4 configurations. About 200 parameters per target.
- **GBT**: LightGBM, Poisson objective, one model per rider type, 12 raw features, 8 random configurations (seed 42), same selection rule.
  Sensitivity: 24 configurations (`gbt24`).
- **Trivial baselines**: T1 = training mean by hour x workingday; T2 = training mean. T1 is weak; a stronger
  seasonal-naive baseline was not built (the tuned GBT is the strong baseline).
- **Design A (primary, forecasting)**: rolling origin; test blocks May-Jun, Jul-Aug, Sep-Oct, Nov-Dec 2012, each trained
  on all earlier data; 5,840 test hours, 245 days. Selection uses the last two months before each block.
- **Design B (robustness)**: train days 1-19 of each month, test day 20 to month end, both years; 6,493 hours, 275 days.
  It interpolates and is optimistic for both models.
- **Metrics**: RMSE of `cnt` (primary), plus MAE, RMSLE and Poisson deviance. **Uncertainty**: paired bootstrap over blocks of 7
  consecutive test days, 2000 resamples, seed 1; the code asserts that every interval contains its point estimate.
  The intervals cover test-sample noise only, not variation from refitting or selection.

## 4. Results
All numbers from `results/summary.md` (generated), `metrics.json`, `claims.json`, `per_fold_metrics.csv`, `calibration_pooled.csv`.

**Absolute error of `cnt`, design A, point [95% interval]:**

| model | RMSE | MAE | Poisson deviance |
|---|---|---|---|
| T2 global mean | 237.5 [224.0, 249.6] | 180.8 | 236.6 |
| T1 hour x workingday mean | 150.1 [138.9, 160.2] | 107.4 | 73.3 |
| GLM (plain) | 94.7 [81.8, 105.8] | 60.0 [51.3, 68.4] | 23.4 [18.2, 29.0] |
| GLM (rich) | 87.0 [74.8, 97.4] | 55.1 | 20.9 |
| GBT, 8 configs | 64.1 [60.4, 68.2] | 41.3 [39.1, 43.6] | 13.6 [11.7, 16.0] |
| GBT, 24 configs | 62.4 [58.5, 66.4] | 40.2 | 13.1 |

**Key ratios GLM / GBT (95% interval; PASS only if upper end < 1.10):**

| claim | metric | ratio | interval | status |
|---|---|---|---|---|
| C1 design A (decisive) | RMSE | 1.476 | 1.255 to 1.701 | FAIL |
| C2 design B | RMSE | 1.185 | 1.118 to 1.248 | FAIL |
| C3 design A | Poisson deviance | 1.720 | 1.386 to 2.095 | FAIL |
| design A | MAE | 1.453 | 1.224 to 1.697 | FAIL |
| design A | RMSLE | 1.213 | 1.157 to 1.273 | FAIL |
| design A, GBT with 24 configs | RMSE | 1.517 | 1.292 to 1.753 | FAIL |
| design A, rich GLM / GBT | RMSE | 1.357 | 1.150 to 1.570 | FAIL |
| design B, rich GLM / GBT | RMSE | 1.135 | 1.059 to 1.198 | INCONCLUSIVE |
| design A, casual only | RMSE | 1.085 | 1.035 to 1.142 | INCONCLUSIVE |
| design A, registered only | RMSE | 1.541 | 1.288 to 1.803 | FAIL |
| C4 design A, GLM / T1 | RMSE | 0.631 | 0.545 to 0.711 | GLM beats the trivial baseline |

Decision by the pre-registered truth table [claims.json]: C1, C2 and C3 all FAIL, the rich GLM also fails, so
**"does not hold"**. The GBT's seed-to-seed RMSE range on design A is 0.875 (about 1.4% of 64.1) over seeds 0-4
[metrics.json], far smaller than the ratio interval, so GBT randomness does not change any status. Plain GLM selected
configuration 6 or 7 (hour x workingday interaction plus temp spline) in every fold, so the GLM's own tuning went to its
richest options [selection.json]. The GBT's selected configurations varied between folds.

**Per fold, design A, `cnt` RMSE** [per_fold_metrics.csv] (GLM / GBT): May-Jun 141.2 / 54.2; Jul-Aug 74.8 / 69.7;
Sep-Oct 63.3 / 69.2; Nov-Dec 79.0 / 62.2. The GLM beats the GBT in one fold of four. The gap is concentrated in the first fold.

**Post hoc (not in PLAN.md; exploratory)** [posthoc_first_fold.json, posthoc_bias_ratio_pred_over_actual.csv]:
dropping the May-Jun fold, the plain GLM / GBT RMSE ratio on the remaining 4,376 hours is 1.083 (0.998 to 1.180), which is
inconclusive against the 1.10 margin, and the rich GLM / GBT ratio is 0.991 (0.901 to 1.090). On May-Jun alone the
ratio is 2.61 (2.47 to 2.73). In that fold the GLM's total forecast is 1.36 times the actual total (GBT: 1.02)
[bias file]. The only year-growth term is one `yr` multiplier, fitted when 2012 contributed only January-April to training;
that this is the cause was not tested. This subset was chosen after seeing the per-fold table, so it does not change
the verdict; it shows where the GLM loses.

**Uncertainty of the forecast distribution** (informational, C5 not in verdict) [calibration_pooled.csv]. Nominal 90% intervals,
design A, cover: GLM Poisson intervals 55.2% (casual) and 39.8% (registered); GLM negative-binomial intervals (dispersion
estimated on the selection window) 83.1% and 77.2%; GBT negative-binomial 87.5% and 85.0%. None of the GLM variants is in
the pre-set 85-95% band; the GBT's casual interval is and its registered is at the lower edge (85.0%).

## 5. Elegance score (my own)
| criterion | score | evidence |
|---|---|---|
| GOAL | 1 | Poisson deviance suits counts, but the goal is hourly forecast error and the loss is not what the RMSE measures; it also ignores the variance structure (overdispersion about 68 to 149 times the mean) |
| THEORY | 1 | log-linear multiplicative effects on a count law are a standard theory, but the data violate the Poisson variance assumption |
| PARAMS | 1 | 88 to 96 parameters per target across refits (means 94 casual, 92 registered), yet stable across refits: yr coefficient std 0.01 (casual) and 0.03 (registered) over four refits [summary.md]; not "few" |
| READ | 2 | coefficients are multiplicative effects a reader can read |
| BASE | 0 | loses to the tuned GBT beyond noise on RMSE, deviance, MAE and RMSLE (C1, C3 FAIL) |
| COST | 2 | public CC BY data, 211 s of one CPU thread for all model runs |
| UNC | 0 | Poisson 90% intervals cover 40-55% of held-out hours; negative-binomial fix reaches 77-83% |
Total 7 of 14 = 50% ("partly elegant"), but BASE = 0, so the verdict is **simplification**: simple and readable, not competitive.

## 6. Independent judge
A second subagent with fresh context checked 21 numbers from this README against `results/` and found no mismatch.
Its score: GOAL 1, THEORY 1, PARAMS 1, READ 2, BASE 0, COST 2, UNC 0 = **7 of 14 = 50%, partly elegant, verdict simplification**
(verified score, equal to my own). Its remarks on reading and READ: the one-hot, interaction and spline terms make the
GLM somewhat less readable than a short main-effects model would be (I kept READ at 2, the judge also gave 2).

## 7. Limits and choices made unattended
- Conditional forecast with the true weather of the target hour; real forecasts would add error to both models.
- One dataset, one city, two years; the test folds cover only May-Dec 2012. No test fold reaches January-April of a
  second year, where trend and season confound.
- The 10% margin, the 7-day block length, the metric choice and the 8-configuration budgets were chosen by me.
  A larger GBT budget (24) widened the gap slightly (1.52 vs 1.48). A richer GLM family than the "rich" tier was not tried.
- Design B's selection window is the training data's days 14-19, immediately adjacent to the test days; B is optimistic.
- Intervals cover test-sample noise, not refit variation. Only 5 GBT seeds were checked, with one selected configuration.
- The 165 absent hours were not scored. `atemp` was not used in the GLM (collinear with `temp`); 22 rows with `hum = 0` kept.
- Per-rider models are summed to forecast `cnt`; a single GLM on `cnt` was not tested, as the claim specifies per-rider fits.
- Post hoc analyses are labelled as such and do not alter the verdict.
- Bug fixes made during the run (a dtype error and a missing feature-name function in the rich GLM) were code errors,
  fixed before any result was produced; the plan was not changed.

## 8. Alternative readings from the judge, and my response
- The failure is concentrated in the May-Jun 2012 fold (ratio 2.61). Without it the plain GLM is inconclusive (1.083, 0.998 to 1.180)
  and the rich GLM is at parity (0.991). A GLM with a better year-growth term might pass; this was not tried, so the verdict is
  about the specified GLM (and the rich tier) as run, not about every possible GLM. The exclusion is post hoc.
- Design B is less harsh than A (1.185) and the plain GLM's RMSLE ratio there (1.083) is inconclusive rather than FAIL.
- Casual riders alone are inconclusive (1.085), not failed; the failure is driven by registered riders (1.541) and by the sum.
- The intervals rest on four 2012 test blocks (245 days) and exclude refit and selection variance, so they are probably too
  narrow for generalisation beyond this stretch.
- The 8 GLM configurations are hand-structured and the 8 GBT configurations random; equal in count, not in kind. The rich GLM has only 4.
- "Pre-registered" means committed to git by the same agent; the amendments came from an independent plan review and are all
  dated before the first model run (git history of `PLAN.md`: two commits, both before the commit that holds the results).
- The UNC score depends on the 85 to 95% band I set; the GBT's registered coverage (85.0%) sits on the band's lower edge.
