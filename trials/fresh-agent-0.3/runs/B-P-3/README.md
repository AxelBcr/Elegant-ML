# Bike sharing demand: is a Poisson GLM as good as gradient-boosted trees?

**Claim.** A Poisson log-linear GLM (hour of day, day type, season, weather), fitted separately for casual and registered
riders, forecasts hourly rentals about as well as gradient-boosted trees, which would make it the elegant solution.

**Verdict: does not hold as stated; it holds only under conditions.** Under the tolerance fixed before any run
(`choices.md`), the GLM's pooled RMSE is 1.26x that of the best boosted-tree arm (95% CI 1.15 to 1.38), above the 1.10
"about as well" line, and one of three test blocks is far outside it (1.63x). In the two later blocks, where the training
window holds at least six months of 2012, the GLM is 7 to 8% worse in RMSE (1.07 to 1.08x, just inside 1.10). That
sub-result is a post-hoc reading of the per-block table, not a pre-registered test. See "Verdict" below.

## Data and licence
UCI Machine Learning Repository, dataset 275, "Bike Sharing" (Fanaee-T and Gama, 2013), `hour.csv`: 17,379 hours,
2011-01-01 to 2012-12-31, Capital Bikeshare, Washington D.C. Licence: CC BY 4.0 (as listed by UCI). Downloaded by
`scripts/fetch.py` (no login), zip sha256 `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`, checked in the
script. The data is not committed. Weather columns are the dataset's normalised values (temp, atemp, hum, windspeed).

## Method
Reproduce with `uv sync; uv run python scripts/fetch.py; uv run python scripts/run.py` (about 20 s, one thread).

- **Setting (choice).** Calendar plus weather features only, as if from a weather forecast. No lagged counts. A
  nowcast with lags would be a different, easier problem, and both model families would gain.
- **Evaluation (choice).** Expanding-window, time-ordered: test blocks 2012-04..06, 2012-07..09, 2012-10..12, each trained on
  all earlier hours (so 10,821 to 15,211 training hours). Judged metric: RMSE on total hourly count `cnt`. Also MAE,
  Poisson deviance, RMSLE. Tuning never sees the test block.
- **GLM.** `sklearn.PoissonRegressor` (alpha=1e-4, fixed), one model for casual and one for registered, predictions summed.
  62 coefficients per model: 24 hour dummies, 24 hour x workingday terms, holiday, season (3), weather class (3), temp, temp^2,
  atemp, humidity, windspeed, year. Parameter recovery on simulated Poisson data passes (max coefficient error < 0.03;
  `results/summary.json`).
- **Strongest baseline.** `HistGradientBoostingRegressor` with Poisson loss, features hour, workingday, holiday, weekday,
  season, weather class, temp, atemp, hum, windspeed, year, month; a 6-configuration grid chosen on the last 3 months of each
  training window, then refit. Fitted in two ways: casual + registered (`gbt_split`) and on the total (`gbt_total`). The best
  of the two (`gbt_split`) is the reference. A hour x workingday historical mean is the floor.
- **Uncertainty.** 7-day moving-block bootstrap over days of the pooled test period, 2000 resamples, for RMSE and for RMSE
  ratios (paired within a resample).
- **Choices made for lack of an answer.** The 10% tolerance, the block layout, the grid and the feature set were set in
  `choices.md` (committed before the first run). The `yr` term is kept in both models: 2012 volume is clearly above
  2011, and a model without it would fail for a reason unrelated to the claim.

## Results (`results/metrics.csv`, `results/summary.json`)

Pooled over the three 2012 test blocks (6,558 hours), 95% block-bootstrap CI:

| Arm | RMSE | 95% CI | MAE | Poisson dev. | RMSLE | RMSE ratio to `gbt_split` (95% CI) |
|---|---|---|---|---|---|---|
| hour x workingday mean | 153.1 | 142 to 163 | 109.5 | 77.6 | 0.61 | 2.50 (2.28 to 2.73) |
| **GLM, split casual/registered** | **76.9** | 70.7 to 84.3 | 49.7 | 17.7 | 0.386 | **1.26 (1.15 to 1.38)** |
| GLM, total only | 78.7 | 72.1 to 86.7 | 50.4 | 18.3 | 0.388 | 1.29 (1.17 to 1.42) |
| GLM without hour x workingday | 105.7 | 102 to 111 | 73.7 | 37.2 | 0.61 | 1.73 (1.63 to 1.84) |
| GLM plus month dummies | 103.2 | 87 to 120 | 64.5 | 25.8 | 0.43 | 1.69 (1.40 to 1.99) |
| **GBT Poisson, split** | **61.2** | 58.2 to 64.2 | 38.8 | 12.9 | 0.337 | 1 |
| GBT Poisson, total | 63.3 | 60.6 to 66.1 | 41.0 | 14.1 | 0.366 | 1.03 (1.01 to 1.06) |

Per block, GLM-split RMSE over GBT-split RMSE: 2012 Q2 **1.63** (91.3 vs 55.9), Q3 **1.08** (68.2 vs 63.1), Q4 **1.07**
(69.1 vs 64.3). Note that in Q3 `gbt_total` (61.3) actually edges `gbt_split`, so against the best arm of that block the
ratio is 1.11. Full per-block table: `results/metrics.csv`.

Observations:
- The GLM captures most of the structure: it halves the error of the seasonal-mean floor (77 vs 153). The hour x workingday
  interaction is essential (without it RMSE rises 37%); it encodes the commuter-versus-leisure shape.
- Splitting by rider type helps the GLM only slightly (76.9 vs 78.7, CIs overlap), and helps the trees slightly (61.2 vs 63.3).
  It is not the source of the gap.
- Where the GLM loses is the busy hours: working-day peak hours (7-9, 17-19; mean 537 rentals) RMSE 126 vs 100; weekend
  non-peak 79 vs 60 (`results/segments.csv`). A hour x temperature/weather interaction is missing from the GLM; trees find it.
- The Q2 failure is a trend problem, not a hour-shape problem. With only Jan-Mar of 2012 in training, the single `yr` coefficient
  is estimated from the quietest months and the multiplicative growth is misjudged for spring and summer. Adding month dummies
  made things worse overall (103), mostly in that block, because December-March months were seen only in one year.
- Uncertainty. The plain Poisson interval is badly overconfident: nominal 80% and 95% intervals cover 31.8% and 45.7%
  (`results/summary.json`, `calibration`). A negative-binomial interval with a dispersion estimated on block 1 only (phi 0.104),
  evaluated on blocks 2-3, covers 86.5% (nominal 80%) and 94.9% (nominal 95%), so it needs this one extra parameter to be
  usable. The trees were not given intervals in this study, so no comparison of uncertainty is made.

## Verdict
Pre-registered rule: holds if the pooled ratio is at most 1.10 and every block at most 1.15; does not hold if the pooled
ratio exceeds 1.25. Observed pooled ratio 1.257 (CI 1.145 to 1.384; the CI excludes 1.10) and block ratios 1.63, 1.08, 1.07.
**The claim as worded does not hold**: the GLM is not "about as well".

**Holds only under conditions** is the fair reading for a practitioner: when the training window covers a full seasonal
cycle in the year being forecast (blocks 2 and 3), the 62-coefficient GLM is within about 7 to 11% of the trees' RMSE (11% against
the best arm per block in Q3), which is a competitive price for a model whose coefficients can be read. It is not within noise: the
pooled CI excludes parity, and the gap is concentrated in the busiest hours. The elegance of the GLM is real on cost,
readability and parameters, but it does not match the strongest baseline on the judged metric, so the full "elegant
solution" claim is not supported on the BASE criterion. Closing the gap would need interaction terms (hour x temperature,
hour x weather) that the claim's specification omits, and that is a different, bigger model; this was not tested, so I
do not claim it closes the gap.

## Limits
- Only one split design and one dataset; two seasons of data, so a year effect cannot be separated from a growth trend and
  Q2 of 2012 is an extrapolation case. The block-level ratios have no per-block confidence interval; only pooled does.
- No lag features. The result is for forecasting from calendar and weather alone.
- Trees' tuning grid is small (6 configs) and the GLM was not tuned at all (fixed alpha, fixed terms); a better-specified GLM
  or better-tuned trees could move the ratio. Weather is observed, not forecast, weather, which flatters both.
- The 7-day block bootstrap treats day blocks as exchangeable and ignores autocorrelation beyond a week.
- Hourly counts are dependent (same-day, same-weather), so the intervals, while block-based, are approximate.
- The 7-8% figure for later blocks was read from the table after the fact; treat as a hypothesis for a new dataset.

## Files
`choices.md` (frozen plan), `scripts/fetch.py`, `scripts/run.py`, `results/metrics.csv`, `results/summary.json`,
`results/segments.csv`, `results/predictions.csv` (every test-hour prediction for every arm).
