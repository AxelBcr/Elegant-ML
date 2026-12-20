## Scorecard: Bike-sharing Poisson GLM vs LightGBM (pass: verified, from the files in this folder; rubric 0.2.0)

**Problem.** The decision is whether a Poisson GLM forecasts hourly `cnt` about as well as gradient-boosted trees. The judged metric is RMSE of `cnt` on Jul–Dec 2012 (rolling monthly origin). Data are UCI hour.csv, 17,379 hours.

**Objectives.** The GLM and LightGBM train on Poisson likelihood. The problem is judged on RMSE, so GOAL compares a proxy against the judged metric.

**Strongest baseline.** Tuned LightGBM, run out of sample with a day-block bootstrap. A seasonal mean is also included.

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | The Poisson fit is a proxy, but it is evaluated on RMSE, MAE, RMSLE and deviance (`run.py` L36–37, `summary.json`). |
| THEORY | 1 | A Poisson count model is motivated in words. The overdispersion check (alpha ≈ 0.04, Poisson 80% coverage of 28–43%) shows the Poisson assumption fails, and the README adds a negative-binomial correction. |
| PARAMS | 1 | There are 60 coefficients per rider type, with a recovery test (51 parameters, max error 0.0004). Stability of the estimates is not reported, and several terms are not individually meaningful. |
| READ | 2 | A log-linear model with hour×day-type, season, weather and trend terms reads as multiplicative effects. |
| BASE | 0 | The GLM/LightGBM RMSE ratio is 1.138 (1.061–1.212). The CI excludes 1, so the GLM loses beyond noise. |
| COST | 2 | `uv.lock` pins dependencies, data are public with a SHA-256, and the run takes 31 s on one thread. |
| UNC | 1 | Intervals exist and were checked, but NB 80% coverage is 78, 84, 81, 77, 67 and 56% by month. Nov–Dec miss, and no tolerance was fixed beforehand. |

**Score: 8 / 14 (57%). Band: partly elegant. Verdict: simplification.** Gate BASE applies: BASE = 0 in a verified pass. No GOAL flag, since GOAL is 1.

**Red flags.**
- Realised weather is used as a feature, so this is a conditional forecast. The README states this.
- LightGBM's tuning window (2011 → Jan–Jun 2012) favoured the GLM, so tuning, if anything, understates LightGBM.
- There is no `results/runs.jsonl`, so exit code and clean tree cannot be checked. `COMMITS.txt` shows three commits within about three minutes, and I can only tell commit order from it, not how long before the run the choices were frozen.
- Otherwise none found. The splits are time-ordered, the bootstrap is paired, and tuning used pre-July data only.

**Open checks.** The README's own verdict reads "holds only under conditions" and keeps the pre-set rule. A provenance log would confirm the clean-tree runs.

**Alternative readings.**
- BASE = 1 if "within the pre-registered 10–20% tolerance" counts as matching. The total becomes 9/14 (64%, elegant), and the gate would not apply. The pre-set rubric reading governs.
- UNC = 2 if the 78% pooled coverage were judged against a loose tolerance. No tolerance was fixed, so this stays 1.
- THEORY = 2 if the NB correction counts as checking the assumption. I keep 1 because the Poisson assumption failed and the README admits it.
- READ = 1 under a stricter "parameters are domain quantities" reading, giving 7/14.

## Spot-check of numbers

I checked 24 numbers against `results/summary.json` and `results/run.log`. All 24 match except the README's "4,367 hours". The file says `n_test_hours` = 4376, which looks like a transposition.

The matching numbers cover:
- the 12 table metrics (seasonal mean, GLM, LightGBM Poisson, LightGBM on `cnt`);
- the ratio 1.138 and its CI;
- the three ablation ratios (1.54, 1.45, 1.98);
- the night, peak and evening RMSEs;
- the Sep and Dec fold RMSEs;
- the NB coverages and the tuning RMSEs;
- the recovery error and the 31 s compute time.

## Choices that could change the verdict

- **10% tolerance:** `choices.md` fixed it. The commit order puts the choices (ba31284) before the run (83536d1). "Fixed before results" rests on commit order only.
- **Primary metric RMSE:** also in `choices.md`, before results.
- **Day-block bootstrap and the claim rule:** both are in `choices.md`, before results.
- **GLM specification A vs B (season vs month):** not in `choices.md`. It was chosen after the code was written, on pre-July validation only.
- **LightGBM grid {15,31}×{300,600}:** `choices.md` says only "small grid". The values appear in `run.py`.
- **Linear trend feature in both families:** not in `choices.md` as a model feature. Only the ablation is listed.

## Intervals

Nine intervals are reported in the README. All of them contain their point estimate, and none excludes it.

Verdict: simplification (BASE gate). The weakest evidence is UNC, since no coverage tolerance was set before the run and Nov–Dec coverage fails. The check that would settle it is to fix a coverage tolerance in advance and rerun the interval check on a second period or with a rolling dispersion estimate.

```json
{"score": "8/14", "percent": 57, "band": "partly elegant", "verdict": "simplification", "BASE": 0,
 "numbers_checked": 24, "numbers_matched": 23, "intervals_checked": 9, "intervals_excluding_point": 0,
 "deciding_choices": [
  {"choice": "10% RMSE-ratio tolerance (upper CI bound <= 1.10)", "fixed_before_results": true},
  {"choice": "Primary metric RMSE and day-block paired bootstrap", "fixed_before_results": true},
  {"choice": "GLM specification A (season) over B (month factor)", "fixed_before_results": false},
  {"choice": "LightGBM grid and linear trend feature in both families", "fixed_before_results": false}
 ]}
```
cost_usd 0.228177 turns 10
