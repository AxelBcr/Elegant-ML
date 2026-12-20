# Judge report: Abrams' law plus an age term vs gradient-boosted trees, on concrete strength

I read the files only and ran no model. I did not read `run.py` or `fetch.py`, so the code-level red-flag check (split logic, normalisation, seeds) is not done.

**Problem.** Predict concrete compressive strength in MPa from 8 inputs on 1,030 rows (428 distinct mixes). The judged metric is out-of-sample RMSE. The test is whether a few-parameter Abrams model has an RMSE within 10% of boosted trees. That tolerance is the upper end of the 95% CI of the RMSE ratio being at most 1.10.

**Objectives.**
- Optimised: least squares in MPa for the Abrams models, and the usual squared-error loss for the boosted trees.
- Judged: RMSE in MPa on new mixes, by 5-fold GroupKFold with 10 repeats.

The two match, so GOAL is clean.

## Scorecard: Abrams-family models (A1, A2, A3) (pass: verified; rubric 0.2.0)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 2 | Squared-error fit in MPa, judged on out-of-fold RMSE in MPa (`choices.md`, README Method). |
| THEORY | 1 | Abrams' law is named, but its assumptions are not checked on this data. The age terms are ad hoc, and the README admits there is no ablation isolating the exponential. |
| PARAMS | 1 | Each parameter has a meaning, and recovery on simulated data works for A2 (`meta.json`). The full-data parameters carry no CIs and no fold-to-fold spread. A3 has `h` ≈ -0.0003, a parameter that does nothing. |
| READ | 2 | The fitted values are domain quantities: slag counts as 0.73 and fly ash as 0.50 of a cement unit, and the age half-saturation is about 6 days. An expert can predict how the output moves. |
| BASE | 0 | The ratio to LightGBM is 2.04 [1.86, 2.24] for A1, 1.91 [1.74, 2.09] for A2 and 1.41 [1.29, 1.53] for A3. All lose beyond noise against a baseline that was fixed in advance. |
| COST | 2 | Public data with a hash, `uv.lock`, one command, 176 s on one thread. |
| UNC | 0 | Only point predictions. The bootstrap CIs cover the evaluation metric, not predictive intervals. |

**Score: 8 / 14 (57 %).** The band is partly elegant, but **Gate BASE** applies, so the verdict is **simplification**. The method drops part of the problem.

**Red flags.** None serious. The grouped CV is a guard against leakage, and it also exposes leakage in the trees under random KFold (4.05 against 5.47).
- The baselines are fixed-preset boosted trees plus one small tuned grid (3 repeats, `num_leaves` ≤ 31). The tuned model is not tuned hard, but the 1.4–2× gap makes that moot.
- A3 is the author's own extension. It is a fairer test of the claim, not a way of inflating the result.
- `runs.jsonl` has 930 per-fold rows with no exit code and no clean-tree marker. Provenance is therefore only partly shown. `COMMITS.txt` does show the freeze commit (19:23:10) before the run commit (19:26:44) on 2026-12-20.

**Open checks.**
- Ablate the exponential form against a linear `w/c` form.
- Add CIs on the fitted parameters.
- Run a heavier boosted-tree search.

**Alternative readings.**
- THEORY 2 if "Abrams' law is the named law, and the A3 fit is readable" were accepted without checks. The rubric needs the checks, so 1 governs.
- UNC N/A if the problem is read as point prediction only. That would give 8 / 12 (67 %), still with BASE 0, so the verdict is unchanged.
- GOAL 1 under the forecast-then-decide trap. Here there is no downstream decision, so 2 stands.
- PARAMS 2 would need the stability of the real-data estimates, which is not reported.

## Spot-check of 20 numbers against `results/`

The 19 matches are:
- the group-CV RMSEs and CIs for mean, OLS, A1, A2, A3, HistGB, XGBoost and LightGBM;
- the random-KFold RMSEs;
- the R² column;
- the 3 key ratios with their CIs, plus 1.66 for A2 against tuned LightGBM;
- the tuned 5.72 and the "26 %" bias (4.05 / 5.47);
- the ratio of 2.56;
- the age errors of 12.1 and 5.1 MPa;
- the A3 and A2 fitted parameters;
- the recovery values, n = 428 and 176 s;
- the `.xls` hash.

Two statements do not match exactly, and I counted only the first as a failed number:
- **"RMSE sd 0.03–0.14 MPa."** The file's range is 0.025 to 0.258. HistGB is 0.156 and tuned LightGBM is 0.258. The prose range covers only the smaller values.
- **"A2 is worst … at 3-7 days."** The 3-7 day bin is 10.43, but 14-28 days (10.69) and 28-60 days (11.17) are worse. This is a claim, not a number, so it is outside my count.

The README also says "1.9–2.0 times" for the 3-parameter models, while A1 against LightGBM is 2.04. This is a minor rounding issue.

## Choices that could change the verdict

| Choice | Fixed before results? |
|---|---|
| Tolerance 1.10 on the CI upper bound | Yes. `choices.md`, frozen at commit 89c7c24 (19:23) before the run commit (19:26). |
| GroupKFold on the 7-component mix as primary | Yes, in `choices.md`. |
| Boosted trees with preset hyperparameters; tuned LightGBM on 3 repeats only | Yes, in `choices.md`. |
| Abrams forms A1, A2 and A3 | Yes, all three are in `choices.md`. |
| Which GBT is "best" (LightGBM as the reference) | After. `choices.md` says "best GBT" without naming it, and the README picked LightGBM from the results. It makes no difference: every ratio is far above 1.10. |
| The README's reading of "Abrams' law plus an age term", and the untested possibility of other age terms | After. The README flags it as a limit. |

## Intervals

I checked 13 intervals: the 10 group-scheme RMSE CIs and the 3 key ratio CIs. Every one contains its point estimate, so none excludes it.

**Verdict:** simplification. The weakest criterion is BASE, which scores 0 because the models lose to boosted trees.
**Check that would settle it:** a larger boosted-tree search, which cannot close a 1.4–2× gap, and an ablation of the exponential form.

```json
{"score": "8/14", "percent": 57, "band": "partly elegant", "verdict": "simplification", "BASE": 0,
 "numbers_checked": 20, "numbers_matched": 19, "intervals_checked": 13, "intervals_excluding_point": 0,
 "deciding_choices": [
  {"choice": "Tolerance: RMSE ratio CI upper bound <= 1.10", "fixed_before_results": true},
  {"choice": "GroupKFold by identical mix as primary CV", "fixed_before_results": true},
  {"choice": "GBT preset hyperparameters, tuned LightGBM on 3 repeats only", "fixed_before_results": true},
  {"choice": "Abrams forms A1, A2, A3", "fixed_before_results": true},
  {"choice": "LightGBM as the reference GBT", "fixed_before_results": false},
  {"choice": "Reading of 'Abrams law plus an age term' (other age terms untested)", "fixed_before_results": false}
 ]}
```
cost_usd 0.21607569999999998 turns 12
