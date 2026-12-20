# PLAN (written before any model run)

## Question
Does a few-parameter model built on Abrams' law plus a curing-age term predict concrete compressive strength
about as well as gradient-boosted trees?

## Data (screened, no model fit; results/screening.json)
UCI 165, CC BY 4.0, 1030 rows, no missing values, 25 exact duplicate rows, ages 1..365 d. The 1030 rows are only
**427 distinct mixes** (same 7 components) observed at several ages (784 rows are in mixes seen at >=2 ages).
This is a leakage risk for ordinary random K-fold: the same mix at another age sits in the training fold.

## Metric
RMSE in MPa (primary), also MAE and R^2. Computed on out-of-fold predictions.

## Splits (both repeated 5-fold, 5 repeats, seeds 0-4; same folds for all models)
- **S_group (PRIMARY)**: folds grouped by mix (identical 7 components), group assignment reshuffled per repeat.
  Question answered: strength of a *new* mix. Chosen as primary because of the leakage above.
- **S_random (secondary)**: plain shuffled KFold on rows (the usual literature protocol; optimistic).

## Models
1. **Mean** (trivial baseline): training mean.
2. **Abrams-5 (the claim model, 5 parameters)**: S = A * exp(-b * W/B) * ln(1 + age/tau), with
   B = Cement + p*Slag + q*FlyAsh (p, q >= 0 are cementing-efficiency factors). Parameters A, b, tau, p, q.
   Fit by nonlinear least squares on MPa (scipy least_squares, bounds, 10 random restarts, best by training SSE).
3. **Abrams-3 (pure Abrams, secondary)**: S = A * exp(-b * W/Cement) * ln(1 + age/tau). Parameters A, b, tau.
   Ignores slag, fly ash and superplasticiser by construction.
4. **Ridge-log (simple tuned baseline)**: ridge on log(strength) with features log(W/(C+Slag+FA)), log(age),
   log(age)^2, and the 7 raw components (standardised); alpha by RidgeCV (grid 1e-3..1e3, 13 values); back-transform
   with exp (no smearing correction; small bias accepted).
5. **LightGBM (strong tuned baseline)**: gradient-boosted trees on the 8 raw features, n_jobs=1.
   Tuning: random search of 15 configs (learning_rate 0.02-0.2 log-uniform, num_leaves 4-31, min_child_samples 5-30,
   n_estimators {100,200,400}, subsample 0.6-1 with subsample_freq=1, colsample_bytree 0.6-1, reg_lambda 0-10),
   scored by inner 3-fold CV (grouped by mix under S_group, shuffled under S_random) on the training part only, seed 0.
   The refit uses the best config on the whole training part.
   Tuning-budget parity: Abrams-5 gets 10 restarts, Ridge-log gets a 13-point alpha grid via inner CV, LightGBM 15
   configs. The models differ in capacity to tune; this is stated, not hidden. Sensitivity: an untuned LightGBM
   default (n_estimators=200, lr=0.1) is also reported.

No feature in any model comes from the target; the age term uses the recorded age. No test-fold information is used
in fitting or tuning.

## Claims and decision rules
- **C1 (the claim)**: Abrams-5 is "about as good as" LightGBM on S_group. Equivalence margin chosen in advance:
  ratio RMSE(Abrams-5)/RMSE(LightGBM) <= 1.10 (10 percent relative; roughly 0.4-0.5 MPa at the expected RMSE).
  Decision with a 95 percent group-bootstrap interval of the ratio (see Uncertainty):
  holds if the upper bound <= 1.10; does not hold if the lower bound > 1.10; otherwise undecided.
  If the point estimate is within 1.10 but the upper bound is not, "not established".
- **C2**: same test under S_random (secondary; reported, not decisive).
- **C3 (pure Abrams)**: same test for Abrams-3 vs LightGBM on S_group.
- **C4 (strong simple baseline)**: does Ridge-log, a comparably simple model, beat Abrams-5 (paired ratio interval
  excluding 1)? Context for the "elegant solution" wording.
- **C5 (beats trivial baseline)**: Abrams-5 RMSE < Mean RMSE (sanity).
- **C6 parameter stability**: report mean, SD and CV of Abrams-5 parameters over the 25 S_group refits; stable if CV < 20 percent for A, b, tau
  (p, q reported only).
- **C7 uncertainty**: 90 percent prediction interval for Abrams-5 from the central 90 percent of training residuals
  (additive, fixed width), coverage checked on held-out folds under S_group; calibrated if coverage in [0.85, 0.95].

## Uncertainty
Group bootstrap over mixes (1000 resamples, seed 0): per row, average the squared error over the 5 repeats; resample
the 427 mixes with replacement; RMSE per model; ratio of RMSEs and difference. Point estimate is the same statistic
on the original sample; each interval is checked to contain it. Also report the SD across the 5 repeats of the per-repeat RMSE.
Interval containing 1 (ratio) or 0 (difference) means the difference is not established.

## Choices that could change the verdict (and what I expect)
- **Split**: under S_random I expect LightGBM to look much better (same mix at other age leaks); under S_group the gap
  should shrink but I still expect LightGBM to win by more than 10 percent. Expect: Abrams-5 RMSE ~ 7-8 MPa vs LightGBM ~ 5-6 (grouped).
- **Metric**: relative error or log-RMSE may favour the multiplicative Abrams form (errors scale with strength); RMSE in MPa is primary
  and a log-scale RMSE is reported as a sensitivity.
- **Baseline tuning**: untuned LightGBM would be weaker; the margin may shrink. Reported as sensitivity.
- **Tolerance**: 10 percent margin; 15 percent and 5 percent also reported (no decision change is claimed from them).
- **Age term form**: ln(1+age/tau) is fixed in advance; alternatives (power law) would change Abrams fit; not explored except as Post hoc.
- **Abrams variants**: Abrams-3 ignores admixtures and should be clearly worse than Abrams-5.
- Prior expectation for the verdict: the claim does not hold (Abrams-5 more than 10 percent worse than tuned LightGBM, interval above 1.10).

## Descriptive extras (not decisions)
RMSE by age bin (<=7, 8-28, >28 d) for each model on S_group.

## Elegance scoring and judge
Seven criteria scored 0-2 as in the case rules, with evidence from results/. UNC is judged by C7; BASE by C1 (BASE 0 means
the verdict is "simplification"). An independent subagent re-checks about 20 numbers and rescores.

## Compute
n_jobs=1. Expected total under 10 minutes; hard budget 15 minutes of model compute (timed in results/timing.json).

---
## Pre-run revision after independent plan review (committed before the first model run; supersedes the text above where they conflict)
Reviewer findings and what was done:
1. *Decision rule ambiguous, 10 percent margin arbitrary, outcome expected to fail.* Rule is now strictly three-way, per split:
   **holds** (upper 95 percent bound of RMSE ratio <= 1.10), **does not hold** (lower bound > 1.10), **undecided** (otherwise). The "not established"
   label is dropped. The 10 percent margin is a judgement ("about as well" = within a tenth); I record that I expected a fail (prior ratio ~1.3), and
   I report the verdict at margins 5 and 15 percent as a sensitivity table; if the margin changes the label, the write-up says so.
2. *Primary split may be the wrong target; C2 not decisive.* Both splits are now decisive. Overall: "holds" only if it holds on both; "holds only under
   conditions" if it holds on one split only (the conditions are named); "does not hold" if it fails on both. S_group stays first because of the
   mix-repeat leakage. Near-duplicate mixes (not exact matches) are not grouped; this is listed as a limit. Exact duplicates stay in (they share a group).
3. *LightGBM never sees W/B or log age.* Added **LightGBM-eng** (same tuning, features = 8 raw + W/(C+Slag+FA) + log(age)) as a sensitivity comparator.
   The primary comparator stays LightGBM on raw features (declared now to avoid picking the best of two afterwards); LightGBM-eng is reported next to it.
4. *Tuning noise / one search seed.* The LightGBM random search seed equals the repeat seed (0-4), so tuning noise is averaged over repeats.
5. *Ridge-log back-transform bias.* Duan smearing factor (mean of exp(train residual)) is applied.
6. *Abrams-3 is the honest "few-parameter" reading.* Both Abrams variants are decided separately (C1 for Abrams-5, C3 for Abrams-3); the verdict names which.
7. *Bootstrap.* Percentile intervals; they capture evaluation variance over mixes (and, through the 5-repeat average, part of the split variance) but not
   training-set variance; stated in the write-up. The SD of per-repeat RMSE is reported next to them.
8. *C4/C5/C6/C7.* C5 is a sanity check only. C4 is decided with the same ratio interval (excludes 1). C6 threshold (CV < 20 percent) is arbitrary and flagged
   as such; CV for p and q reported too. C7 also reports coverage by strength tercile (heteroscedasticity check) in addition to marginal coverage.
9. Elegance criteria: GOAL, THEORY, PARAMS, READ, BASE, COST, UNC, each 0-2; sum over applicable as fraction; >=80 exemplary, 60-79 elegant, 40-59 partly
   elegant, <40 not elegant; BASE 0 makes the verdict "simplification".
