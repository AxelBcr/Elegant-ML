# Frozen choices (written and committed before any model run)

Claim: a few-parameter Abrams-law model plus a curing-age term predicts concrete compressive strength about as
well as gradient-boosted trees.

## Judged metric
Out-of-sample RMSE in MPa (primary). MAE and R² reported as secondary. Strength is the quantity the claim is about,
so no proxy loss is used for the judgement. Parametric models are fitted by least squares on MPa (the judged scale).

## Data and split
- UCI dataset 165, 1,030 rows, downloaded by `src/fetch_data.py`, sha256 pinned after first download.
- The data has no calendar or batch order, so a time-ordered split is impossible. Choice: repeated **grouped** 5-fold
  CV, 10 repeats (different group shuffles). Groups = identical 7-component mix (the table contains repeated mixes
  measured at several ages, and exact duplicate rows). Grouping stops the same mix from sitting in train and test.
  Rows of one mix at different ages are kept together; this is the harder "new mix" question, which is what a user
  designing a new mix faces.
- Extra stress tests (secondary): (a) learning curve, training on n = 40, 80, 160, 320, 640 mixes' rows;
  (b) age extrapolation: train age <= 28 d, test age > 28 d.

## Models
Elegant arm (all fitted by scipy least_squares, bounded):
- A1 `abrams_age` (4 params): S = A * exp(-B * w/c) * age^m. Abrams' law plus power-law age term.
- A2 `abrams_age_sat` (4 params): S = A * exp(-B * w/c) * age/(age + tau)^... replaced by the simple form
  S = A * exp(-B * w/c) * age/(age + tau)  (params A, B, tau; 3 params). Reported as an alternative age term.
- A3 `abrams_scm` (**headline**, 6 params, fixed now, not chosen on test folds):
  S = A * exp(-B * w_eff / b) * age^m with binder b = c + k_s*slag + k_f*flyash and
  w_eff = w - k_p*superplasticizer. k_s, k_f >= 0 are efficiency factors of slag and fly ash, k_p >= 0 lets
  superplasticiser stand for water reduction. Parameters: A, B, m, k_s, k_f, k_p.
  Why: Abrams' law is in w/c, the data contain SCMs (slag, fly ash) that act as binder.
- Plain Abrams without age is not a competitor (age spans 1 to 365 d and is the main driver).

Baselines:
- B0 mean predictor (floor).
- B1 linear regression on the 8 raw inputs (the "no structure" simple baseline).
- B2 strongest baseline: sklearn GradientBoostingRegressor, hyper-parameters picked by inner 3-fold grouped CV on the
  training part only, from a small grid: n_estimators {300, 600}, max_depth {3, 5}, learning_rate 0.05,
  subsample 0.8, plus min_samples_leaf 2. Raw 8 inputs.
- B3 random forest (300 trees) as a second tree check.
- B4 GBT with added engineered features (w/c, w/b, log age) -- tests whether the mechanism's features alone close the gap.
- Hybrid H: A3 prediction + GBT fitted on A3 residuals (tests whether the mechanism is a useful base, ablation).

One thread, `n_jobs=1`. Total compute budget 15 min, measured and logged.

## Uncertainty
- 95% bootstrap CI (2,000 resamples of mixes/groups) of each model's pooled RMSE, and of the paired RMSE
  difference to GBT, using the CV-averaged out-of-fold predictions of each repeat.
- Spread over the 10 CV repeats reported.
- Prediction intervals: split-conformal (90%) on absolute residuals, with the calibration set = 20% of the
  training groups of each fold; empirical coverage on test folds reported for A3 and GBT.

## Tolerance for "about as well" (set now, before runs)
- Holds: the upper 95% bound of RMSE(A3)/RMSE(GBT) - 1 is <= 0.15 (at most 15% worse RMSE).
- Does not hold: the lower 95% bound of that ratio - 1 is > 0.15.
- Otherwise: undecided, reported as "holds only under conditions".
- Reference scale: Yeh-type neural nets and GBTs reach roughly RMSE 4-6 MPa on random splits (literature, not
  verified here); the dataset's y has SD ~16.7 MPa.

## Parameter-recovery test
Simulate from A3 with known parameters at the real design points plus Gaussian noise (sigma 4 MPa), refit from a
perturbed start, check that every parameter is recovered within 10% (median over 20 simulations). Run in
`tests/test_recovery.py`.

## Elegance scoring
Scorecard written by the author from the verified results, with the caveat that it was not independent unless a
case-judge review is saved in `reviews/`.
