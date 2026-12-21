# PLAN (written before any model fit; do not edit — later choices go in "Post hoc" in README)

Data: UCI 165, CC BY 4.0, 1,030 rows (screened, see results/screening.json: no missing values, 25 exact duplicate
rows, 34 rows whose 8 features duplicate an earlier row). Target: strength (MPa).

## Claim under test
"A few-parameter Abrams-law model (exp. decay in w/c) plus a curing-age term predicts strength about as well as
gradient-boosted trees."

## Models
- M0 trivial: training-mean predictor.
- M1 **Abrams-age (the claim model, primary)**: S = A * exp(-B * w/c) * age^n, where w/c = water/cement (kg/m3
  ratio as in the data). 3 parameters (A, B, n). Fit by least squares on MPa scale (scipy least_squares, 10 random
  starts, best kept).
- M2 Abrams-sat (secondary, same class, 3 params): S = A * exp(-B * w/c) * log(1 + age/tau).
- M3 Abrams-binder (secondary, generous extension, 4 params, NOT the claim): with b = cement+slag+flyash,
  S = A * exp(-B*w/b + g*sp/b) * age^n.
- M4 linear regression on [cement, slag, flyash, water, sp, coarse, fine, log(age)] (strong-ish simple baseline).
- M5 random forest (tuned), M6 gradient boosting `GradientBoostingRegressor` (tuned; the claim's comparator).
  Tuning: random search, 12 configs per model, drawn with the same seed, scored by 3-fold inner CV RMSE on the
  training part of each outer fold (nested; test fold never used). M1-M4 have no hyperparameters; M1's "budget" is
  10 random starts. Grids: GBR n_estimators{200,400}, lr{0.03,0.06,0.1}, max_depth{2..5}, subsample{0.7,1.0},
  min_samples_leaf{1,3,5}; RF n_estimators 300, max_features{0.33,0.5,0.8,1.0}, min_samples_leaf{1,2,3,5}, max_depth{None,10,20}.

## Metric and split
Primary metric: RMSE in MPa (MPa is the engineering quantity; large errors matter). Secondary: MAE, R2.
Split: 5-fold CV repeated 5 times (seeds 0-4). Folds are GroupKFold over groups of identical-feature rows
(leakage guard against duplicates; groups shuffled per repeat). All preprocessing is fit inside the train fold
(there is none beyond the functional forms).

## Claims and decisions
C1 (decisive): Abrams-age M1 is "about as good as" GBR M6. Operationalised as RMSE ratio M1/M6 <= 1.10, i.e.
equivalence margin of 10%. Holds iff the upper end of the 95% interval of the ratio is <= 1.10. Does not hold iff the
lower end is > 1.10. Otherwise undecided.
C2: M1 clearly beats the trivial baseline M0 (lower end of the 95% interval of RMSE(M0)-RMSE(M1) > 0). (Sanity; can
fail only if the model is useless.)
C3: parameter stability: coefficient of variation of A, B, n across the 25 outer fits < 10% for B and n (reported, no
pass/fail on verdict).
C4: uncertainty: split-conformal 90% intervals (20% of the training fold held as calibration set, absolute-residual
quantile) have held-out coverage within 90% +/- 3 points for M1 and M6 (reported for the UNC criterion).
Also reported (not decisive): same comparison for M2, M3, M4, M5; RMSE by age band (<=7d, 28d, >28d).

Interval: out-of-fold squared errors are averaged over the 5 repeats per row; rows are bootstrapped in groups
(2,000 resamples, seed 123) to give percentile 95% intervals for RMSE of each model and for RMSE differences and
ratios. Each interval is checked to contain its point estimate. The interval reflects the finite test set, not the
variation in training fold; the per-fold spread (25 folds) is reported alongside.

## Choices that could change the verdict, and expectations
- Metric: RMSE vs MAE vs R2. Expect M1 RMSE ~ 9-11 MPa vs GBR ~ 4-5 MPa (ratio ~2); no metric flips this.
- Margin (10%): even 50% margin should fail. Expected ratio 2 => "does not hold".
- Baseline tuning: untuned GBR would still be around 5 MPa; verdict robust. Weak-baseline concern is why M5/M6 are tuned.
- Age term: power vs log-saturating (M2) and richer binder form (M3) are tested; I expect M3 helps (~7-8 MPa) but
  stays well above GBR, because slag/fly ash/age interactions are not captured.
- Split: random CV rather than mix-family held out; group-aware for duplicates. Expect optimistic for GBR, so a
  held-out-mix split would only widen the gap or leave it unchanged.
- Scorer: RMSE is on strength in MPa not log strength.

## Seeds / compute
Seeds 0-4 for splits, 0 for model random_state, 123 for bootstrap. n_jobs=1. Total compute target < 10 min.

## Verdict rule
Reproduced if C1 holds; partly reproduced if C1 undecided or only M3 (extension) meets the margin; not reproduced
if C1 fails. Elegance scored on 7 criteria per the lead's rules; BASE=0 => "simplification".
