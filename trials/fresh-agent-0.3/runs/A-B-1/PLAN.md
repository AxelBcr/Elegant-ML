# PLAN (written before any model fit; not edited afterwards — later choices go under "Post hoc" at the end)

## Data and screening (already done, no model fit)
UCI 165, CC BY 4.0, 1030 rows x 8 inputs + strength. No missing values. 25 exact duplicate rows, 38 rows whose
8 inputs repeat an earlier row (some with different strengths). Leakage risk: duplicates and the same mix measured at
several ages landing in train and test. Handling: grouped splits (below).

## Models
- M0 trivial: training-mean strength.
- M1 Abrams+age ("the claim"): S = A * exp(-B * W/C) * (age/28)^k. 3 parameters, nonlinear least squares in MPa
  (scipy least_squares, fixed start A=60,B=1,k=0.2, bounds A>0,B>=0,0<=k<=1). No tuning (form fixed in advance).
- M1b Abrams+SCM (secondary, 5 parameters): same but C replaced by C + e_s*Slag + e_f*FlyAsh, e_s,e_f in [0,1.5],
  fixed start 0.5. Reported but the claim is judged on M1 (the "few-parameter Abrams + age" model named in the claim);
  M1b is a generous reading and is reported as sensitivity.
- M2 ridge on engineered features (the 7 components, log age, W/C, all standardised), alpha tuned.
- M3 random forest (150 trees), tuned.
- M4 gradient-boosted trees (sklearn GradientBoostingRegressor), tuned. M4 is the strong baseline named in the claim.
Tuning budget: M2, M3, M4 each get the same budget: 8 random configurations (M2: 8 alphas log-spaced), selected by
3-fold inner CV (grouped the same way as the outer split) on the training part only, then refit. M1/M0 have no tuning.
Grids: GBT n_estimators {100..600}, learning_rate {0.03..0.2}, max_depth {2..5}, subsample {0.6..1}, min_samples_leaf {1,3,5};
RF max_features {0.4..1.0}, min_samples_leaf {1,2,4}, max_depth {None,10,20}.

## Metric, splits, seeds
Metric: RMSE in MPa (primary), MAE and R2 secondary. All out-of-fold predictions.
- Split P (primary, the usual benchmark protocol): repeated 5-fold, 3 repeats (seeds 0,1,2), rows with identical 8
  inputs kept in the same fold (GroupKFold-style on a shuffled group order).
- Split Q (stress, "new mix"): same but groups = the 7 mix components (all ages of a mix in one fold). Tests whether
  the model generalises to mixes it has not seen.
Compute cap: whole run < 15 min on one thread; elapsed time is logged.

## Claims and decisions
C1 (accuracy parity): RMSE(M1) is within 10 percent of RMSE(M4), i.e. RMSE(M1)/RMSE(M4) <= 1.10, decided by the upper end of a 95%
   group-bootstrap interval of the ratio (over groups; per-row squared error averaged over repeats): C1 holds if upper
   end <= 1.10; fails if lower end > 1.10; otherwise undecided. 10 percent is my tolerance for "about as well".
C2 (not worse than other simple things): M1 beats the trivial M0 and the tuned ridge M2? (descriptive; reported with the same interval).
C3 (few parameters, stable): across the 15 outer training fits of split P, the coefficient of variation of each of A, B, k is < 10 percent.
C4 (uncertainty): 90 percent split-conformal intervals (75/25 split of each training part, same groups) reach
   held-out coverage within 85-95 percent for M1 and M4; reported for both.
Overall verdict: claim "holds" only if C1 holds under both P and Q; "holds only under conditions" if C1 holds under exactly one;
"does not hold" if C1 fails under both. Elegance score per the seven-criterion rubric after the independent judge.

## Choices that could change the verdict (with my expectation)
- Split: P vs Q. Expect Abrams-type model to lose less (relative) under Q because trees memorise mix-specific effects, but still lose.
- Metric: RMSE vs MAE vs R2; RMSE penalises Abrams's large misses on high-strength and early-age rows. Expect same ranking.
- Baseline tuning: with 8 configs GBT is mildly tuned; a larger budget would only help GBT, so a loss of M1 is robust, a win would not be.
- Tolerance 10 percent: expect the gap to be far outside any reasonable tolerance (my expectation: M1 RMSE ~ 2x or more the GBT RMSE).
- Form of the age term and SCM treatment (M1 vs M1b): M1b may narrow the gap but I expect it still to be outside 10 percent.
- Scorer: scoring in MPa vs log-MPa not examined.
