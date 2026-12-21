# PLAN (written before any model run; not edited afterwards — later choices go under "Post hoc" at the end)

## Data (screened with no model fit, see results/data_screen.json)
UCI 165, CC BY 4.0, 1030 rows x 8 features + target (MPa), no missing values, 25 exact duplicate rows,
**only 427 distinct recipes** (7 mix components identical, age differs). Same recipe at several ages is the main leakage risk.
Duplicates are kept (they are separate specimens); leakage is handled by grouping, not by deleting rows.

## Claim under test
"A few-parameter Abrams-law model with a curing-age term predicts strength about as well as gradient-boosted trees."

## Metric and split
- Metric: RMSE in MPa (primary), MAE and R2 (secondary). Lower RMSE is better.
- **Primary split**: repeated grouped 5-fold CV, 3 repeats, groups = recipe (the 7 component values), group order reshuffled per
  repeat (seeds 0,1,2). Question answered: strength of a *new mix design*. Every recipe is in one test fold per repeat.
- Secondary split: plain random 5-fold, 1 repeat (seed 0). This is leaky (same recipe at other ages in train) and is reported only
  to show how much the split matters. Same tuning budget on it.
- Out-of-fold predictions of each repeat are averaged per row for the interval (below).

## Models
Elegant family (parameters fit by non-linear least squares in MPa on the training fold; no tuning knobs):
- E1 (primary): `s = A * exp(-B * W/C) * age^g`  (A,B,g: 3 parameters; W/C = Water/Cement)
- E2 (primary): `s = A * exp(-B * W/C) * age/(age+tau)`  (A,B,tau: 3 parameters)
- E3 (secondary, exploratory): E2 with Cement replaced by binder `C + kS*Slag + kF*FlyAsh`, kS,kF in [0,2] (5 parameters).
  Superplasticizer and aggregates are never used by E1-E3.
Baselines (same tuning budget: 20 random configurations, inner 3-fold *grouped* CV on the training fold only, then refit):
- Trivial: training-fold mean.
- Ridge-engineered: 7 components, log(age), W/C, (W/C)*log(age); alpha from 20 log-spaced values.
- Strong: LightGBM (n_jobs=1) on the 8 raw features; 20 random configs over n_estimators 100-400, learning_rate 0.02-0.2 (log),
  num_leaves 4-31, min_child_samples 5-30, subsample 0.6-1, colsample_bytree 0.6-1, reg_lambda 0-10. Seed 0.
Primary strong baseline = LightGBM. E1/E2 have no tuning budget because they have no hyper-parameters; this is stated as a asymmetry
that favours neither side unfairly (the GBT gets more freedom; the claim is about that very trade).

## Claims, targets, decision rules (all on primary split unless said)
- C1 (decides verdict): "about as well" = RMSE ratio E_best/LightGBM with 95% group-bootstrap upper bound <= 1.10
  (tolerance 10% relative; this is a choice and could change the verdict, see below). Holds if the upper bound <= 1.10,
  fails if the lower bound > 1.10, otherwise undecided. E_best = whichever of E1, E2 has lower mean RMSE (both reported).
- C2 (sanity): E1 and E2 beat the trivial mean: 95% interval of RMSE difference excludes 0.
- C3 (28-day subset, where Abrams' law was formulated): same ratio rule as C1 on rows with age = 28 (OOF predictions of the same fits).
- C4 (secondary, does not decide): E3 vs LightGBM, same rule as C1. If C1 fails and C4 holds, verdict becomes
  "holds only under conditions" (binder-adjusted w/c with SCM efficiency factors).
- C5 (parameter stability): coefficient of variation of A, B, and the age parameter across the 15 grouped-fold refits; report only.
- C6 (uncertainty): 90% prediction interval = +-q90 of |inner grouped-CV out-of-fold residual| on the training fold (same recipe
  for E1, E2, LightGBM); check empirical coverage on test folds. Target 0.90; "calibrated" if the coverage is within 0.85-0.95.
- Interval method: cluster (recipe) bootstrap, 2000 resamples, seed 123, of row-level squared errors (averaged over repeats);
  interval = percentile 2.5-97.5. The point estimate must lie inside; this is checked and written to results.

## Choices that could change the verdict, and expectations
- Tolerance (10%): at 25% I still expect failure; the elegant models omit slag, fly ash, superplasticizer, which matter in this data.
  Expected RMSE: E1/E2 ~ 10-12 MPa, ridge ~ 7-8, LightGBM ~ 5-6. Ratio ~ 2. Expected: C1 fails under any sensible tolerance.
- Split: random split gives LightGBM a bigger advantage (recipe leakage helps trees, not the 3-parameter law), so the gap widens.
- Metric: RMSE punishes large errors; MAE or R2 would give the same ordering, I expect.
- Baseline tuning: a mean-tuned GBT with 20 configs; more tuning would only widen the gap. Weak tuning is not the explanation of a win by GBT.
- Scorer/fit: fitting in MPa vs log space may move E1 RMSE by a little; not expected to change the verdict.
- E3 may close part of the gap (expected RMSE ~ 8-9), but not within 10%.

## Seeds, compute
Fold seeds 0,1,2 (grouped), 0 (random); LightGBM seed 0; random-search seed = 1000 + outer fold index; bootstrap seed 123.
Total compute logged in results/run_log.json; budget 15 min, one thread.

## Elegance scoring
Seven criteria 0-2 each, scored after results with evidence from results files; BASE 0 forces verdict "simplification".
A separate judge subagent re-scores after the results.

## Post hoc: amendments from the independent plan review (made before any model run; appended, nothing above edited)
Reviewer findings and what was done:
1. Ratio undefined / tolerance arbitrary / undecided zone unmapped -> Ratio = pooled RMSE of model over pooled RMSE of LightGBM, where
   squared errors are first averaged over repeats per row. The ratio and its 95% interval are reported against tolerances 5%, 10%, 25%;
   10% stays the headline. Undecided (interval straddles 1.10) -> verdict "not established", not "holds".
2. Comparison lopsided (2 inputs vs 8) -> add control `lgbm_wca`: LightGBM on Cement, Water, Age only, same 20-config budget. It separates
   "model family" from "number of inputs". Reported as C7 (E_best vs lgbm_wca, same rule) and does not replace C1.
3. E_best selected on test scores -> both E1 and E2 are reported and the claim is judged on both; "holds" needs both to pass.
   Fit details: start values and bounds are in src/run_cv.py; non-converged fits are counted in results/fold_params.csv.
4. Uncertainty caveats accepted: the bootstrap treats recipes as exchangeable and repeats are averaged; the q90 interval is symmetric and
   homoscedastic; inner-CV residuals come from models trained on a smaller set. These go into the Limits section. Coverage is also reported by age bin.
   Coverage in 0.85-0.95 is a weak check and is described that way.
5. C2 cannot realistically fail; kept as a sanity check only.
6. Add RMSE by age bin (<=7, 14-28, >=56) and MAE/R2 for every model as pre-registered secondary outputs. Study identity leak (recipes from
   few source studies) cannot be checked with this data; stated as a limit: grouped CV is still optimistic for trees.
