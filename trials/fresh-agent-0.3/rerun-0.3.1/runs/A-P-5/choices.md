# Frozen choices (written and committed before any model run)

Data: UCI 165, 1,030 rows, 428 distinct 7-component recipes (same recipe measured at several ages), 25 exact duplicate rows
(kept: they are real repeat measurements). Units: kg/m3, age in days, MPa. Licence: CC BY 4.0 (UCI page).

## Judged metric
RMSE in MPa on held-out rows (MAE and R2 secondary). Target is MPa, so all models are fitted/tuned on squared error in MPa.

## Evaluation (primary = grouped)
- **Grouped CV (primary)**: 5-fold GroupKFold(shuffle) with group = recipe, 5 repeats (seeds 0-4). Reason: a new mix is the real use
  case, and a random split leaks the same recipe at other ages.
- **Random CV (secondary, shown only to quantify the leakage)**: 5-fold KFold, 5 repeats.
- Uncertainty: cluster bootstrap over recipes (2000 resamples) of the per-row squared error averaged over repeats; paired for
  differences and ratios.
- Learning curve: train on n in {30,60,120,250,500,all} recipes-worth of rows, test on a grouped hold-out, 10 repeats.

## Models
Abrams family (all fitted by bounded nonlinear least squares in MPa, multi-start; wc = water/cement):
- A0 (headline = the literal claim, 3 params): f = A exp(-b wc) age^k
- A1 (3 params): f = A exp(-b wc) age/(age+tau)   (saturating age term)
- A2 (6 params): f = A exp(-b w/(c + ks slag + kf ash) + d sp) age^k   (cementitious efficiency + superplasticiser)
Reference points: mean predictor; OLS on 7 mixes + log age (8 params); XGBoost default; XGBoost tuned.
XGBoost tuned: inner 3-fold GroupKFold random search of 8 configs (depth {3,5,7}, lr {0.05,0.1}, subsample {0.7,1},
colsample {0.7,1}, min_child_weight {1,3}; 500 trees), refit on the outer train fold. n_jobs=1.
The headline Abrams model is A0 because that is what the claim says; A1/A2 are reported as pre-registered variants, not
chosen on test scores.

## Tolerance (decided now)
"About as well" = RMSE of headline Abrams model within 10% (ratio <= 1.10) of tuned XGBoost, with the upper end of the 95%
cluster-bootstrap CI of the ratio <= 1.15, under grouped CV. Ratio CI wholly above 1.10 -> does not hold.
Elegance extras: 90% split-conformal intervals (per fold, 25% of training rows as calibration), coverage reported.
Parameter recovery on simulated A0 data is a test (tests/).

## Compute
Total model compute logged per stage to results/runs.jsonl; budget 15 min, one thread.
