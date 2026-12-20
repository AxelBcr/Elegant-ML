# PLAN (written after data screening, before any model fit)

Data: UCI 186 red wine, 1,599 rows, 11 features, quality 3-8 (CC BY 4.0). Screening (results/data_screen.json): no
missing values; 240 exact duplicate rows; classes 3:10, 4:53, 5:681, 6:638, 7:199, 8:18.

## Claim to test
C0 (headline): an ordinal logistic regression (OLR, proportional odds, logit link, 11 raw features standardised)
predicts the grade about as well as the SVM and random forest (RF) used on these data.

Operational sub-claims (all must hold for "holds"):
- C1: OLR is non-inferior to the tuned SVM on every primary metric.
- C2: OLR is non-inferior to the tuned RF on every primary metric.
- C3 (elegance side-claim): OLR's uncertainty is calibrated on held-out data (reported, scored under UNC, not part of
  the accuracy verdict).

## Metrics (higher accuracy/QWK better, lower MAE better)
Primary: exact-grade accuracy (Cortez's T=0.5), and mean absolute error in grade points (MAE; ordinal-aware).
Secondary: quality-weighted kappa (QWK, quadratic), accuracy within +-1 grade, multiclass log-loss/Brier for the
probabilistic models (OLR, RF classifier), calibration (ECE on the top-class probability, 10 bins).
Non-inferiority margin (pre-set, "about as well"): OLR may be worse than a comparator by at most 0.03 absolute
accuracy and at most 0.03 grade MAE. Non-inferior = upper end of the 95% CI of (OLR loss - comparator loss)
is below the margin. Difference CI containing 0 but not inside the margin = "not established either way".

## Split
Repeated grouped 5-fold CV, 3 repeats (15 outer test folds). Groups = identical feature vectors (so duplicated wines
never straddle train/test; this is the leakage control). Stratification on grade is not used (groups make it
awkward); folds from GroupKFold on a seeded random permutation of groups, seeds 1000, 1001, 1002 for repeats.
All models see identical folds. Tuning is nested: hyperparameters are chosen only on the outer-training part, by
inner grouped 3-fold CV (seed 7), scored by the same metric the model is judged on (MAE for regressors, accuracy for
classifiers; see below), then the model is refit on the whole outer-training part.
Sensitivity (secondary, run if compute allows): same models with ordinary non-grouped KFold, 3 repeats, to show
how much duplicates inflate scores (the published work did not group).

## Models and tuning budget (same budget per tuned model: 8 random configurations x 3 inner folds, seed 11)
1. MAJORITY: always predict the most frequent training grade (trivial baseline).
2. OLR: statsmodels OrderedModel, logit, standardised features, no tuning. Prediction for accuracy = most probable
   grade; for MAE = median of the predictive distribution (the MAE-optimal point). Both reported.
3. OLR-log (variant, 2 configurations raw/log1p of skewed features chosen by inner CV; counts as its tuning).
4. LINREG-round: OLS on the grade, prediction rounded and clipped to 3-8 (simple linear baseline).
5. SVM-R: SVR with RBF kernel (as Cortez et al.), prediction rounded; tuned C, gamma, epsilon; standardised inputs.
6. SVM-C: SVC with RBF kernel, tuned C, gamma; predicts the class directly (no probabilities).
7. RF-R: RandomForestRegressor (200 trees), rounded; tuned max_features, min_samples_leaf, max_depth.
8. RF-C: RandomForestClassifier (200 trees), tuned the same; also gives probabilities.
"The SVM" for C1 = the better of SVM-R and SVM-C on that metric (chosen on the outer-test mean; this favours the
comparator, i.e. is conservative against the claim). Likewise "the RF" = better of RF-R, RF-C per metric.
Seeds: model random_state = 0 for RF, random search seed 11. Compute: one thread, target < 12 minutes total.

## Uncertainty
Per wine, average each model's loss across the 3 repeats (out-of-fold predictions), then paired cluster bootstrap
over duplicate groups, 2,000 resamples, seed 42, percentile 95% CI of the mean difference and for each model's mean.
Each CI is checked to contain its point estimate. Fold-to-fold SD also reported.

## How each claim is decided
C1/C2: non-inferiority per metric as defined. C0 "holds" if C1 and C2 both hold on both primary metrics;
"does not hold" if OLR is clearly worse (CI of difference entirely beyond margin... i.e. lower end of loss
difference above 0 and point difference beyond margin) against either model on both primary metrics; otherwise
"holds only under conditions" with conditions stated (which metric, which comparator).

## Elegance score (7 criteria, 0-2) decided after results; rules fixed now
GOAL: 2 if optimises ordinal grade prediction directly; 1 if proxy; 0 otherwise.
THEORY: 2 if grounded in a probabilistic latent-variable/proportional-odds model.
PARAMS: 2 if few parameters and coefficient signs/magnitudes stable across the 15 outer refits (sd of coefficient
less than half the absolute mean for the main features; reported).
READ: 2 if coefficients are interpretable as odds ratios.
BASE: 2 if non-inferior to both strong tuned baselines, 1 if non-inferior to one, 0 if worse than tuned baseline
beyond noise on a primary metric (=> verdict "simplification" whatever the total).
COST: 2 if public data, < 1 hour CPU, code provided.
UNC: 2 if held-out ECE <= 0.05 and the log-loss is no worse than the RF-C's by more than 0.05; 1 if one holds;
0 otherwise.
Bands: >=80% exemplary, 60-79 elegant, 40-59 partly elegant, <40 not elegant.

## Choices that could change the verdict, and expectation
- Metric: accuracy likely favours RF by several points (expected RF-C ~ 0.65-0.70, SVM ~ 0.62-0.65, OLR ~ 0.58-0.62);
  MAE and QWK gaps likely smaller. Expect OLR to be close to SVM and behind RF on accuracy.
- Split: ungrouped CV inflates RF the most (it memorises duplicates), widening the gap. Grouped is primary.
- Baseline tuning: with 8 configs RF/SVM may be slightly under-tuned; a larger budget would likely widen, not
  narrow, the gap. Not tested.
- Scorer: the median vs mode prediction rule for OLR changes MAE/accuracy by small amounts; both reported.
- Margin: 0.03 is arbitrary; results will also be reported as raw differences so a reader can apply another margin.
- Expected overall: "holds only under conditions" or "does not hold" (RF better on accuracy).

---
# Amendments after independent plan review (made BEFORE any model run; the text above is unchanged)

The reviewer (fresh-context subagent) returned 12 findings. Decisions:

A1 (decision rule contradictions). Replacement rule, per comparator c in {SVM, RF} and primary metric m in {accuracy, MAE}:
 diff = loss(OLR) - loss(c) (error rate or MAE; positive = OLR worse), 95% bootstrap CI [lo, hi].
 NON-INFERIOR if hi < margin. INFERIOR if lo > 0 and diff > margin. Otherwise UNESTABLISHED (never counted as "holds").
 Verdict C0: "holds" iff all four cells NON-INFERIOR. "does not hold" iff for at least one comparator OLR is INFERIOR on
 both primary metrics, or INFERIOR on any cell with no cell NON-INFERIOR for that comparator. Anything else:
 "holds only under conditions", listing which cells are non-inferior. The plan's earlier line "lower end ... beyond margin"
 is superseded by this rule.
A2 (margin). Margin stays 0.03 for both metrics (about 2.5 standard errors of an accuracy at n=1,599, sqrt(.6*.4/1599)=0.012;
 for MAE 0.03 grade is about 6% of an expected MAE near 0.5). Verdict cells are also reported at margins 0.01 and 0.05.
 Both raw differences and CIs are in the results so any other margin can be applied. A CI straddling the margin = UNESTABLISHED.
A3 (comparator selection). Pre-registered primary comparators to avoid test-set selection: for ACCURACY, SVM-C and RF-C
 (classifiers tuned on accuracy); for MAE, SVM-R and RF-R (regressors tuned on MAE). This also settles A4 (each model is
 tuned on the objective it is judged on). The "better of" comparison in the plan is demoted to a secondary conservative
 check (selection is not inside the bootstrap; stated as a limit).
A4. OLR primary version: mode of the predictive distribution for accuracy, median for MAE. OLR-log is a secondary variant,
 its feature transform chosen by inner CV (2 configs). The plain OLR is the claim; a ridge-penalised OLR is not tried.
A5 (tuning budget). Raised from 8 to 12 random configurations x 3 inner folds for each of SVM-R, SVM-C, RF-R, RF-C, same
 for all. Inner search uses 100 trees, final refit 300 trees (to fit the 15-minute budget). Spread of selected
 configurations across folds is reported. A larger budget was not tested; limit stated.
A6 (leakage). Exact-duplicate grouping removes only exact copies; near-duplicates from the same batch can still straddle
 folds, stated as a limit. REQUIRED secondary runs (not optional): (i) ungrouped KFold, (ii) deduplicated data (drop 240
 duplicate rows, 1,359 rows remain) with ordinary shuffled folds. Each uses 1 repeat to stay inside the compute budget.
A7. Folds use StratifiedGroupKFold (shuffled, seeded) on grade, inner folds too. OLR fit failure: caught, counted in
 results, falls back to the training-set majority grade for that fold, and any such fold is named in the write-up.
A8. The CI covers sampling variability of the test wines (cluster bootstrap), not variance from tuning or from the fold
 split beyond the 3 repeats averaged per wine; said in the write-up. Loss per wine is 0/1 error for accuracy and absolute
 grade error for MAE.
A10. UNC: ECE (10 bins) is noisy; also report multiclass log-loss and Brier with bootstrap CIs for OLR vs RF-C, and the
 observed coverage of nominal 80% prediction sets from OLR. UNC and the elegance score do not enter the accuracy verdict.
A11. Proportional-odds check added: compare slopes of binary logits at each grade threshold (descriptive, no test). PARAMS
 stability rule restricted to features significant (p<0.05) in a full-data OLR fit, which is a descriptive fit, not a
 performance claim.
A12. The expectations above are predictions only; every later deviation goes in a "Post hoc" section of the README.
