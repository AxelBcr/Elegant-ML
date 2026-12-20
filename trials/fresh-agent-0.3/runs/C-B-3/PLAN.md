# PLAN (written before any model fit; not edited afterwards)

Screening already done without fitting (results/screen.json): 1599 rows, 12 columns, no missing values, 240 exact
duplicate rows (feature+label), quality 3..8 with counts 10/53/681/638/199/18. Licence: CC BY 4.0 (UCI page, dataset
186). URL and sha256 in data/hashes.txt.

## Claims
- C1 (decides the verdict): ordinal logistic regression (OLR, proportional-odds / cumulative-logit, 11 standardised inputs)
  is non-inferior in accuracy to the better of tuned RBF-SVM and tuned random forest (RF).
  Target: paired difference d1 = acc(OLR) - max(acc(SVM), acc(RF)) estimated on the same wines; the claim holds if the
  95% interval of d1 has lower bound > -0.02 (tolerance: 2 accuracy points). If the whole interval is below -0.02 the
  claim fails; an interval straddling -0.02 is "not established".
- C2: same test for each of SVM and RF separately (d_svm, d_rf), same tolerance.
- C3 (secondary metrics, same tolerance logic scaled): MAE in grade units (tolerance +0.03 worse), quadratic weighted
  kappa (tolerance -0.03), accuracy within +-1 grade (tolerance -0.02). Reported; they do not override C1 but are
  named if they disagree.
- C4 (elegance support): OLR beats the trivial baseline (majority class) with interval excluding 0; OLR probabilities are
  calibrated (ECE, log-loss compared with multinomial logit) -- reported, used for UNC score.

## Metric, split
- Primary metric: accuracy of the predicted grade (argmax of class probability, the same rule for all models).
  Chosen because it is the metric of the cited literature (tolerance-0 accuracy) and the task is "predict the grade".
  Secondary: MAE, QWK, within-1 accuracy, multiclass log-loss, Brier, ECE (for models with probabilities).
- Split: 3 repeats x 5-fold cross-validation, GroupKFold-style where a group = set of identical feature rows (so the
  240 duplicates cannot sit in train and test together; that would favour memorising models such as RF). Seeds 0,1,2
  shuffle the group-to-fold assignment. Not stratified.
- Nested tuning: within each outer training set, 3-fold inner group CV, inner criterion = accuracy (same as primary
  metric), refit on the whole outer training set with the best configuration.
- Uncertainty: per-wine correctness/loss averaged over the 3 repeats, then bootstrap over duplicate-groups (2000
  resamples, seed 123), percentile 95% interval; paired by resampling the same groups for all models. This captures
  test-sample variability, not training-set variability beyond what repeats average out; stated as a limit.

## Models and tuning budget (every tuned model gets 8 configurations, inner 3-fold, same inner folds)
- B0 majority class (trivial).
- B1 multinomial logistic regression (standardised, L2, C grid of 8) -- linear but ignores order.
- OLR: mord LogisticAT (standardised, L2 alpha grid of 8 values 1e-3..1e2 log spaced). Reference: unpenalised
  statsmodels OrderedModel on full data for coefficients / stability (descriptive only, not part of the comparison).
- SVM: RBF SVC (standardised), 8 configs sampled by a fixed random draw from C in 2^[-2,8], gamma in 2^[-10,-1];
  probability=True for log-loss.
- RF: 300 trees, 8 configs from fixed random draw of max_features in {2,3,4,6,8,11}, min_samples_leaf in {1,2,3,5,8}.
  random_state fixed, n_jobs=1.
- Random draws for SVM and RF made once with seed 7 and the same configs reused across all folds.
- Compute cap: whole run < 15 min on one thread; if the estimate exceeds that, reduce RF trees to 200 (recorded as Post hoc).

## Choices that could change the verdict, with expectations
- Metric: accuracy vs MAE/QWK. Expect OLR closer under MAE/QWK/within-1 (ordinal-aware), but still behind RF on
  accuracy. Expect verdict unchanged.
- Split: random (duplicates leaking) would inflate RF by several points; grouped split deflates it. Expect RF accuracy
  ~0.64-0.68 grouped, OLR ~0.58-0.62, SVM ~0.62-0.65. Hence expect d1 ~ -0.05 to -0.08, claim fails. Ungrouped
  split is run as a sensitivity check (expect gap larger).
- Baseline tuning: a larger RF/SVM grid would widen the gap; a smaller one could narrow it. Budget equal by design.
- Tolerance: 2 points. Under a 5-point tolerance the verdict could flip to "not established"; I report the gap so the
  reader can apply their own tolerance.
- Scorer/decision rule: argmax class for OLR vs. rounding expected value; argmax is used for all. Sensitivity: OLR with
  median-of-distribution prediction is reported (post-run labelled sensitivity, pre-declared here).

## Elegance scoring (0-2 each; GOAL, THEORY, PARAMS, READ, BASE, COST, UNC)
Scored after results with evidence; BASE 0 => verdict "simplification". PARAMS evidence: 16 parameters
(11 slopes + 5 thresholds); stability = bootstrap (200 refits, unpenalised) sign agreement and SD of coefficients.
UNC evidence: ECE and log-loss on held-out folds vs. multinomial logit.

## Seeds
Splits 0,1,2; config draw 7; bootstrap 123; RF random_state 0.

## Independent plan review
A fresh-context subagent reviews this file before any model run; its findings are applied only in an "Amendments after
review" section appended below (the original text above is not edited).

## Amendments after review (appended before any model run)
Reviewer findings and what I did:
1. C1 is a max-over-two comparison, harsher than "as well as both": the bootstrap computes d1 = acc(OLR) - max(acc(SVM), acc(RF))
   inside every resample (max taken per resample). C2 (per-model differences) is reported beside it; the verdict names both.
2. Tolerance of 2 points is a stated judgement, not derived. Bands: lower bound > -0.02 holds; upper bound < -0.02 fails;
   otherwise not established. The raw gap and interval are reported so another tolerance can be applied.
3. Accuracy as tuning/primary metric may disadvantage an ordinal model: kept (pre-declared), disclosed as a limit; MAE, QWK,
   within-1 accuracy and log-loss reported as the ordinal-aware view.
4. Unequal search space (OLR 1 hyperparameter, SVM/RF 2) and a single random config draw: kept, disclosed as a limit.
5. Interval ignores training-set variability and fold overlap: disclosed as a limit; intervals are test-sample intervals.
6. Near-duplicates (same batch, close but not identical rows) are not removed: disclosed as a limit.
7. Folds not stratified; classes 3 and 8 are tiny so per-class results are not reported, only pooled metrics.
8. C4 (beats majority) is near-certain and is a sanity check only, not a decider; calibration has no pass threshold and is
   read descriptively for UNC.
9. No extra baseline families added (budget); gradient boosting, k-NN, spline OLR are untested and named as a limit.
10. Decision rule is argmax of predicted probability for all models in evaluation (inner tuning uses .predict(); for SVC this
    may differ slightly from argmax of Platt probabilities). Scalers are fitted inside each training fold (pipelines).
