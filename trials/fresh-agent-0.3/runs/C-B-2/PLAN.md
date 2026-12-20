# PLAN (written before any model run)

Question: does an ordinal logistic regression (OLR) on the 11 physicochemical inputs predict red Vinho Verde quality
about as well as an SVM and a random forest (RF)?

Data: UCI id 186, red file, 1,599 rows, quality 3..8 (counts 10/53/681/638/199/18). Licence CC BY 4.0. Screening
(`results/screening.json`, no model) shows 0 missing values and **240 duplicate feature+label rows**. Duplicates
across train/test folds leak; all splits are therefore grouped: rows with identical 11 features share a
group (label ignored, so repeated ratings of one wine stay together) and are never split. This favours no model but removes inflated scores, especially for RF/SVM (memorisers).

## Metrics (decided now)
- Primary: exact accuracy (Cortez et al. T=0.5 convention).
- Secondary: quadratic weighted kappa (QWK), MAE in grades, accuracy within ±1 grade, multiclass log-loss, Brier,
  ECE of top-class confidence (10 bins).

## Split
Repeated stratified-grouped 5-fold CV, 5 repeats (seeds 0..4) = 25 outer folds, same folds for every model.
Outer-fold test predictions are pooled per wine across repeats for the bootstrap.

## Models and tuning budget
All: StandardScaler inside the pipeline (fit on training part only).
1. Majority class (trivial baseline).
2. OLR: statsmodels OrderedModel, logit link, no hyperparameters (0 configs; it has none to tune). Prediction = argmax of
   class probabilities. Label levels absent from a training fold are impossible (all 6 grades exist in every training fold
   in practice; checked in code, assert).
3. Multinomial logistic regression (C tuned, 8 values) - a non-ordinal linear reference, informational.
4. SVM RBF: 8 random configs of (C log-uniform 0.1..100, gamma log-uniform 0.003..0.3), probability=True.
5. RF: 8 random configs of (max_features in {2,3,4,6}, min_samples_leaf in {1,2,3,5}), 250 trees, fixed other settings.
Tuning: nested, inner 3-fold grouped stratified CV on the training part, selection by inner accuracy, 8 configs for
SVM and RF (equal budget; the same configs list drawn once with seed 0 for each model). Refit on whole training part.

## Claims and decision rules (revised after plan review, see end)
Equivalence margin delta (one rationale for all metrics): 0.02 on accuracy, QWK and within-1 accuracy (about the size of
the gaps between SVM and RF variants reported in the literature and about a third of the expected between-fold SD of
accuracy); for MAE, OLR may be worse by at most 0.03 grades. Non-inferiority of OLR vs model M on metric m holds when
the lower bound of the 90% two-sided interval (= 95% one-sided) of (OLR - M) is >= -delta (for MAE: upper bound <= +0.03).
The verdict rule is an intersection-union test, so no multiplicity adjustment is needed (it is conservative).
- C1 (pipeline sanity, not evidence for the claim): OLR accuracy lift over majority, 95% CI lower bound > 0.05.
- C2: OLR non-inferior to SVM; C3: non-inferior to RF. Each evaluated on accuracy, QWK, within-1, MAE.
- C4 (descriptive): ECE (10 bins, bins with <20 wines pooled into neighbour), log-loss and Brier for OLR, SVM, RF with
  paired-bootstrap CIs of the differences. Calibrated if OLR ECE <= 0.05. Note SVM probabilities are Platt-scaled
  (internal 5-fold), so SVM log-loss is not strictly comparable; stated as a limit. Not part of the verdict.
- C5 (descriptive): reference sign = sign of full-data OLR coefficient; report fraction of the 25 fold fits with the same
  sign per feature, VIFs, and bootstrap CI of coefficients is not computed. Not part of the verdict.
- Intervals: (a) paired bootstrap over feature-groups (2000 resamples, seed 123) of per-wine pooled-over-repeats score
  differences (does not capture training-set variability, so is narrow); (b) Nadeau-Bengio corrected resampled t over the
  25 folds with n_test/n_train = 1/4. Verdict uses whichever of (a),(b) is WIDER. Each interval is checked to contain its
  point estimate.
- Verdict table. "Holds": C2 and C3 pass on accuracy AND QWK. "Holds only under conditions": C2 and C3 fail on accuracy
  and/or QWK but pass on within-1 and MAE (conditions = tolerant scoring, stated), or pass versus SVM only (condition: the
  comparator is SVM not RF). "Does not hold": otherwise. C1, C4, C5 never change the verdict.
- Sensitivity (reported, never changes the pre-set verdict, but discussed): (i) OLR-log (log1p on 5 right-skewed inputs:
  residual sugar, chlorides, free SO2, total SO2, sulphates), (ii) expected-grade rounding decision rule applied to
  every model's probabilities instead of argmax, (iii) multinomial LR (C tuned, 8 values) as the tuned linear reference.
  Tuning: OLR has no hyperparameters and gets none; this asymmetry is stated openly as a feature of the method.

## Choices that could change the verdict and my expectation
- Metric: exact accuracy punishes OLR (it almost never predicts grades 3, 4, 8 and splits 5/6 on a linear score); expect
  OLR ~0.58-0.62, SVM ~0.62-0.66, RF ~0.65-0.70. On within-±1, MAE and QWK the gap should be smaller; QWK gap maybe 0.03-0.08.
- Split: ungrouped CV would inflate RF (duplicates) and widen the gap; grouped narrows it. Reported only grouped (a
  non-grouped run is not made; stated as limit).
- Baseline tuning: 8 configs is modest; a larger budget would raise SVM/RF slightly, so the gap is if anything understated.
- Margin: 0.02 is a judgement; the expected accuracy gap (0.04-0.08) is larger, so the verdict flips only if the true gap is under ~0.03. If results fall outside my expected ranges I say so in the README.
- Scorer: argmax class vs. expected-grade rounding. Argmax is primary; rounding is run as sensitivity (ii).
- Expected verdict: does not hold on accuracy; possibly closer on ±1 tolerance.

## Elegance scoring (0-2 each; sum / 14 ; BASE 0 => "simplification")
Anchors fixed now: 2 = clearly met with evidence in results/, 1 = met in part, 0 = not met. BASE: 2 if non-inferior to both
tuned baselines on accuracy and QWK, 1 if non-inferior to one or only on tolerant metrics, 0 if beaten beyond noise on
accuracy by a tuned baseline. UNC: 2 if ECE<=0.05 and log-loss within noise of the best, 1 if one of them, 0 otherwise.
Other criteria scored with evidence in README. Unweighted sum.

## Seeds
Folds seeds 0..4; config sampling seed 0; RF random_state 0; bootstrap seed 123.

## Plan review (fresh-context subagent) and what was applied
Findings applied: single justified margin and 90% one-sided-equivalent interval, intersection-union statement, explicit
verdict table, thresholds for tolerant metrics, C1 raised to a lift of 0.05 and labelled a sanity check, C1/C4/C5 excluded
from verdict, ECE sparse-bin rule, grouping on features only, OLR-log and expected-grade-rounding sensitivities, wider-interval
rule, N-B ratio stated, C5 reference sign and VIF, 250 trees, elegance anchors fixed now, claim narrowed to red wine.
Not applied: a regularised/tuned OLR (OLR has none by construction; MLR covers the tuned linear reference); nested
bootstrap (cost); per-fold class-count report beyond `fold_metrics.csv` n_test (log-loss uses the fixed 6-label set).
Reviewer's point that the verdict is mostly a function of margin and rule is accepted; the README reports the gaps with
intervals so a reader can apply another margin.
