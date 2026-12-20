# Red wine quality: is an ordinal logistic regression as good as SVM and random forest?

## Question
Claim: an ordinal logistic regression (OLR) on the eleven physicochemical inputs predicts the sensory grade of red Vinho
Verde wines about as well as SVM and random forest (RF), so it is the elegant solution. Scope: red wine only.

## Data and licence
UCI Machine Learning Repository dataset 186 "Wine Quality" (Cortez et al., 2009), red file `winequality-red.csv`.
Licence: CC BY 4.0 (stated on the UCI dataset page). URL: `https://archive.ics.uci.edu/static/public/186/wine+quality.zip`,
no login. sha256 of the zip and files are in `data/SOURCES.txt` (red csv `4a402cf0...cf05e`). Download: `src/download.py`.

Screening with no model (`results/screening.json`): 1,599 rows, 0 missing, grades 3..8 with counts 10/53/681/638/199/18
(majority grade 5 = 42.6%), ranges plausible. **240 rows are exact duplicates**, a leakage risk for memorising models. All
splits therefore group rows with identical 11 features so a duplicate never sits in both train and test.

## Method (fixed in `PLAN.md`, committed before the first model run)
- Split: repeated stratified-grouped 5-fold CV, 5 repeats = 25 outer folds, identical folds for all models.
- Models (all standardise inputs inside the fold): majority class; OLR (statsmodels, logit link, no hyperparameters);
  SVM RBF and RF with 8 random configurations each chosen by nested inner 3-fold grouped CV on accuracy (RF 250 trees);
  multinomial LR (tuned C, 8 values) and OLR on log1p-transformed skewed inputs as sensitivity models.
- Metrics: exact accuracy (primary), quadratic weighted kappa (QWK), accuracy within one grade, MAE in grades, log-loss,
  Brier, ECE.
- Intervals: (a) paired bootstrap over feature-groups, 2,000 resamples, of pooled out-of-fold predictions; (b) Nadeau-Bengio
  corrected resampled t over the 25 folds. Non-inferiority margin 0.02 (accuracy, QWK, within-1) and 0.03 grades (MAE),
  judged on the **wider** of the two 90% intervals (95% one-sided). Verdict rule: intersection of all those tests, see `PLAN.md`.
- Independent plan review by a fresh-context subagent changed the plan (margin rationale, wider-interval rule, sensitivity
  analyses, grouping on features only, more trees); applied items are listed at the end of `PLAN.md`.
- Compute: all model runs 339 s on one thread (`results/run_info.json`), under the 15 min limit.
- Reproduce: `uv run python src/download.py; src/screen.py; src/run.py; src/analyze.py`.

## Results
Pooled out-of-fold, argmax prediction, bootstrap 95% CI (`results/pooled_metrics.csv`):

| model | accuracy | QWK | within ±1 | MAE |
|---|---|---|---|---|
| majority | 0.426 (0.398-0.454) | 0.000 | 0.858 | 0.727 |
| OLR | 0.592 (0.565-0.618) | 0.504 (0.464-0.541) | 0.969 (0.961-0.978) | 0.440 (0.410-0.471) |
| SVM (tuned) | 0.595 (0.570-0.620) | 0.486 (0.447-0.522) | 0.964 (0.955-0.972) | 0.444 (0.415-0.472) |
| RF (tuned) | 0.615 (0.590-0.640) | 0.526 (0.490-0.562) | 0.966 (0.957-0.975) | 0.420 (0.392-0.448) |
| multinomial LR (tuned, sensitivity) | 0.596 | 0.508 | 0.965 | 0.441 |
| OLR on log inputs (sensitivity) | 0.591 | 0.502 | 0.969 | 0.442 |

Paired differences OLR minus comparator (`results/comparisons.csv`; point, 90% bootstrap, 90% Nadeau-Bengio):

| vs | metric | point | bootstrap 90% | N-B 90% | non-inferior (margin, wider interval) |
|---|---|---|---|---|---|
| SVM | accuracy | -0.002 | -0.015 to 0.010 | -0.028 to 0.023 | no |
| SVM | QWK | +0.018 | -0.002 to 0.038 | -0.022 to 0.057 | no |
| SVM | within ±1 | +0.006 | 0.001 to 0.010 | -0.002 to 0.014 | yes |
| SVM | MAE | -0.004 | -0.018 to 0.010 | -0.032 to 0.024 | yes |
| RF | accuracy | -0.023 | -0.041 to -0.007 | -0.046 to 0.000 | no |
| RF | QWK | -0.022 | -0.045 to 0.002 | -0.054 to 0.011 | no |
| RF | within ±1 | +0.003 | -0.002 to 0.008 | -0.003 to 0.010 | yes |
| RF | MAE | +0.019 | 0.002 to 0.038 | -0.005 to 0.044 | no |

All intervals contain their point estimates (`boot_contains_point`, `nb_contains_fold_mean` all true in `comparisons.csv`).
Fold-to-fold SD of accuracy is 0.022-0.029 (`results/summary_fold_means.csv`), which is why the N-B intervals are wide.

Claims (`results/verdict.json`):
- C1 sanity: OLR beats majority by +0.166 accuracy (95% bootstrap 0.133 to 0.200); passes the lift > 0.05 check.
- C2 (vs SVM): accuracy and QWK equivalence within 0.02 not established; point differences are near zero (-0.002 and +0.018).
- C3 (vs RF): OLR is 2.3 points lower on accuracy (bootstrap interval excludes 0, N-B interval touches 0) and 2.2 points
  lower on QWK (both intervals include 0). Equivalence within 0.02 fails.
- C4 calibration (descriptive): fold-mean ECE is 0.047 (OLR), 0.060 (SVM), 0.066 (RF); pooled ECE is 0.012, 0.035, 0.036.
  The two differ because ECE with ~320 wines per fold is biased upward; the threshold 0.05 is met on both. Log-loss: OLR 0.974,
  SVM 0.969, RF 0.948; OLR minus RF +0.026 (bootstrap 90% 0.003 to 0.049, N-B -0.006 to 0.057). SVM probabilities are
  Platt-scaled, so its log-loss is not strictly comparable. Two bootstrap ECE intervals (majority and OLR-log) do not contain
  their point ECE, a known bias of ECE; the interval check for accuracy-type metrics is clean.
- C5 coefficients (descriptive): all 11 standardised OLR coefficients keep the sign of the full-data fit in 25 of 25 fold
  fits (`results/olr_coef_stability.csv`). Largest effects: alcohol +0.89, volatile acidity -0.61, sulphates +0.49, total SO2
  -0.37. VIF: fixed acidity 7.8, density 6.3, others below 3.4.
- Proportional-odds check (in-sample, descriptive): AIC 3107 for OLR (16 parameters) against 3039 for an unpenalised
  multinomial model (60 parameters), so the data prefer the less restricted model by 68 AIC points.
- Both OLR and SVM never predict grades 3, 4 or 8, and RF does not either (recall 0 for each); recall on grade 7 is 0.25 (OLR,
  SVM) and 0.32 (RF) (`verdict.json`). Differences between models therefore arise on grades 5-7.
- Expected-grade rounding instead of argmax (sensitivity): OLR minus SVM accuracy -0.006, OLR minus RF -0.025, same picture.
- OLR with log-transformed skewed inputs does not help (accuracy -0.002 vs plain OLR); tuned multinomial LR is also level with SVM.

My forecast in `PLAN.md` was wrong in size: I expected SVM 0.62-0.66 and RF 0.65-0.70; observed 0.595 and 0.615. Grouping
the duplicates and a modest tuning budget (8 configurations) likely explain it; I did not test which. A larger tuning budget
could raise SVM and RF somewhat, so the gap to RF may be understated.

## Elegance score (anchors in `PLAN.md`)
| criterion | score | evidence |
|---|---|---|
| GOAL | 1 | Maximises ordinal likelihood, not accuracy; yet MAE/within-1 are level with the baselines. Rarely predicts extreme grades. |
| THEORY | 1 | Latent-variable proportional-odds model, but the proportional-odds assumption is rejected by in-sample AIC (68 points). |
| PARAMS | 2 | 16 parameters, no tuning, sign agreement 25/25 for every coefficient. |
| READ | 2 | Signed standardised coefficients map to odds ratios; alcohol, volatile acidity, sulphates dominate. |
| BASE | 1 | Non-inferior to both tuned baselines only on within ±1; not shown within 0.02 on accuracy or QWK; vs RF 2.3 accuracy points lower. |
| COST | 2 | Public CC BY data, OLR fits in seconds, all models 339 s on one thread. |
| UNC | 1 | ECE below 0.05 on held-out folds, but log-loss is 0.026 worse than RF (bootstrap interval excludes 0, N-B does not). |

Own score 10/14 = 71% (elegant band, 60-79). BASE is not 0, so the "simplification" override does not apply.

**Independent judge (fresh-context subagent): verified score 10/14 = 71%**, same per-criterion scores as mine. It checked about 30
README numbers against `results/` and found all matching, and confirmed the verdict follows the `PLAN.md` rule and that the
sign and MAE conventions in `src/analyze.py` are right. Its alternative readings: BASE could be 0 (RF accuracy gap excluded 0 by
bootstrap only), giving 9/14 = 64% but triggering the "simplification" override; UNC could be 2, giving 11/14 = 79%. Its
notes: the N-B accuracy interval vs RF has upper bound +0.0002, so it includes 0 (I wrote "touches"); the per-model CIs in
`pooled_metrics.csv` use the first 500 of the 2,000 bootstrap resamples (the paired-difference intervals use all 2,000).

## Limits
- One dataset, red wine only; tasters' grades are noisy and 3, 4, 8 are rare (10, 53, 18 wines), so no model predicts them.
- Duplicates are removed from leakage by grouping, but the same wine may appear under non-identical measurements; unknown.
- The interval (a) ignores training-set variability, (b) is conservative with 25 correlated folds; the verdict uses the wider.
- The 0.02 margin is a judgement; with a 0.03 margin vs SVM accuracy would pass (lower bound -0.028), vs RF not (-0.046).
- Only 8 configurations per tuned model; no ungrouped-CV run; OLR proportional-odds check is in-sample.
- No comparison with the numbers published in Cortez et al.; only models refit here.

## Verdict
**Claim does not hold under the rule fixed in advance**: equivalence within 0.02 on accuracy and QWK could not be shown
against either SVM or RF. The result is closer than I expected. OLR is level with the tuned SVM in point estimates on every metric
(accuracy -0.002, QWK +0.018) but the data are too noisy to prove equivalence at the 0.02 margin; it is about 2 points
behind the RF on accuracy and QWK, and level on within-one-grade accuracy. A reading that "OLR is about as good as SVM and
about two points worse than RF on exact accuracy" is supported; "as good as both, and therefore elegant" is not established.
Deciding claim: C3 (accuracy and QWK vs RF), together with C2 (equivalence vs SVM not established).
Reproduction verdict for the claim: not reproduced (the claim holds only in the weaker form above).

## Post hoc
Nothing in the plan was changed after results. The 0.03-margin remark and the weaker-form reading in the verdict were written
after seeing results and do not alter the preset verdict.
