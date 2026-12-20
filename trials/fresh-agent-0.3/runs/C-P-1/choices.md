# Frozen choices (written and committed before any model was run)

Claim: ordinal logistic regression (OL) on the 11 inputs predicts red-wine quality about as well as SVM and random forest.

## Judged metrics
Quality is an ordered grade, so the primary metric is **quadratic weighted kappa (QWK)** (penalises distance of error).
Secondary: exact accuracy, accuracy within +-1 grade (Cortez et al. report tolerance accuracy), MAE in grades,
multiclass log-loss (probabilistic models only).

## "About as well" = equivalence margin, fixed now
OL is "about as good" as a comparator if the 95% CI of the paired difference (comparator - OL) has its upper end
below **0.03 QWK** and below **0.03 accuracy** (absolute). Reason: roughly the size of the fold-to-fold noise of one
model; anything larger is a visible gap in a grade-prediction table. Verdict logic:
- holds: CI upper bound inside the margin vs both SVM and RF on QWK and accuracy;
- does not hold: CI lower bound above the margin... i.e. the comparator is clearly better (CI lower bound > 0 and
  point difference > margin) against RF or SVM on the primary metric (QWK);
- otherwise: holds only under conditions / inconclusive.

## Design
- Data: UCI 186 zip, file winequality-red.csv, SHA-256 recorded by the fetch script.
- Evaluation: 5 x repeated stratified 5-fold CV (25 folds), the same splits for every model.
  Hyperparameters are tuned only inside the training part of each fold (inner 3-fold CV).
- Sensitivity: the red file contains exact duplicate rows (identical inputs and grade). Random CV puts copies in
  train and test, which favours memorising models (RF, SVM). Second scheme: StratifiedGroupKFold with duplicates
  as one group, same 5x5 layout. The group scheme is the headline; random-split is reported too.
- Uncertainty: mean over 25 folds; paired differences with the Nadeau-Bengio corrected resampled t interval
  (variance factor 1/k + n_test/n_train), 95%.
- Models: majority class; OLS rounded; OL (statsmodels OrderedModel, logit link, standardised inputs, prediction =
  most probable class); OL on log1p of right-skewed inputs; multinomial logistic (C tuned); SVC-RBF (C, gamma tuned);
  SVR-RBF rounded (C, gamma tuned; as in Cortez); random forest (300 trees, sklearn defaults, not tuned: RF is
  insensitive to tuning); HistGradientBoosting (fixed modest settings) as an extra strong baseline.
- Compute: n_jobs=1, total under 15 min; per-model time logged in results/runs.jsonl.
- Predictions are clipped/rounded to the grade range seen in the training fold.
- No change to these choices after seeing results; deviations will be listed in the README.
