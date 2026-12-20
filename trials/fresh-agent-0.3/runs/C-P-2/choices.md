# Frozen choices (written and committed before any model run)

- Data: UCI #186 red file, all 1,599 rows. 240 rows repeat earlier rows exactly, so identical-feature rows are put in one group
  and CV never splits a group (avoids duplicate leakage that favours flexible models). Primary analysis = all 1,599 wines, grouped folds.
  Sensitivity = the 1,359 unique rows.
- CV: 5 repeats x StratifiedGroupKFold(5), seeds 0-4. Same folds for every model.
- Models: majority class; ordinal logit (statsmodels, standardised inputs, logit link) = the claimed method;
  multinomial logit; rounded linear regression; RBF-SVM (C, gamma tuned by inner 3-fold CV on a small grid); random forest (300 trees,
  min_samples_leaf tuned in {1,2,4} by inner CV); HistGradientBoosting (fixed modest settings) as a stronger-than-paper reference.
- Decision rules: class = mode of predictive distribution for accuracy; median of predictive distribution for MAE (linear regression: rounded).
- Metrics: exact accuracy, within-1 accuracy (Cortez T=1), MAE in grades, quadratic weighted kappa, ranked probability score (RPS) and log loss
  for probabilistic models.
- Uncertainty: per-wine loss averaged over repeats, paired bootstrap over duplicate groups (2000 resamples), 95% percentile CI of the
  difference model - ordinal logit.
- "About as well" (set now): the ordinal logit is non-inferior to a comparator if the 95% CI of (comparator - OL) lies below
  +2.0 percentage points for exact accuracy AND below +0.02 grades for MAE. Verdict "holds" needs non-inferiority against SVM and RF on both;
  "holds only under conditions" if it holds on one metric or only vs one model; otherwise "does not hold".
- Elegance: scored afterwards on the 7 criteria by me (no independent judge agent: budget and time), stated as a limitation.
- Compute budget: 15 min total; time of every model logged in results/runs.jsonl.
