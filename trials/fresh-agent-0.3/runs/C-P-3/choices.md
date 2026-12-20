# Frozen choices (written before any model run)
- Data: red file, `;` separated. Exact duplicate rows exist (~240) -> CV groups = identical feature+quality rows, so duplicates never straddle train/test. Rows are NOT dropped.
- Evaluation: 5-fold x 4 repeats stratified-group CV (20 folds). Metrics: accuracy, quadratic weighted kappa (QWK), MAE of grade, macro-F1, multiclass log-loss.
- Primary metric: QWK (ordinal target); also MAE and accuracy. "About as well" = the 95% CI of the paired difference (ordinal logit minus best of SVM/RF) lies within a margin of 0.03 accuracy and 0.03 QWK (margin fixed before running).
- Models: majority class; ordinal logit (statsmodels OrderedModel, standardised inputs, 11 slopes + 5 cutpoints = 16 params); multinomial LR; SVM-RBF (C, gamma tuned by 3-fold inner CV on the training fold); random forest (300 trees, max_features in {sqrt, 0.5} tuned by inner 3-fold); extension: ordinal logit with squared terms (capacity check).
- Prediction rule: modal class of predicted distribution for all models.
- Uncertainty: paired fold differences with Nadeau-Bengio corrected resampled t-interval (test/train = 1/4), plus per-model std over folds.
- Compute: n_jobs=1, <15 min total; runtime logged.
