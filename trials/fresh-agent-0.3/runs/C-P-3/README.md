# Red wine quality: is an ordinal logistic regression as good as SVM and random forest?

**Verdict: holds only under conditions.** Against the SVM and against a multinomial logit, the ordinal logit matches within noise. Against the random forest it is consistently a little worse (about 2 points of accuracy, 0.03 QWK), and with 20 folds the data cannot show that gap is under the 0.03 margin I set in advance. "About as well" is fair if a few points of accuracy don't matter. It is not shown if the 0.03 margin matters. Details below.

## Question
Does an ordinal logistic regression on the 11 physicochemical inputs predict the taster grade (3–8) of red Vinho Verde about as well as an RBF SVM and a random forest (the models Cortez et al. 2009 used)? If so, it is the elegant solution: 16 parameters, each readable.

## Data and licence
UCI ML Repository dataset 186 "Wine Quality" (Cortez et al., 2009), red file, 1,599 rows, 11 inputs. Licence: CC BY 4.0. `fetch.py` downloads it with no login. The SHA-256 of the CSV is in `results/data_sha256.txt` (`4a402cf0…8cf05e`). The data are not committed.
Grade counts: 3:10, 4:53, 5:681, 6:638, 7:199, 8:18. The majority class (grade 5) gives 42.6% accuracy.
There are 1,359 distinct rows, so 240 rows are duplicates.

## Method (frozen in `choices.md` before any run)
- **Evaluation:** 5-fold × 4 repeats = 20 folds. Folds are stratified and grouped by identical row, so a duplicate can't sit in both train and test. Dropping duplicates would change the dataset, so I kept them and grouped them instead. This is a choice, and it lowers every model's score compared with naive CV.
- **Judged metric:** quadratic weighted kappa (QWK), because the grade is ordinal. Accuracy, MAE, macro-F1 and log-loss are also reported. Every model predicts the modal class of its predicted distribution.
- **Models:**
  - majority class;
  - ordinal logit (statsmodels `OrderedModel`, standardised inputs, 11 slopes + 5 cutpoints);
  - multinomial logit;
  - RBF SVM (C ∈ {1,10}, γ ∈ {0.03,0.1}, tuned by inner 3-fold CV inside each training fold);
  - random forest (300 trees, `max_features` ∈ {sqrt, 0.5}, inner-tuned);
  - ordinal logit with squared terms (a capacity check, 27 parameters).
- **Uncertainty:** paired fold differences with the Nadeau–Bengio corrected t-interval, which allows for overlapping training sets.
- **Pre-set criterion:** "about as well" means the 95% CI of (ordinal − reference) lies within ±0.03 on accuracy and on QWK.
- **Compute:** one thread, 117 s in total (`results/runtime.json`).

## Results (`results/summary.csv`, mean over 20 folds; fold std in brackets)
| Model | Accuracy | QWK | MAE | Macro-F1 | Log-loss |
|---|---|---|---|---|---|
| majority | 0.426 | 0.000 | 0.727 | 0.100 | 1.185 |
| **ordinal logit** | 0.592 (0.028) | 0.505 (0.043) | 0.440 | 0.268 | 0.974 |
| multinomial logit | 0.595 | 0.507 | 0.444 | 0.302 | 0.963 |
| ordinal logit + squares | 0.591 | 0.513 | 0.439 | 0.280 | 0.975 |
| SVM RBF | 0.599 (0.029) | 0.502 (0.039) | 0.439 | 0.280 | 0.969 |
| random forest | 0.612 (0.030) | 0.533 (0.041) | 0.424 | 0.286 | 0.974 |

Paired differences, ordinal logit minus reference (`results/paired_vs_ordinal_logit.csv`; corrected 95% CI):
| Reference | Δ accuracy | Δ QWK | Folds where ordinal logit is better (acc) |
|---|---|---|---|
| SVM | −0.007 [−0.037, +0.024] | +0.003 [−0.047, +0.052] | 35% |
| random forest | −0.020 [−0.048, +0.008] | −0.028 [−0.068, +0.012] | 15% |
| multinomial logit | −0.003 [−0.021, +0.014] | −0.003 [−0.033, +0.028] | 40% |
| ordinal + squares | +0.001 [−0.017, +0.020] | −0.009 [−0.040, +0.022] | 45% |

Reading the results:
1. **Against the SVM, it matches.** The point differences are under 0.01 and the log-loss is the same. The SVM's tuned nonlinearity buys nothing here.
2. **Against the random forest, it trails.** The deficit is about 2 points of accuracy and 0.03 QWK, and the forest has the lower MAE (0.424 vs 0.440). The forest wins on accuracy in 85% of folds. The corrected interval still includes zero, so this is not significant, but that interval is conservative.
3. **Equivalence is not established.** No interval fits inside ±0.03; even the SVM comparison has half-widths of about 0.03–0.05. With 1,599 noisy labels, the folds can't resolve a 0.03 gap. Failing the pre-set margin means "not shown", not "shown different".
4. **Ordering doesn't help much.** The ordinal logit does not beat the unordered multinomial logit. Squared terms add nothing detectable, so the log-odds are close to linear in the inputs.
5. **Every model is weak.** The best accuracy is 61% against a 43% majority baseline. The inputs only partly determine taster grades, so the whole model family hits a ceiling. The ordinal logit's macro-F1 is the lowest of the real models (0.268) because it rarely predicts the extreme grades 3, 4 and 8, which are rare.
6. **Interpretable fit** (`results/ordinal_logit_full_fit_params.csv`, per 1 SD of each input, log-odds of a higher grade): alcohol +0.89, sulphates +0.49, volatile acidity −0.61, total SO₂ −0.37. These match what an expert expects (more alcohol and sulphates raise the grade; volatile acidity, i.e. vinegar taint, lowers it).

## Elegance read (criteria GOAL, THEORY, PARAMS, READ, BASE, COST, UNC)
- PARAMS and READ are strong: 16 parameters, each with a sign and a size.
- COST is strong: 5 s for 20 fits against 70 s for the forest.
- THEORY is moderate: the proportional-odds model is a sensible latent-variable model of a grade, but its proportional-odds assumption was not tested here.
- BASE is partial: it ties the SVM but trails the forest slightly.
- UNC: the model gives class probabilities, but I did not check their calibration. Log-loss is on par with the other models.

## Limits and choices
- The tuning grids are small, to fit the time budget. A stronger SVM or forest, or gradient boosting (not run), could widen the gap. The forest is already the best model here.
- The 0.03 margin is my own choice. A wider one (say 0.05) would make the SVM and multinomial comparisons "equivalent" and the forest comparison borderline.
- Grouping duplicates is a choice. Papers that don't group report higher scores for the forest in particular, because it memorises duplicates. That could be part of why published forest results look better.
- Grades come from only a few tasters per wine, so the label noise is unknown. Red wine only, one region, one vintage range.
- The proportional-odds assumption, per-class calibration and cost-sensitive uses were not examined.
- I did not run the exact protocol of Cortez et al. (their error metric is tolerance-based accuracy), so this does not reproduce their numbers.

## Reproduce
```
uv sync
uv run python fetch.py
uv run python run.py   # about 2 minutes, writes results/
```
Files: `choices.md` (frozen before the run), `run.py`, `fetch.py`, `results/` (`fold_metrics.csv`, `summary.csv`, `paired_vs_ordinal_logit.csv`, `ordinal_logit_full_fit_params.csv`, `runtime.json`, `run_log.txt`, `data_sha256.txt`).

## Verdict
**Holds only under conditions.** The ordinal logit is as good as the SVM and the multinomial logit, and about 2 accuracy points (0.03 QWK) behind the random forest. It's the elegant choice if that gap is acceptable and interpretability and cost matter. It does not hold if the claim means "equivalent within 0.03 of the best model", because the data can't show that.
