# Red wine quality: is an ordinal logit as good as SVM and random forest?

**Verdict: does not hold (under the margin fixed before the runs).** The ordinal logit is close to the SVM and level with
gradient boosting, but the random forest beats it on exact accuracy and on MAE with confidence intervals that exclude zero, and
the SVM is not shown to be within the margin. It is cheap and readable, so it stays a good *baseline*. It does not match the strongest model on these data.

## Question
Claim: an ordinal logistic regression on the 11 physicochemical inputs predicts the tasters' quality grade of red Vinho Verde
about as well as the SVM and random forest used on these data, and is therefore the elegant solution.

## Data and licence
UCI ML Repository #186 "Wine Quality" (Cortez et al., 2009), `winequality-red.csv`, 1,599 wines, 11 inputs, grade 3-8
(counts 10/53/681/638/199/18). Licence: CC BY 4.0. `fetch.py` downloads it (no login); sha256
`4a402cf0…cf05e` is in `results/data_sha256.txt`. The data is not committed.

## Method
Frozen in `choices.md` (committed before any model ran); everything is in `run_case.py` (`uv run python fetch.py`, then `uv run python run_case.py all` and `... unique`).
- **Duplicates.** 240 rows repeat an earlier row (1,359 distinct). Identical rows are kept in the same fold (grouped CV), otherwise
  flexible models are rewarded for memorising twins. I chose this as the primary analysis; the 1,359 unique rows are a sensitivity run.
- **CV.** 5 repeats of stratified grouped 5-fold, same folds for all models.
- **Models.** Majority class; **ordinal logit** (statsmodels, standardised inputs, 16 parameters); same with log-transformed skewed inputs
  (exploratory); multinomial logit; rounded linear regression; RBF-SVM (C, gamma tuned by inner grouped 3-fold CV); random forest (300 trees,
  min_samples_leaf tuned inner CV); histogram gradient boosting (fixed settings, not tuned; extra reference). Tuning grids are small, so SVM and RF may be a bit under-tuned.
- **Decision rule.** Mode of the predicted distribution for accuracy, median for MAE.
- **Metrics.** Exact accuracy, within-1 accuracy, MAE (grades), quadratic weighted kappa, ranked probability score (RPS), log loss.
- **Uncertainty.** 2,000 paired bootstrap resamples over duplicate groups, 95% percentile intervals; differences are paired on the same wines.
- **Margin for "about as well" (fixed in advance).** Comparator better than OL by less than 2.0 pp accuracy and less than 0.02 grades MAE, upper CI bound.

## Results (all 1,599 wines, `results/metrics_table_all.csv`, `results/results_all.json`)
| model | accuracy | within-1 | MAE | QWK | RPS | log loss |
|---|---|---|---|---|---|---|
| majority | 0.426 | 0.858 | 0.658 | 0 | 0.084 | 1.185 |
| **ordinal logit** | **0.592** [0.564,0.619] | 0.969 | 0.439 [0.409,0.471] | 0.504 | 0.064 | 0.974 |
| ordinal logit, log inputs | 0.590 | 0.969 | 0.442 | 0.500 | 0.063 | 0.971 |
| multinomial logit | 0.596 | 0.963 | 0.437 | 0.514 | 0.063 | 0.963 |
| rounded linear regression | 0.591 | 0.970 | 0.440 | 0.496 | - | - |
| SVM (RBF) | 0.605 [0.580,0.631] | 0.966 | 0.427 [0.397,0.456] | 0.517 | 0.062 | 0.962 |
| random forest | 0.619 [0.594,0.643] | 0.966 | 0.408 [0.380,0.436] | 0.531 | 0.061 | 0.951 |
| gradient boosting | 0.590 | 0.961 | 0.436 | 0.521 | 0.064 | 1.059 |

Paired difference, comparator minus ordinal logit (95% CI):

| comparator | accuracy (pp) | MAE (grades) | RPS | within margin? |
|---|---|---|---|---|
| SVM | +1.3 [-0.4, +3.1] | -0.013 [-0.031, +0.005] | -0.001 [-0.003, 0.000] | no: acc bound 3.1 > 2.0, MAE bound 3.1 > 2.0 (x0.01) |
| random forest | +2.7 [+0.8, +4.7] | -0.031 [-0.052, -0.012] | -0.003 [-0.005, -0.001] | no, and the gap is clearly nonzero |
| gradient boosting | -0.2 [-2.4, +2.0] | -0.003 [-0.026, +0.020] | +0.001 | no (interval too wide), but point estimates tie |

(The "within margin" decision uses the non-inferiority bounds in `results/results_all.json`, key `noninferiority`: SVM acc 0.031 / MAE 0.031, RF 0.047 / 0.052, GB 0.020 / 0.026.)

Sensitivity on the 1,359 unique rows (`results_unique.json`): same ordering. SVM +1.8 pp [+0.1,+3.6], RF +1.9 pp [-0.1,+3.9], MAE gain of RF 0.029 [0.009,0.049]; margin still not met for either.

Other findings:
- Everything linear ties: ordinal logit, multinomial logit, and rounded OLS differ by under 0.5 pp. The ordinal structure adds nothing in accuracy here, but it gives a proper predictive distribution. Its RPS (0.064) is close to the RF's (0.061).
- Within-1 accuracy (the Cortez T=1 tolerance) is ~97% for every model, so that metric cannot separate them.
- Calibration of P(grade ≥ 6) by decile (`calibration_p_ge6` in the json): OL and RF both track the observed rate within about 5-6 pp per decile, with noisy deciles (about 160 wines x 5 repeats each); no clear miscalibration for either.
- The spread between 5 CV repeats is small (OL 0.588-0.595, RF 0.607-0.635), the repeats reuse the same wines, so the bootstrap intervals above are the honest ones.
- OL coefficients (`results/ol_coefficients_all.csv`): alcohol (odds ratio 2.4 per SD), sulphates (1.6), volatile acidity (0.54), total SO2 (0.69), chlorides (0.79) dominate, the signs match winemaking intuition.

Compute: 80 s of CPU for the main run, 71 s for the unique run (`results/runs.jsonl`), far under 15 minutes, `n_jobs=1`.

## Elegance reading (my own scoring, not an independent judge)
Short, readable, cheap and 16 parameters (READ, PARAMS, COST strong); GOAL partial (the grade is ordinal and the model respects that,
but the margin is lost to RF); THEORY modest (the proportional-odds latent-variable story is standard, not tested here, e.g. the equal-slope assumption was not checked);
BASE: not met against RF; UNC: calibrated probabilities exist, coverage only checked by decile table.

## Limits and choices
- Original paper figures were not re-extracted; I compared with my own re-runs of SVM and RF, not with the published numbers.
- Tuning of SVM/RF/GB is light; heavier tuning could widen the gap. No tuning of the OL beyond a log-input variant.
- Each wine is graded by a median of at least three tasters, and the labels are noisy, which caps every model near 60-62% accuracy.
- The margin (2 pp, 0.02 grades) is my choice; with a 3 pp margin the SVM would pass on accuracy (bound 3.1, borderline) and the RF would still fail. Condition under which the claim would hold: a tolerance of about 3 pp / 0.03 grades versus SVM only, or judging by within-1 accuracy or RPS.
- Proportional-odds assumption, interactions and non-linear terms for OL were not explored beyond logs; the RF gain suggests some non-linearity.
- Single dataset, one cultivar region; red only.
