# Red wine quality: is ordinal logistic regression as good as SVM and random forest?

## Question
Claim: an ordinal logistic regression (OLR) on the eleven physicochemical inputs predicts the sensory grade of red
Vinho Verde wines about as well as the SVM and random forest (RF) models used on these data, which would make it the
elegant solution.

## Data and licence
UCI Machine Learning Repository, dataset 186 "Wine Quality" (Cortez et al., 2009), red file. Licence: Creative Commons
Attribution 4.0 (CC BY 4.0), stated on the dataset page. URL: https://archive.ics.uci.edu/static/public/186/wine+quality.zip
(`src/download.py`). sha256: zip `3ed56667...0304d4`, `winequality-red.csv` `4a402cf0...78cf05e` (full values in
`data/hashes.txt`).
Screen without any model fit (`results/screen.json`, `results/groups.json`): 1599 rows, 11 inputs, grade 3 to 8
(counts 10/53/681/638/199/18), no missing values, 240 exact duplicate rows. Those rows form 220 groups of identical
inputs (largest group 4) among 1359 distinct input vectors. Duplicates are a leakage risk: an identical wine in
train and test lets a memorising model score.

## Method
Everything was fixed in `PLAN.md` before the first model run (committed first; reviewer amendments appended, still
before any run). Code: `src/`. Results: `results/`.
- Split: 3 x 5-fold CV where all identical-input wines stay in the same fold ("grouped", the primary split); seeds 0,1,2.
  Sensitivity: one 5-fold CV with no grouping ("random", seed 0), the usual practice that lets duplicates leak.
- Models, each tuned with 8 configurations and 3-fold inner grouped CV on accuracy, scalers fitted inside folds:
  majority class (trivial), multinomial logit (L2), OLR (`mord.LogisticAT`, L2 alpha 1e-3..1e2), RBF-SVM (C, gamma),
  RF (300 trees, max_features, min_samples_leaf). One CPU thread.
- Primary metric: accuracy of the argmax grade. Secondary: MAE in grades, accuracy within one grade, quadratic weighted
  kappa (QWK), log-loss, Brier, ECE.
- Uncertainty: bootstrap (2000 resamples) over duplicate groups, predictions pooled over the repeats, 95% percentile
  interval; differences are paired, and "best of SVM and RF" is taken inside each resample. Every interval was checked
  to contain its point estimate (`contains` column): all do except the ECE intervals of OLR, its median-rule variant and
  majority (see Calibration).
- Decision rule fixed in advance: C1 (OLR non-inferior to the better of SVM/RF) holds if the lower bound of the
  accuracy difference is above -0.02, fails if the upper bound is below -0.02, otherwise "not established". The 2-point
  tolerance is my judgement, not derived from anything.
- Compute: 218 s (grouped) + 69 s (random), `results/timing_*.json`; limit was 15 min.

## Results (grouped split, primary; `results/metrics_grouped.csv`, `results/differences_grouped.csv`)
| model | accuracy [95% interval] | MAE | QWK | log-loss |
|---|---|---|---|---|
| majority | 0.426 [0.398, 0.454] | 0.727 | 0.000 | 1.189 |
| multinomial logit | 0.594 [0.568, 0.621] | 0.442 | 0.499 | 0.972 |
| **OLR** | **0.588 [0.560, 0.613]** | 0.446 | 0.494 | 0.980 |
| SVM (RBF) | 0.599 [0.574, 0.623] | 0.441 | 0.500 | 0.977 |
| RF | 0.605 [0.580, 0.629] | 0.432 | 0.515 | 0.952 |

Paired accuracy differences, OLR minus other:
- vs majority: +0.162 [0.129, 0.195] (sanity check passes).
- vs SVM: -0.011 [-0.031, +0.008].
- vs RF: -0.018 [-0.039, +0.003].
- vs best of SVM/RF (per resample), the C1 quantity: -0.018 [-0.039, +0.001].
- vs multinomial logit: -0.007 [-0.021, +0.008]; ordering the classes adds no measurable accuracy.

Other metrics, OLR minus best of SVM/RF: MAE +0.015 [-0.005, +0.037] (worse is higher); within-one accuracy +0.002
[-0.004, +0.008]; QWK -0.021 [-0.049, +0.005]; log-loss +0.027 [-0.000, +0.055]. All intervals contain 0.

**C1 decision: not established.** The interval [-0.039, +0.001] straddles the -0.02 tolerance. The tolerance at which
C1 would hold is 0.039 (2.0 points is too tight, 4 points suffices). C2: OLR vs SVM and OLR vs RF are likewise "not
established" (`results/decision_grouped.json`).

**Sensitivity: duplicates leaking (`results/metrics_random.csv`, one repeat).** Accuracy: OLR 0.588, multinomial 0.590,
SVM 0.639, RF 0.699. OLR minus RF = -0.111 [-0.135, -0.087], OLR minus SVM = -0.050 [-0.072, -0.029]; C1 and C2 both
"fail". RF gains 0.094 in accuracy from the leakage, OLR gains 0.001. The grade of an identical wine is partly
memorised. This one-repeat result suggests that SVM/RF accuracies computed without grouping are optimistic; I did not check
the protocol of the published studies.

**Calibration (`results/calibration_grouped.csv`).** OLR confidence bins sit close to the diagonal (e.g. mean
confidence 0.558 vs accuracy 0.556 in the 0.5 bin, 0.642 vs 0.636 in the 0.6 bin). ECE: OLR 0.006, RF 0.023, SVM 0.033,
multinomial 0.030. The bootstrap intervals for the OLR ECE (0.007 to 0.036) do not contain its point estimate 0.006:
ECE is biased upward on resampled data, so the interval is not trustworthy for ECE; the point value is reported only.
The same flag appears for the majority model. Log-loss, which has valid intervals, puts RF at 0.952 against OLR 0.980.

**OLR as a model (`results/olr_coefficients.csv`).** 16 parameters (11 slopes, 5 thresholds), standardised inputs.
Largest effects (log-odds per SD): alcohol +0.89, volatile acidity -0.61, sulphates +0.49, total SO2 -0.37, chlorides
-0.24 (the unpenalised statsmodels fit on all wines). In 200 bootstrap refits these five keep their sign in 100
percent of refits (free SO2 in 97 percent); fixed acidity (75 percent), density (73 percent), residual sugar (81 percent) and citric acid (92 percent)
do not, consistent with strong correlation among acidity and density inputs. The `mord` optimiser stops slightly short
of the optimum (log-likelihood -1538.56 vs -1537.38 for statsmodels, `results/olr_fit_check.json`), so the bootstrap
coefficients differ somewhat from the statsmodels ones (e.g. fixed acidity 0.12 vs 0.22). This applies to the CV fits
as well; its effect on accuracy was not measured. The tuned alpha varied between folds from 0.001 to 19
(`results/configs_grouped.csv`).

## Elegance score (my own)
| criterion | score | evidence |
|---|---|---|
| GOAL | 1 | fits an ordered-grade likelihood, not the accuracy metric; accuracy/MAE/QWK are all within noise of the best |
| THEORY | 1 | proportional-odds latent-variable model with a known statistical basis; no chemical law behind the inputs |
| PARAMS | 1 | 16 parameters, but 4 of 11 slopes change sign in more than 8 percent of bootstrap refits |
| READ | 2 | slopes are log-odds with plausible signs (alcohol up, volatile acidity down) |
| BASE | 1 | grouped: not distinguishable from the best tuned baseline (gap -1.8 points, interval includes 0 and -3.9); with leaking duplicates it is 0 |
| COST | 2 | public CC BY data, 218 s one thread; OLR alone about 5 s |
| UNC | 1 | point calibration good (ECE 0.006) and log-loss within noise of RF, but ECE interval invalid and no predictive sets checked |

Total 9/14 = 64 percent: "elegant" band (60 to 79), at its lower edge; one point on UNC or PARAMS moves it to
"partly elegant". BASE is not 0, so the "simplification" rule does not apply.

## Independent judge (fresh-context subagent)
It checked 22 numbers against `results/`; all matched, apart from the two wording errors above (interval-containment
statement, 97 percent) that I corrected. Verified score: 9/14 = 64 percent, the same as mine (GOAL 1, THEORY 1, PARAMS 1,
READ 2, BASE 1, COST 2, UNC 1). Its alternative readings: BASE 0 (strict reading of "not established") gives 8/14 = 57
percent, "partly elegant", and under the BASE 0 rule the verdict would be "simplification"; UNC 0 (no valid interval or
coverage check) also gives 8/14; a generous reading gives 12/14. It also notes that the OLR confidences span only
0.48 to 0.72, so its low ECE is partly easy to reach, and that the 4-point tolerance is chosen after seeing the result.
Treat "elegant" as borderline.

## Limits
- The 2-point tolerance decides the label; the intervals are test-sample intervals only (training-set variability and
  overlap between folds are not captured), so they are somewhat too narrow.
- The tuning budgets are equal in count (8 configurations) but not in flexibility (OLR has one hyperparameter); one
  random draw of SVM/RF configurations. Better-tuned SVM or RF, gradient boosting, k-NN and spline-OLR were not tried.
- Tuning and the primary metric are accuracy, which favours classifiers over a ordinal model; the ordinal-aware metrics
  agree in direction but are also within noise.
- Grouping removes exact duplicates only; near-duplicates from the same batch may still help RF.
- Classes 3 and 8 have 10 and 18 wines; no per-class results. Folds are not stratified.
- Sensory grades are noisy labels from tasters; all models stay near 0.6 accuracy.
- The random-split sensitivity has one repeat only.

## Verdict
**Holds only under conditions.** On a leak-free split (identical wines kept together), OLR is 1.8 accuracy points
behind RF and 1.1 behind SVM, with intervals that include zero; it is not shown to be within the pre-declared 2
points of the better model (C1 "not established", a 4-point tolerance would be met). On the usual random split,
where duplicates leak, C1 fails by 11 points (RF) and 5 points (SVM). So the claim holds for accuracy within about
4 points and with duplicates handled, not as a general equivalence. That is the claim that decides it:
reproduced in part ("partly reproduced"). The elegance score is 9/14 (64 percent).

## Reproduce
```
uv sync
uv run python src/download.py data
uv run python src/screen.py
uv run python src/run_cv.py grouped 3
uv run python src/run_cv.py random 1
uv run python src/analyze.py grouped
uv run python src/analyze.py random
uv run python src/olr_stability.py
uv run python src/check_olr_fit.py
uv run python src/group_counts.py
```

## Post hoc
None to the plan. The `check_olr_fit.py` and `group_counts.py` scripts were added after the runs to document the
optimiser gap and the group counts.
