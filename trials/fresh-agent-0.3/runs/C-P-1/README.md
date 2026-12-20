# Red wine quality: is ordinal logistic regression as good as SVM and random forest?

## Question
Claim: an ordinal logistic regression (OL) on the eleven physicochemical inputs predicts the sensory quality grade of
red Vinho Verde wines about as well as the SVM and random forest (RF) models used on these data (Cortez et al., 2009),
which would make it the elegant solution.

## Verdict: holds only under conditions
- **Holds** (point estimates within 0.03 of RF and SVM) when the test wines have no exact duplicate in the training
  data. Even then the 95% intervals are too wide (about +-0.045 QWK) to *prove* equivalence to RF: OL is not shown to be
  worse than 0.03, but not shown to be within 0.03 either.
- **Does not hold** under a plain random split, where RF beats OL by 0.12 QWK and 0.10 accuracy (CI excludes zero) and
  SVMs by about 0.05 QWK. That gap comes largely from RF/SVM recalling duplicated or near-identical wines. This is my
  reading, supported by the gap shrinking once exact duplicates are grouped; I did not test near-duplicates.
- OL is as good as every other *linear* model tried (multinomial logit with 72 parameters, rounded OLS, OL with log
  inputs), and its log-loss (grouped 0.974) is about the same as theirs and better than RF (1.007) and boosting (1.059).

Full frozen protocol and tolerances: `choices.md` (committed before any model ran, see git log).

## Data and licence
UCI ML Repository dataset 186 "Wine Quality", file `winequality-red.csv` (1,599 wines, 11 inputs, grade 3-8 by tasters).
Licence: CC BY 4.0 (as stated on the UCI page). Fetched by `src/fetch.py` (no login), SHA-256
`4a402cf0...cf05e` in `results/data_hash.txt`. Not committed. Grade counts: 3:10, 4:53, 5:681, 6:638, 7:199, 8:18.
The file contains **240 exact duplicate input rows**; this drives the main finding. Majority-class accuracy is 0.426.

## Method
- Judged metric: **quadratic weighted kappa (QWK)**, because the grade is ordered. Also accuracy, accuracy within
  +-1 grade, MAE, log-loss.
- Models (all on standardised inputs): majority class; rounded OLS; **OL** (statsmodels `OrderedModel`, logit link,
  16 parameters, predict most probable grade); OL on log1p of five right-skewed inputs; multinomial logit (C tuned);
  SVC-RBF and SVR-RBF rounded (C, gamma tuned in inner 3-fold CV on QWK); RF (300 trees, defaults, untuned);
  HistGradientBoosting (fixed settings, extra strong baseline).
- Evaluation: 5x repeated 5-fold CV (25 folds), identical splits for all models. Scheme **random** (stratified) and
  scheme **grouped** (StratifiedGroupKFold, identical input rows share a fold). Grouped is the headline because
  duplicates leak.
- Uncertainty: paired fold differences with a Nadeau-Bengio corrected 95% t interval. Equivalence margin 0.03
  (QWK and accuracy), fixed in advance.
- Compute: 314 s total single-threaded (`results/runs.jsonl`).

## Results (mean over 25 folds; fold SD of QWK about 0.04)

Grouped (headline):

| model | QWK | accuracy | within +-1 | MAE | log-loss |
|---|---|---|---|---|---|
| majority | 0.000 | 0.426 | 0.858 | 0.727 | |
| rounded OLS | 0.496 | 0.591 | 0.970 | 0.440 | |
| **ordinal logit** | **0.504** | **0.592** | **0.969** | **0.440** | **0.974** |
| ordinal logit, log inputs | 0.502 | 0.591 | 0.969 | 0.442 | 0.971 |
| multinomial logit | 0.506 | 0.596 | 0.961 | 0.445 | 0.968 |
| SVC RBF | 0.476 | 0.572 | 0.951 | 0.482 | |
| SVR RBF rounded | 0.506 | 0.582 | 0.962 | 0.459 | |
| random forest | 0.527 | 0.616 | 0.965 | 0.422 | 1.007 |
| hist. gradient boosting | 0.509 | 0.590 | 0.961 | 0.452 | 1.059 |

Random split:

| model | QWK | accuracy | within +-1 | MAE | log-loss |
|---|---|---|---|---|---|
| ordinal logit | 0.502 | 0.591 | 0.969 | 0.442 | 0.974 |
| SVC RBF | 0.546 | 0.623 | 0.960 | 0.421 | |
| SVR RBF rounded | 0.553 | 0.618 | 0.967 | 0.417 | |
| random forest | **0.625** | **0.696** | 0.968 | 0.337 | 0.840 |
| hist. gradient boosting | 0.595 | 0.660 | 0.967 | 0.376 | 0.942 |

Paired difference, comparator minus OL, 95% interval (`results/paired_vs_ordinal_logit.csv`):

| scheme | comparator | QWK diff [CI] | accuracy diff [CI] |
|---|---|---|---|
| grouped | random forest | +0.023 [-0.021, 0.067] | +0.023 [-0.004, 0.050] |
| grouped | SVC | -0.028 [-0.081, 0.024] | -0.021 [-0.061, 0.019] |
| grouped | SVR | +0.002 [-0.062, 0.066] | -0.010 [-0.052, 0.032] |
| grouped | hist. GB | +0.005 [-0.045, 0.054] | -0.002 [-0.038, 0.034] |
| random | random forest | +0.123 [0.085, 0.162] | +0.105 [0.085, 0.124] |
| random | SVC | +0.044 [-0.000, 0.089] | +0.032 [0.009, 0.055] |
| random | SVR | +0.051 [0.009, 0.094] | +0.027 [0.012, 0.042] |
| random | hist. GB | +0.093 [0.054, 0.133] | +0.069 [0.040, 0.098] |

Reading the mechanism (`results/ordinal_logit_coefficients.csv`, odds ratio of a higher grade per +1 SD): alcohol 2.42,
sulphates 1.64, volatile acidity 0.54, total SO2 0.69, chlorides 0.79; the rest are not clearly nonzero. An expert can
read and check these directions.

## Elegance reading
OL has 16 parameters, each readable, trains in about 0.1 s, and under duplicate-free evaluation sits within noise of
RF, SVM and boosting, while using 16 parameters against 72 for multinomial logit at the same score. That is the elegant case.
What stops me calling it settled is the RF gap on random splits and the width of the grouped intervals. Probability
calibration was only checked through log-loss, not reliability curves or interval coverage.

## Limits and choices
- With 1,599 wines and 25 overlapping folds, intervals are wide; the corrected t interval is itself approximate.
- Grouping handles only *exact* duplicate inputs. Near-duplicates (same batch) remain, so the grouped numbers may
  still flatter RF/SVM. A time or producer split is impossible: the file has neither.
- RF untuned and boosting lightly set; a tuned boosting model might do better. RF and SVMs here use the same features
  as OL; no feature engineering for any arm besides the log-input OL variant.
- Cortez et al. used different protocols (10-fold, tolerance accuracy, regression SVM); numbers are not directly
  comparable to theirs and I did not try to match them.
- Ties/odd choices: OL predicts the modal grade (not the expected-value rounding); classes 3 and 8 are tiny (10, 18
  wines), so their predictions are rarely right for any model.
- `choices.md` verdict wording on "does not hold" was clumsy; I applied it as: comparator clearly better (CI above 0
  and difference above the margin). The random split meets that for RF and the grouped split does not.
- No deviations from the frozen design otherwise.

## Reproduce
```
uv sync
uv run python src/fetch.py
uv run python src/run.py        # about 5 min, writes results/folds.csv, results/runs.jsonl
uv run python src/analyze.py    # writes the summary, paired, coefficient and data-fact files
```
Files in `results/`: `folds.csv` (every fold of every model), `summary.csv`, `paired_vs_ordinal_logit.csv`,
`ordinal_logit_coefficients.csv`, `data_facts.txt`, `data_hash.txt`, `runs.jsonl`.
