# Does an Abrams-law model match gradient-boosted trees on concrete strength?

**Verdict: the claim does not hold.** The best few-parameter Abrams-type model (5 parameters) has a cross-validated
RMSE of 7.4–7.8 MPa on unseen mixes. Tuned LightGBM gets 5.4 MPa. The parametric model is 38–45 % worse, and the
bootstrap 95 % interval of that ratio excludes 1 (1.28–1.50 for the best variant). The model is still a useful,
readable description of the trends. It is not "about as good" a predictor.

## Question
Claim: Abrams' law (strength ∝ exp(−B·w/c)) plus a curing-age term predicts compressive strength about as well as
gradient-boosted trees.

**Tolerance, fixed before the first run:** "about as well" means the parametric model's RMSE is within 10 % of tuned
GBT RMSE (ratio ≤ 1.10), judged on mixes the model has not seen.

## Data
UCI ML Repository dataset 165, "Concrete Compressive Strength" (I-Cheng Yeh, 1998). Licence CC BY 4.0, as listed
on the UCI page (not independently re-checked here). `src/fetch.py` downloads the zip with no login and pins its
sha256 in `data/SHA256.txt` (`dad85d14…c9a7`). It has 1,030 rows and no missing values. The 7 mix components are
cement, slag, fly ash, water, superplasticiser, coarse and fine aggregate, in kg/m³. Age ranges 1–365 days
(14 distinct values). The target is strength in MPa (mean 35.8, sd 16.7).

Only 428 distinct mixes (identical 7-component vectors) produce the 1,030 rows, because most mixes were measured at
several ages. 25 rows are exact duplicates; I kept them (no principled reason to drop them).

## Method
Everything is in `src/run.py`. Run `uv run python src/fetch.py` and then `uv run python src/run.py`. It takes about
85 s of single-thread compute.

**Parametric models** (least squares on MPa, bounded parameters, 4 starts):

| name | form | params |
|---|---|---|
| M0 | `A·exp(−B·w/c)·age^k` (the claim, literally) | 3 |
| M1 | M0 with `c` replaced by effective binder `c + a·slag + b·flyash` | 5 |
| M2 | M1 with `exp(+g·SP/binder)` for the superplasticiser | 6 |
| M1_logage | M1 with `(1 + k·ln(age/28))` age term | 5 |
| M1_satage | M1 with `age/(age+τ)` age term | 5 |

I added M1–M2 because plain cement-only Abrams ignores slag and fly ash, which are 2 of the 7 components. I wanted
the claim to get a fair chance.

**Baselines:** a mean predictor, log-linear regressions (ln y on w/c and ln age, 3 parameters; and on all
components, 9 parameters), random forest (300 trees), and LightGBM. LightGBM picks 1 of 4 configurations by inner
3-fold CV inside each training fold. I also ran M2 plus a LightGBM fitted to M2's residuals, to see what the
parametric form leaves unexplained.

**Evaluation:** 5×5 repeated CV. The main scheme is **grouped by mix**: all ages of one mix are in the same fold,
so the test mix is new. This is the question a practitioner asks ("what will a new recipe reach?"). The secondary
scheme is plain random-row CV, which shows the leakage effect. Metrics are RMSE, MAE and R², averaged over the 5
repeats. **Uncertainty:** 95 % bootstrap over mixes (2,000 resamples) of the pooled out-of-fold errors, including the
paired RMSE ratio against tuned LightGBM. Column `rmse_sd_over_repeats` is the spread across CV repeats only. It
understates the real uncertainty and is shown only for reference.

**Parameter recovery:** I simulated data from M1 with known parameters and 1 MPa noise on the real design matrix. The
fit recovers all 5 parameters within 1.1 % relative error (`results/param_recovery.csv`). The fitting code is
sound, so the gap below is not an optimiser failure.

## Results (grouped-by-mix CV; `results/cv_grouped.csv`)

| model | params | RMSE MPa [95 % CI] | MAE | R² | RMSE ratio vs GBT [95 % CI] |
|---|---|---|---|---|---|
| mean | 1 | 16.75 [15.7, 17.9] | 13.5 | −0.01 | 3.12 |
| log-linear w/c + ln age | 3 | 12.13 [11.1, 13.2] | 9.2 | 0.47 | 2.26 |
| **M0 Abrams (cement only)** | 3 | 11.19 [10.4, 12.0] | 9.0 | 0.55 | 2.09 [1.90, 2.30] |
| log-linear, all components | 9 | 8.93 [8.2, 9.6] | 6.4 | 0.71 | 1.66 |
| M1 binder | 5 | 7.76 [7.2, 8.4] | 6.0 | 0.78 | 1.45 [1.34, 1.56] |
| M2 binder + SP | 6 | 7.77 [7.2, 8.3] | 6.0 | 0.78 | 1.45 [1.34, 1.56] |
| M1 satage | 5 | 7.67 [7.1, 8.2] | 6.1 | 0.79 | 1.43 [1.32, 1.55] |
| **M1 logage (best parametric)** | 5 | 7.42 [6.9, 8.0] | 5.8 | 0.80 | 1.38 [1.28, 1.50] |
| random forest | – | 5.89 [5.3, 6.4] | 4.3 | 0.88 | 1.10 [1.04, 1.16] |
| **LightGBM (tuned)** | – | 5.37 [4.9, 5.8] | 3.9 | 0.90 | 1.00 |
| M2 + GBT on residuals | – | 5.07 [4.5, 5.7] | 3.5 | 0.91 | 0.95 [0.89, 1.01] |

Random-row CV (`results/cv_random.csv`) gives LightGBM 4.09 MPa and M1 7.67 MPa. Trees gain about 1.3 MPa from
seeing sibling ages of the same mix, while the parametric models do not gain. Random-row CV therefore flatters GBT
(ratio 1.88 for M1), and I use grouped CV as the primary result.

By age (`results/rmse_by_age_grouped.csv`, grouped CV, RMSE in MPa):

| model | age ≤ 7 | 14–28 | > 28 |
|---|---|---|---|
| M0 | 9.7 | 10.5 | 13.4 |
| M1 | 6.8 | 7.4 | 9.1 |
| LightGBM | 4.9 | 5.4 | 5.6 |

The gap is largest at late ages, where a single power-law or log age term does not capture the slag and fly-ash
strength gain that varies by mix.

Fitted M1 on all data (descriptive only): `A=58.3, B=2.47, k=0.22`, slag efficiency `a=0.82` and fly-ash efficiency
`b=0.66`. These are plausible: the pozzolans count for less than cement. M1's error is about 7.6 MPa even on the
training data (`full_data_fits` in `results/summary.json`), so the shortfall is **bias from the functional form, not
variance**. More data would not close it.

## What the numbers say
1. Literal Abrams plus age (M0) is poor: RMSE 11.2 MPa, R² 0.55, barely better than a log-linear fit.
2. Letting slag and fly ash enter the binder cuts error by about 30 %. This is the main real gain from domain
   structure.
3. Even then, the parametric model sits about 40 % above GBT, far outside the 10 % tolerance. Its lower CI bound is
   1.28.
4. Trees capture mix × age interactions that the product form omits. A cheap hybrid (parametric trend plus GBT on
   residuals) is the best model here, though its edge over GBT alone (ratio 0.95, CI 0.89–1.01) is not
   significant.

## Limits and choices (made unattended)
- One dataset from one lab. 428 mixes, so the mix-level sample size is small. The CIs only resample mixes within
  this dataset. They do not cover other labs, materials or the age range beyond 365 days.
- Grouping by identical 7-component vectors is my choice. Near-identical mixes (e.g. a small tweak in water) may
  still leak across folds, which would favour GBT slightly.
- The GBT tuning grid is small (4 configurations). More tuning might help GBT a little. It cannot weaken the
  conclusion, because the parametric models are far from the tolerance.
- I tried 5 parametric variants (age terms, binder, SP). Other Abrams-like forms (e.g. aggregate terms, a
  mix-specific age exponent) might narrow the gap. They would also add parameters and move away from the claim's
  "few-parameter" form. The result is conditional on the forms tested.
- Strength is fitted on the MPa scale (the judged metric), not the log scale.
- The verdict is about predictive accuracy only. The Abrams-type model remains the more interpretable and extrapolable
  of the two.

**Verdict: does not hold.** On unseen mixes the best few-parameter Abrams + age model misses the 10 % tolerance by a
wide margin (RMSE 7.4 vs 5.4 MPa, ratio 1.38, 95 % CI 1.28–1.50). Mix-aware GBT is clearly more accurate. The law is
worth keeping as the trend component of a hybrid, not as a stand-alone replacement.

## Files
- `src/fetch.py`: data download and hash check. `src/run.py`: all models, CV, bootstrap, recovery test.
- `results/cv_grouped.csv`, `cv_random.csv`: full metrics tables. `rmse_by_age_grouped.csv`, `param_recovery.csv`,
  `summary.json` (data facts, fitted parameters, timing).
