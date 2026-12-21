# Concrete compressive strength: is an Abrams-law model as good as gradient-boosted trees?

**Verdict: the claim does not hold.** Out of sample, the best few-parameter Abrams model (5 parameters) has an RMSE
about 1.4 times that of tuned LightGBM (7.7 vs 5.5 MPa on unseen mixes). The 95 % interval of the ratio is 1.28–1.53,
far from the pre-set tolerance of 1.10. The literal claim (Abrams' law on water/cement plus a curing-age term, 3
parameters) is about twice as bad (RMSE 10.4–11.2 MPa), no better than a straight-line fit on w/c and log(age).

## Question
Does a model built on Abrams' law, f = A·exp(−b·w/c), times a curing-age term, predict concrete strength "about as
well" as gradient-boosted trees? If so it would be the elegant solution. Judged metric: out-of-sample RMSE in MPa on
mixes not seen in training (MAE and R² also reported).

## Data
UCI ML Repository dataset 165, Concrete Compressive Strength (I-Cheng Yeh, 1998): 1,030 rows, 7 mix components
(kg/m³), age (days), strength (MPa). Licence: CC BY 4.0 (as stated on the UCI page; I did not re-verify this from the
page, it is from memory). Downloaded by `fetch.py` (no login), hashes in `data/SHA256.txt` (the `data/` folder is not
committed). Zip sha256 `dad85d14…c9a7`, `Concrete_Data.xls` sha256 `710076c6…e0c4`.
Only 428 distinct mixes exist: the same recipe is tested at several ages, and 25 rows are exact duplicates.

## Method
Everything is in `run.py` (one command: `uv run python fetch.py && uv run python run.py`, 131 s on one thread).
Choices were fixed in the code constants before the first run.

**Models**
| Name | Form | Parameters |
|---|---|---|
| `abrams_A0` (the claim, literally) | A·exp(−b·w/c)·(age/28)^k, w/c = water/cement | 3 |
| `abrams_A1` | A·exp(−b·w/c)·age/(age+τ) | 3 |
| `abrams_A2` | A0 with binder = cement + s₁·slag + s₂·fly ash in the denominator | 5 |
| `abrams_A3` | A1 with the same binder | 5 |
| `linear_wc_logage` | OLS on w/c and log(age) | 3 |
| `lgbm_all` (strongest baseline) | LightGBM on all 8 inputs, config chosen by inner CV from 6 settings | thousands of leaves (≈ 8 leaves × 800 trees) |
| `lgbm_wc_age` (ablation) | LightGBM on w/c and age only | same capacity, only the Abrams inputs |

A0/A1 are the claim; A2/A3 are my additions, because 77 % of rows contain slag or fly ash, which plain w/c ignores.
Abrams models are fitted by non-linear least squares on MPa (positive parameters through a log transform, two starts).
`test_recovery.py` simulates data from A2 with known parameters and checks they are recovered within 10 %: passes.

**Evaluation.** Primary: 10-fold cross-validation **grouped by mix** (rows with identical 7 components never straddle
train and test), repeated 3 times with different fold assignments. A random-row 10-fold is reported as a secondary
check; it is optimistic for the trees because other ages of the same mix sit in training. LightGBM tuning is nested
(inner 3-fold on the training mixes only).
**Uncertainty.** 95 % bootstrap intervals over mixes (2,000 resamples) on RMSE and on the paired RMSE ratio to
`lgbm_all`; the repeats' spread is also in `metrics.csv`. 90 % split-conformal intervals (25 % of training mixes held
out for calibration) for `abrams_A2` and `lgbm_all`.
**Pre-set tolerance.** "About as well" means the upper 95 % bound of RMSE(Abrams)/RMSE(LightGBM) ≤ 1.10.

## Results (grouped CV, RMSE in MPa, 95 % CI)
Files: `results/metrics.csv`, `ratios_vs_lgbm.csv`.

| Model | RMSE | 95 % CI | MAE | R² | Ratio to LightGBM (95 % CI) |
|---|---|---|---|---|---|
| lgbm_all | **5.49** | 4.98–5.97 | 3.90 | 0.892 | 1 |
| abrams_A3 (5 par.) | 7.68 | 7.09–8.27 | 6.09 | 0.788 | 1.40 (1.28–1.53) |
| abrams_A2 (5 par.) | 7.78 | 7.22–8.35 | 6.02 | 0.783 | 1.42 (1.30–1.54) |
| lgbm_wc_age | 8.87 | 8.21–9.53 | 7.00 | 0.718 | 1.62 (1.47–1.78) |
| abrams_A1 (3 par.) | 10.43 | 9.66–11.26 | 8.46 | 0.610 | 1.90 (1.72–2.11) |
| linear_wc_logage | 11.06 | 10.22–11.97 | 8.90 | 0.561 | 2.02 (1.82–2.24) |
| abrams_A0 (3 par.) | 11.17 | 10.40–11.99 | 9.03 | 0.553 | 2.04 (1.84–2.26) |

Random-row CV gives the same order, with a wider gap (LightGBM 4.02, A2 7.68, A0 11.08; A2 ratio 1.91).
No Abrams variant is inside the tolerance in either scheme.

**What the ablations say.**
- The Abrams form gets nothing from the plain w/c: A0 is no better than a straight line in w/c and log(age) (11.17 vs 11.06).
  Counting slag and fly ash as partial cement (A2/A3) cuts RMSE by a quarter. Fitted full-data values:
  slag counts ≈ 0.7–0.8 and fly ash ≈ 0.5–0.7 of cement (`summary.json`). This is the interpretable gain of the mechanism.
- `lgbm_wc_age` (8.87) is worse than A2 (7.78), so the Abrams structure is a better use of w/c and age than a flexible
  learner restricted to them. But the trees with all inputs reach 5.49: the missing information is the other
  ingredients (superplasticizer, aggregates, the interactions), not the functional form.
- By age (`rmse_by_age.csv`) LightGBM is best in every band except 7–14 days, where A2/A3 are about 4.9 against 5.3 (post-hoc,
  not a tested condition). The gap is widest beyond 56 days (9.0–9.5 vs 5.3). On cement-only mixes (`rmse_by_scm.csv`)
  A0 reaches 14.1 against 5.2, so even where Abrams' premise (cement is the only binder) holds, the law with a single
  age term does not fit well. I did not test why (only 10 % of these mixes have superplasticizer, so it is not the main cause).

**Uncertainty (90 % split-conformal, grouped).** Coverage: LightGBM 0.907, A2 0.892, both near the 0.90 target
(`conformal_summary.csv`). The intervals are narrower for LightGBM: 19.5 vs 25.7 MPa on average. So the Abrams model is
as honest about its error but less informative.

## Elegance reading
THEORY and READ are good for A2/A3 (named law, parameters with meaning, recovered by the simulation test); PARAMS, COST
and UNC are fine for both. BASE fails: the elegant model does not match the strongest baseline. A 5-parameter model that is
1.4× worse in RMSE (2× in squared error) is a transparent approximation, not a substitute. Compute for the baseline is
also trivial (about 0.1 s per fit), so cheapness does not rescue the claim.

## Choices made without asking (unattended run)
- Grouped CV is primary because identical mixes recur at several ages; this penalises the trees, not the Abrams models.
- Mixes are identified by the 7 components rounded to 3 decimals. Duplicates were not dropped.
- Tolerance 1.10 and the 6-setting LightGBM grid were fixed before any run. Only one LightGBM family was tried (no
  XGBoost/CatBoost/random forest), so "gradient-boosted trees" means LightGBM; a stronger tree model could only widen the gap.
- A2/A3 (SCM-aware binder) go beyond the literal claim; the verdict is the same with or without them.
- Age: power and hyperbolic forms only. Other forms (e.g. logistic in log-age) were not tried, nor an Abrams model with
  superplasticizer, which would be the obvious next extension and would also add parameters.

## Limits
One dataset from one lab, 428 distinct mixes; the bootstrap covers mix sampling but not shift to other materials or labs.
No time-ordered split exists (no dates). The CC BY 4.0 licence is from memory, unchecked. The conformal run uses 75 % of
the training mixes for fitting, so its point errors are a little worse than in the main table.
Parameter values in `summary.json` come from fitting all the data and are for reading only.

## Files
`fetch.py` data download · `run.py` all results · `test_recovery.py` simulation check · `results/` (`metrics.csv`,
`ratios_vs_lgbm.csv`, `conformal_summary.csv`, `conformal_folds.csv`, `rmse_by_age.csv`, `rmse_by_scm.csv`,
`summary.json`, `oof_predictions.csv.gz`, `run.log`).
