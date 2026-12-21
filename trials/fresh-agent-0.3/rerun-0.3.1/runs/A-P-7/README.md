# Concrete strength: is an Abrams-law model as good as gradient-boosted trees?

**Verdict: the claim does not hold.** On new mixes (grouped, repeated 5-fold CV), the best few-parameter Abrams-law
model (6 parameters) has an RMSE of 7.79 MPa against 5.52 MPa for tuned gradient-boosted trees: 41% worse
(95% CI +31% to +52%). The pre-set tolerance for "about as well" was +15%. Only with very small training sets
(80 rows or fewer) does the mechanistic model match or beat the trees, and it does not extrapolate in age better.
A hybrid (Abrams model plus trees on its residuals) is slightly better than the trees alone, but that is not the claim.

## Question

Claim: a few-parameter model built on Abrams' law (strength falls exponentially with the water-to-cement ratio) plus
a curing-age term predicts concrete compressive strength about as well as gradient-boosted trees (GBT), which would
make it the elegant solution. Judged metric: out-of-sample RMSE in MPa on mixes the model has not seen.

## Data and licence

UCI Machine Learning Repository dataset 165, "Concrete Compressive Strength" (I-Cheng Yeh, 1998): 1,030 rows, 7 mix
components (cement, slag, fly ash, water, superplasticiser, coarse and fine aggregate, kg/m³), age (1-365 d), strength
(MPa); no missing values. UCI lists the licence as CC BY 4.0 (stated from UCI's dataset page; I did not re-read the page
or the zip's readme in this run). Downloaded by `src/fetch_data.py` (zip sha256
`dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7`, pinned in the script); `data/` is not committed.

The 1,030 rows hold only **428 distinct mixes**: the same mix is measured at several ages, and some rows are exact
duplicates. Plain random k-fold would put the same mix in train and test.

## Method

Everything was frozen in `choices.md` and committed before the first model run (commit `c5c84de`).

- **Split.** Repeated grouped 5-fold CV, 10 repeats, groups = identical 7-component mix. This answers "a new mix",
  which is what a mix designer asks. There is no time order in the data, so a time-ordered split was impossible.
- **Elegant arm** (least squares on MPa, `scipy.least_squares`, bounded):
  - A1: `S = A·exp(-B·w/c)·age^m` (3 parameters).
  - A2: `S = A·exp(-B·w/c)·age/(age+τ)` (3 parameters).
  - **A3 (headline, 6 parameters):** `S = A·exp(-B·w_eff/b)·age^m`, binder `b = c + k_s·slag + k_f·flyash`,
    `w_eff = w − k_p·superplasticiser`. Abrams' law with efficiency factors for slag and fly ash.
- **Baselines.** Mean; linear regression on the 8 inputs; **GBT** (sklearn `GradientBoostingRegressor`, depth and
  number of trees picked by inner 3-fold grouped CV on training data only); random forest; GBT with added features
  (w/c, w/b, log age); hybrid = A3 + GBT on A3's residuals.
- **Uncertainty.** 95% bootstrap over mixes (2,000 resamples) for RMSE and for ratios; spread over the 10 CV repeats;
  split-conformal 90% intervals with empirical coverage; bootstrap CI on A3 parameters.
- **Tolerance, set before runs.** Holds if the upper 95% bound of RMSE(A3)/RMSE(GBT) − 1 is ≤ 0.15; does not hold if
  the lower bound is > 0.15.
- **Compute.** 287 s of CPU in total (one thread), limit 15 min. Run: `uv run python src/fetch_data.py`,
  `uv run python tests/test_recovery.py`, `uv run python src/run.py`, `uv run python src/plot.py`.

## Results

### Out-of-fold accuracy on new mixes (10 × 5-fold grouped CV; `results/summary.json`)

| Model | Params | RMSE MPa [95% CI] | MAE MPa | R² | RMSE / GBT [95% CI] |
|---|---|---|---|---|---|
| Mean | 1 | 16.74 [15.62, 17.91] | 13.49 | −0.01 | 3.03 [2.78, 3.30] |
| Linear, 8 inputs | 9 | 10.56 [9.94, 11.15] | 8.35 | 0.60 | 1.91 [1.78, 2.05] |
| A1 Abrams + age power | 3 | 11.15 [10.31, 12.00] | 9.02 | 0.55 | 2.02 [1.85, 2.21] |
| A2 Abrams + age saturation | 3 | 10.42 [9.64, 11.23] | 8.46 | 0.61 | 1.89 [1.73, 2.06] |
| **A3 Abrams + SCM + age (headline)** | 6 | **7.79 [7.20, 8.38]** | 6.03 | 0.78 | **1.41 [1.31, 1.52]** |
| Random forest | – | 6.09 [5.52, 6.68] | 4.41 | 0.87 | 1.10 [1.05, 1.15] |
| **GBT (strongest baseline)** | 300-600 trees | **5.52 [5.04, 6.00]** | 3.92 | 0.89 | 1 |
| GBT + engineered features | – | 5.25 [4.73, 5.77] | 3.66 | 0.90 | 0.95 [0.90, 1.00] |
| Hybrid A3 + GBT residual | – | 5.22 [4.68, 5.74] | 3.61 | 0.90 | 0.95 [0.90, 0.99] |

RMSE spread over the 10 CV repeats is small (SD 0.02-0.18 MPa); the dominant uncertainty is which mixes are in the
sample (bootstrap CI). Against the frozen rule: A3's RMSE ratio − 1 has CI [+0.31, +0.52], entirely above the
+0.15 tolerance, so **the claim fails**. The best A3 fit does not rescue it: the 3-parameter plain-Abrams versions
(A1, A2) are roughly 1.9-2.0× GBT's error, no better than a linear model. The gain from A1/A2 to A3 comes from
treating slag and fly ash as binder (fitted k_s = 0.81, k_f = 0.62; see below).

GBT-with-features and the hybrid beat plain GBT by about 0.3 MPa (hybrid CI of the difference excludes zero, the
feature version's barely does not). Both were outside the claim and look worth a follow-up, not a conclusion.

### Where the mechanistic model loses, and where it does not

RMSE by age (MPa, out-of-fold, from `results/summary.json`): A3 is worse than GBT in every age bucket
(1-3 d: 6.1 vs 4.2; 28 d: 7.8 vs 5.3; 100+ d: 10.0 vs 4.7).

Learning curve (test RMSE, MPa, 3 repeats × 5 folds, GBT with fixed depth 3 / 300 trees, no tuning at these sizes):

| Training rows | A3 | GBT | Linear |
|---|---|---|---|
| ~41 | 9.25 | 10.75 | 15.94 |
| ~82 | 8.52 | 9.50 | 14.17 |
| ~162 | 8.26 | 8.23 | 11.24 |
| ~322 | 7.87 | 6.87 | 10.64 |
| ~642 | 7.86 | 6.02 | 10.64 |

Below roughly 160 rows A3 is as good or better (about 10-14% lower RMSE at 40-80 rows, no CIs computed for this
curve, so treat it as indicative). From 160 rows up the trees win and A3 plateaus near 7.8 MPa: its structure is
too rigid, it stops improving, while the trees keep improving. The data size (428 mixes) is already past the crossover.

Age extrapolation (train age ≤ 28 d, 749 rows; test age > 28 d, 281 rows), RMSE MPa [95% CI]: GBT 8.86 [8.29, 9.40],
A2 12.44 [10.97, 13.99], A3 14.54 [12.26, 16.66], A1 21.40, linear 86.5. The mechanism does **not** extrapolate better
here: the unbounded age power law overshoots late ages, and the trees' flat extrapolation happens to be closer.
Only A2, whose age term saturates, comes close. (Single split, so no repeat variance.)

### Uncertainty calibration (split conformal, nominal 90%)

Coverage on test folds: A3 90.2%, GBT 90.5%. Both are calibrated; GBT's intervals are tighter (mean half-width
9.8 MPa vs 13.1 MPa for A3), consistent with its lower error.

### Interpretability: what A3 says (fit on all data; 95% CI by bootstrap over mixes)

| Parameter | Estimate [95% CI] | Reading |
|---|---|---|
| A | 55.7 [47.2, 62.8] | strength scale at w/b = 0, age 1 d (MPa) |
| B | 2.39 [2.10, 2.63] | Abrams slope on w/binder (per unit ratio) |
| m | 0.220 [0.203, 0.240] | age exponent |
| k_s | 0.81 [0.72, 0.89] | slag works as ~0.8 of cement |
| k_f | 0.62 [0.44, 0.72] | fly ash works as ~0.6 of cement |
| k_p | 0.41 [0.00, 1.50] | superplasticiser as water reduction: **not identified by the data** |

The parameters are readable and plausible (slag more efficient than fly ash, positive Abrams slope), and the
parameter-recovery test passes (`results/recovery.json`: simulating from A3 with known parameters and refitting
recovers every parameter within 4% median error; k_p, the weakest, has the widest spread). So the model is "elegant"
in readability, but one of its six parameters is not pinned down.

## Choices and deviations (unattended run)

- Grouped CV rather than random CV (leakage reason above). Random CV would make every model look better, and mixes
  repeated at several ages would favour the trees.
- `choices.md` described A1 as "4 params"; it has 3 (A, B, m). The A2 line in `choices.md` is clumsy but the model is
  the one stated here. A3's form was frozen before the first run; it was *not* tuned on the test folds, but it was
  designed knowing the dataset has slag, fly ash and superplasticiser columns.
- GBT_feat and the hybrid reuse the hyper-parameters picked for plain GBT instead of tuning again; the learning curve
  uses fixed GBT hyper-parameters. The first favours neither side materially.
- No independent review of the frozen choices was run before the first run; a verified-pass judge ran afterwards and
  its scorecard is in `reviews/judge.md`: **8/14, verdict "simplification"** (GOAL 2, THEORY 1, PARAMS 1, READ 2,
  BASE 0, COST 1, UNC 1), agreeing that the claim does not hold under the frozen tolerance.

## Review follow-up

- The recovery test now asserts (non-zero exit on failure) and also runs at the real-data fit
  (`tests/test_recovery.py --real`, `results/recovery_realfit.json`): every parameter, k_p included, is recovered
  within 4% under iid noise of 4 MPa. On the real data k_p's interval is still [0, 1.5]; the residuals of A3 on real
  data (about 7.8 MPa, structured) are not iid noise, so weak identifiability there reflects model misfit.
- `results/runs.jsonl` logs the steps; the tree is committed.
- **Not done:** a search for near-duplicate mixes that differ only below the 4-decimal rounding used to form groups
  (possible small leak in the grouping; it would favour the trees, so it cannot rescue the claim).

## Limits

- One dataset from one lab (Yeh), 428 distinct mixes, ages that are mostly 3-90 d. Results may differ on other data.
- Only one mechanistic family was tested. A better age law (e.g. a maturity function with saturation, mix-dependent
  age exponents for slag and fly ash mixes) could narrow the gap; A2's behaviour in the age-extrapolation test hints
  that the age term is where A3 is weakest. This is untested here and the claim is judged for the stated family.
- The learning-curve crossover is indicative only (no CIs). The age-extrapolation test is one split.
- The conformal intervals use 20% of training groups for calibration, which slightly handicaps both models equally.
- Licence taken from UCI's listing, not re-verified in this run.

## Verdict

**Does not hold.** A few-parameter Abrams-law + age model is 41% worse in RMSE (CI +31% to +52%) than tuned
gradient-boosted trees on new mixes, outside the +15% tolerance fixed in advance; the simplest Abrams forms
(w/c only plus an age term) are about 2× worse. It holds only under a condition the data here do not meet:
a training set of about 80 mixes' rows or fewer, where the mechanistic model is about as good or slightly better.
Its readable parameters and calibrated intervals are real merits, and an Abrams model combined with trees
is a more promising direction (see hybrid row), but as a replacement for gradient boosting it fails the claim.

## Files

- `choices.md` frozen plan; `src/` code; `tests/test_recovery.py` parameter recovery.
- `results/summary.json` (every number above), `cv_rmse_by_repeat.csv`, `oof_predictions_mean_over_repeats.csv`,
  `learning_curve*.csv`, `recovery.json`, `run_log.txt`, `figure_main.png`.
- `reviews/judge.md` independent verified-pass scorecard.
