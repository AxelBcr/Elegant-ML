# Concrete compressive strength: is Abrams' law plus an age term as good as gradient-boosted trees?

**Verdict: the claim does not hold.** On 1,030 mixes, the 3-parameter Abrams models have an out-of-sample RMSE of
10.4-11.2 MPa. Gradient-boosted trees reach 5.5-5.7 MPa, so the Abrams models have about 1.9-2.0 times the error. The
best Abrams-style model I built has 6 parameters and still has 1.4 times the error. Both gaps are far outside the
+10% tolerance fixed before the runs. Details and conditions are in the Verdict section.

## Question
Does a few-parameter mechanistic model, built on Abrams' law `S = A·exp(-B·w/c)` plus a curing-age term, predict the
compressive strength of concrete (MPa) about as well as gradient-boosted trees? "About as well" was fixed in
`choices.md` before any run: the 95% CI upper bound of RMSE(Abrams) / RMSE(GBT) must be at most 1.10. Judged metric: RMSE in MPa, out of sample.

## Data and licence
UCI ML Repository dataset 165, "Concrete Compressive Strength" (I-Cheng Yeh, 1998). It has 1,030 rows with 8 inputs
(cement, slag, fly ash, water, superplasticizer, coarse and fine aggregate in kg/m³, and age in days) and strength in
MPa. The licence is CC BY 4.0 (as listed on the UCI page; I did not re-verify it offline). `fetch.py` downloads the zip
without login and prints SHA-256 hashes. The `.xls` hash is `710076c6...d8e0c4` (full value in `results/meta.json`).
Data are not committed. Age ranges from 1 to 365 days; 428 distinct mixes, since many mixes were measured at several ages.

## Method
Choices made unattended (all recorded in `choices.md`, committed before the first run):
- **Cross-validation.** Primary is 5-fold GroupKFold, where the group is the identical 7-component mix. It predicts
  *new mixes*, which is what a mix designer needs. Plain random KFold is also reported, because the literature uses it
  and it lets the same mix at another age into training. 10 repeats each, and all models share the same folds.
- **Abrams models** (fitted by bounded multi-start least squares in MPa units):
  - A1: `a·exp(-b·w/c)·age^g` (3 parameters).
  - A2: `a·exp(-b·w/c)·age/(age+τ)` (3 parameters).
  - A3: A2 with an effective binder `c + k1·slag + k2·ash` in place of `c`, times `exp(h·sp/10)` (6 parameters). This is my
    extension beyond plain Abrams, added to give the claim its best chance.
- **Baselines.** The mean; OLS on the raw 8 inputs; OLS on `[w/c, log age, slag/c, ash/c, sp/c]`; LightGBM, XGBoost and sklearn
  HistGradientBoosting with fixed preset hyperparameters; LightGBM tuned by inner 3-fold grid search (3 repeats only, for
  compute). The tuned model did not beat the preset one (5.72 vs 5.47 MPa, group CV), so the preset LightGBM is the reference.
- **Uncertainty.** Out-of-fold squared errors are averaged over repeats and bootstrapped over the 428 mixes (2,000 resamples,
  95% percentile CI). Ratio CIs use the same resamples for both models (paired).
- **Parameter recovery.** A2 was fitted to simulated data (true a, b, τ = 110, 1.1, 12; noise sd 4 MPa; real inputs) and
  recovered 109.3, 1.10, 11.6 (`results/meta.json`).
- Compute: 176 s on one thread.

## Results
Out-of-fold RMSE in MPa (`results/summary.csv`). Brackets are the 95% group-bootstrap CI.

| Model | Params | RMSE, new mixes (primary) | RMSE, random KFold | R² (new mixes) |
|---|---|---|---|---|
| Mean | 1 | 16.73 [15.63, 17.96] | 16.72 | -0.00 |
| OLS, raw inputs | 9 | 10.51 [9.90, 11.12] | 10.49 | 0.60 |
| Abrams A1 (power age) | 3 | 11.17 [10.38, 12.03] | 11.09 | 0.55 |
| Abrams A2 (hyperbolic age) | 3 | 10.44 [9.67, 11.28] | 10.36 | 0.61 |
| OLS, `w/c`, log age, SCM/c, sp/c | 6 | 8.41 [7.72, 9.09] | 8.32 | 0.75 |
| Abrams A3 (+SCM, sp) | 6 | 7.70 [7.10, 8.28] | 7.60 | 0.79 |
| HistGradientBoosting | many | 5.68 [5.17, 6.18] | 4.19 | 0.88 |
| XGBoost | many | 5.51 [5.01, 5.98] | 4.10 | 0.89 |
| **LightGBM** | many | **5.47 [4.98, 5.94]** | **4.05** | **0.89** |

Paired RMSE ratio, Abrams / LightGBM, new mixes (`results/ratios.csv`). The tolerance was ≤ 1.10.

| Model | Ratio [95% CI] |
|---|---|
| A1 | 2.04 [1.86, 2.24] |
| A2 | 1.91 [1.74, 2.09] |
| A3 | 1.41 [1.29, 1.53] |

Ratios against XGBoost, HistGradientBoosting and tuned LightGBM are within a few percent of these, and no CI lower bound comes near 1.10.

Observations:
- Spread across CV repeats is small (RMSE sd 0.03-0.14 MPa). The uncertainty that matters is the mix sampling, shown by the bootstrap CIs.
- Leakage inflates the trees, not the Abrams models. Random KFold gives LightGBM 4.05 MPa against 5.47 for new mixes, a 26% optimistic
  bias from duplicate mixes. Abrams models barely change (10.44 to 10.36). Under random KFold the gap widens to a ratio of 2.56 for A2.
- Errors by age (`results/error_by_age.csv`): A2 is worst at old ages (12.1 MPa for age > 60 days against 5.1 for LightGBM) and
  at 3-7 days. A single curing curve shape shared by all mixes is the main structural miss.
- The pure Abrams form is not the best few-parameter model. A 6-parameter linear model in `w/c` and `log age`
  (8.41) beats the 3-parameter exponential models (10.44) because it carries SCM and superplasticizer terms.
  Most of what separates A2 from A3 is the added mix terms, not the exponential shape (I did not run an ablation that isolates the exponential).
- A3's fitted `h` (superplasticizer) is about 0, and its water-to-binder slope is 2.24. The fit is readable: slag counts as 0.73 and fly ash as
  0.50 of a cement unit, and the age half-saturation is about 6 days. Plain A2 gives `b = 0.97` and `τ = 5.7` days.
  These are descriptive full-data fits and carry no CIs.

## Limits
- GBT hyperparameters are presets and one inner-tuned variant. A heavier search could improve them slightly. It cannot close a 1.4-2x gap.
- Group CV treats identical 7-component rows as one mix. Near-duplicate mixes with slightly different recipes still leak a bit, so the new-mix RMSE is still somewhat optimistic for the trees.
- Only point predictions were evaluated. No calibrated prediction intervals were built, so the UNC criterion is untested here.
- Parameter-recovery was tested for A2 only, on one simulated draw.
- The Abrams-family forms (exponential in w/c, one shared age curve) are my reading of "Abrams' law plus an age term".
  Other age terms (for example a log-age or mix-dependent maturity curve) could do better.
  A 3-parameter model that does as well as A3 is unlikely, since the gaps by age and the SCM terms point to missing structure, but I did not test one.
- The data are one lab's 1990s mixes, with no information on cement type or testing protocol.

## Verdict
**Does not hold.** The tolerance was fixed beforehand at an RMSE ratio of at most 1.10. The 3-parameter Abrams models score
1.9-2.0 times the GBT error, with a CI lower bound of 1.66 (A2 vs tuned LightGBM, the lowest of all). The 6-parameter extension
scores 1.41 [1.29, 1.53]. The claim could hold only under conditions this data does not meet, for example a very small training
set or extrapolation outside the sampled mix space, where trees cannot extrapolate. I did not test either. Abrams' law is
still the most readable model here, and A3 is the best low-parameter model (RMSE 7.7 against 16.7 for the mean). It is not
"about as well" as boosted trees, so it is not the elegant solution to this prediction problem on this data.

## Reproduce
```
uv sync
uv run python fetch.py
uv run python run.py     # ~3 min, single thread; writes results/
```
Files: `choices.md` (frozen plan), `fetch.py`, `run.py`, `results/summary.csv`, `results/ratios.csv`, `results/runs.jsonl`
(per-fold RMSE/MAE), `results/error_by_age.csv`, `results/meta.json`.
