# Does an Abrams-law model match gradient-boosted trees on concrete strength?

**Verdict: not reproduced. The claim does not hold.** Under grouped CV the 5-parameter Abrams model has an RMSE 1.31 times that of tuned LightGBM (95% interval 1.22-1.40). Under shuffled-row CV the ratio is 1.78 (1.64-1.95). The pre-set "about as well" margin was 1.10, and both lower bounds are above it. The 3-parameter pure Abrams model is worse still. Elegance score: BASE = 0, so the label is **"simplification"**, whatever the total.

All numbers below come from `results/summary.md` and `results/results.json` (written by `src/run.py`, `src/summarize.py`). `PLAN.md` was committed before the first model run; its pre-run revision after plan review is appended inside it.

## Question
Abrams' law says strength falls exponentially with the water/cement ratio. Does that law plus a curing-age term predict compressive strength about as well as gradient-boosted trees?

## Data and licence
- UCI Machine Learning Repository dataset 165, "Concrete Compressive Strength" (I-C. Yeh, 1998). Licence: CC BY 4.0, as stated on the UCI page.
- URL: https://archive.ics.uci.edu/static/public/165/data.csv; sha256 `8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af` (`results/screening.json`). Public, no login. Real measured data, not simulated.
- Screening (no model fit): 1030 rows, 9 columns, 0 missing cells, 25 exact duplicate rows, ages 1 to 365 days, no zero cement or water.
- **Leakage risk found:** the 1030 rows are only **427 distinct mixes** (same 7 components; `results/screening.json`), and 784 rows belong to mixes seen at two or more ages. Plain random K-fold puts the same mix at another age in the training fold. That is why grouped CV is the primary split.

## Method
- Metric: RMSE in MPa on out-of-fold predictions. MAE, R2 and log-scale RMSE are also reported.
- Splits, both 5-fold with 5 repeats (seeds 0-4), identical folds for all models:
  - **S_group (primary)**: folds grouped by mix. This measures prediction for a new mix.
  - **S_random**: shuffled row folds. This is the usual literature protocol and is optimistic here.
- Models:
  - **Mean**: trivial baseline.
  - **Abrams5 (the claim)**: S = A·exp(-b·W/(Cement + p·Slag + q·FlyAsh))·ln(1 + age/tau). Five parameters; least squares on MPa, 10 random restarts.
  - **Abrams3 (pure Abrams)**: same with W/Cement only; three parameters.
  - **RidgeLog**: ridge on log-strength with log(W/binder), log age, log age squared and the raw components, alpha by RidgeCV, with a smearing back-transform.
  - **LGBM (primary strong baseline)**: LightGBM on the 8 raw features; random search of 15 configs, inner 3-fold CV, search seed = repeat seed.
  - **LGBM_eng**: the same, with W/binder and log(age) added as features.
  - **LGBM_default**: untuned (200 trees, lr 0.1).
- Tuning budget is not equal across model families: 10 restarts for Abrams, a 13-point alpha grid for ridge, 15 configs for LightGBM. Abrams has no hyperparameters to tune, so this is a difference in kind, not a thumb on the scale.
- Uncertainty: cluster bootstrap over the 427 mixes (1000 resamples, percentile intervals) of the out-of-fold squared error averaged over the 5 repeats. It captures sampling variation of mixes, not training-set variation. The SD over repeats is also given. Every interval contains its point estimate (`ratio_in_ci`, `diff_in_ci` are true in all rows of `results/summary.md`).
- Decision rule (fixed in `PLAN.md`): RMSE ratio Abrams/LightGBM with upper 95% bound <= 1.10 means "holds"; lower bound > 1.10 means "does not hold"; otherwise undecided. 5% and 15% margins are reported as sensitivity.

## Results

Primary split, grouped by mix (RMSE in MPa, 95% interval):

| model | RMSE | 95% CI | R2 |
|---|---|---|---|
| Mean | 16.76 | 15.70-18.03 | -0.008 |
| Abrams3 | 10.75 | 9.94-11.56 | 0.586 |
| RidgeLog | 9.05 | 7.91-10.14 | 0.706 |
| **Abrams5** | **7.47** | 6.94-8.03 | 0.800 |
| LGBM_default | 5.89 | 5.35-6.42 | 0.876 |
| **LGBM (tuned)** | **5.71** | 5.24-6.18 | 0.883 |
| LGBM_eng | 5.38 | 4.85-5.89 | 0.896 |

Shuffled-row split: Abrams5 7.36 (6.85-7.88), Abrams3 10.69, RidgeLog 8.67, LGBM 4.13 (3.73-4.55), Mean 16.72.

Key comparisons (RMSE ratio, 95% interval):

| comparison | grouped | shuffled |
|---|---|---|
| Abrams5 / LGBM (claim C1, C2) | 1.308 (1.22-1.40) | 1.782 (1.64-1.95) |
| Abrams3 / LGBM (C3) | 1.881 (1.72-2.05) | 2.589 (2.39-2.82) |
| Abrams5 / LGBM_eng | 1.390 (1.29-1.50) | 1.776 (1.64-1.94) |
| Abrams5 / LGBM_default | 1.269 (1.17-1.37) | 1.711 (1.58-1.87) |
| Abrams5 / RidgeLog (C4) | 0.826 (0.74-0.92) | 0.849 (0.77-0.95) |
| Abrams5 / Mean (C5) | 0.446 (0.42-0.48) | 0.440 (0.41-0.47) |

Absolute gap, grouped: Abrams5 minus LGBM = 1.76 MPa (interval in `results/summary.md`).

Claim decisions: Abrams5 vs LGBM is "does not hold" at margins 5%, 10% and 15% on both splits; the same for Abrams3. The margin choice does not change any label. On log-scale RMSE the ratio Abrams5/LGBM stays above 1 (see `results/summary.md`, "Log-RMSE ratios"), so the ranking does not hinge on the metric.

Other claims:
- **C4**: Abrams5 beats the comparably simple RidgeLog on MPa RMSE (ratio 0.826 and 0.849, intervals exclude 1). On log-scale RMSE this reverses or ties: Abrams5/RidgeLog is 1.041 (0.997-1.084) grouped and 1.053 (1.007-1.098) shuffled, so the advantage over ridge is specific to the MPa metric and driven by high strengths and long ages. Abrams5 is the best of the small models in MPa; it is not the best model.
- **C5**: Abrams5 beats the mean baseline by a wide margin (sanity check passed).
- **C6 parameter stability** (grouped, 25 refits): CV is 0.027 for A, 0.031 for b, 0.097 for tau, 0.034 for p, 0.052 for q. All are below the arbitrary 20% threshold set in the plan. Full-data fit: A = 27.0, b = 2.38, tau = 0.31 days, p = 0.79, q = 0.60. Slag counts for about 0.8 and fly ash for about 0.6 of cement.
- **C7 uncertainty**: the 90% residual-quantile interval covers 0.883 marginally on held-out grouped folds (0.897 shuffled), inside the planned 0.85-0.95 band. By strength tercile (grouped): 0.939 low, 0.956 middle, **0.754 high** (above 41.4 MPa). The fixed-width interval is too narrow exactly where strength is high.
- **Errors by age (grouped)**: Abrams5 RMSE 6.31 MPa at age <= 7 d, 7.26 at 8-28 d, 8.73 beyond 28 d; LGBM 4.87, 5.86, 6.17. Abrams5 is worst at long ages, where the single ln(1+age/tau) curve is too rigid.
- Compute: 152.6 s total, one thread (`results/timing.json`), well under the 15-minute budget.

## Reading the result
Abrams5 captures much of the signal: R2 0.80 against 0.88 for trees under grouped CV, with five stable and readable parameters. But the RMSE is about 1.3 times higher on new mixes and about 1.8 times higher when the same mix appears in training at another age. Trees gain on the shuffled split (RMSE 5.71 to 4.13) because they use the leaked mix; Abrams5 hardly changes (7.47 to 7.36), which also shows it is not leaking. Adding the Abrams features (W/binder, log age) to LightGBM improves it further (5.38 grouped, ratio 1.39). Abrams5 has no hyperparameters to tune, and the gain from adding its two features to the trees suggests the gap comes mostly from rigid model form (one age curve for all mixes, no superplasticiser or aggregate terms). This reading is plausible but not isolated by a dedicated experiment.

## Elegance score (own)
| criterion | score | evidence |
|---|---|---|
| GOAL | 1 | Fits MPa squared error, the task's goal; but high-strength mixes and long ages are predicted poorly. |
| THEORY | 1 | Exponential in W/C is Abrams' law; the ln(age) term and the slag/ash efficiency factors are empirical. |
| PARAMS | 2 | 5 parameters, CV 3-10% over 25 refits, none at a bound. |
| READ | 2 | Each parameter has a physical reading; one line of formula. |
| BASE | 0 | RMSE ratio 1.31 (1.22-1.40) against tuned LightGBM, beyond noise. |
| COST | 2 | Public CC BY data, 153 s of CPU in total. |
| UNC | 1 | Marginal coverage 0.883 against a nominal 0.90, but 0.754 in the high-strength tercile. |

Total 9 of 14 = 64% ("elegant" band), but **BASE = 0, so the verdict is "simplification"**.

## Choices, and limits
- Primary split chosen because of the 427-mix structure found in screening. The verdict is the same on both splits.
- The 10% margin is a judgement; the verdict does not change at 5% or 15%.
- The "Abrams plus age term" is not unique. I fixed ln(1+age/tau) in the plan and did not try other age curves, so a better Abrams-style model may exist; I did not test one. The fitted tau of 0.31 days means the curve is close to ln(age) over the observed range.
- Only exact-same-mix groups were used. Near-duplicate mixes (small changes in one component) can still leak across folds, which would favour the trees. This was not checked, so the grouped ratio of 1.31 may overstate the gap for genuinely new mixes.
- Bootstrap intervals cover mix sampling, not refitting variance. One dataset (Yeh 1998, one lab context); no external validation.
- LightGBM tuning used 15 random configs; I did not test a larger search. LightGBM's untuned default (ratio 1.27 grouped, 1.71 shuffled) already beats Abrams5 beyond the margin, so the verdict does not depend on tuning.
- Post hoc: none beyond the plan's pre-run revision after the independent review (made before any model run). The plan's overall rule ("holds only under conditions" if it holds on one split) was not triggered because the claim fails on both splits. The LightGBM comparator (raw features) was named before running; LGBM_eng is reported as the sensitivity, as planned.
- The plan review (fresh-context subagent) and the changes it led to are recorded in `PLAN.md`, section "Pre-run revision". The agent's transcript is not stored in this folder.

## Independent judge (fresh-context subagent, run after the results)
- Number check: about 20 quoted numbers were compared with `results/`; all matched. One (427 distinct mixes) was not in any results file; it is now in `results/screening.json` (`distinct_mixes_7_components`).
- Verified score: GOAL 1, THEORY 1, PARAMS 2, READ 2, BASE 0, COST 2, UNC 1 = 9/14 = 64%, same as my own score. BASE 0 gives the verdict "simplification".
- Judge's flags, applied above: the claims that a larger LightGBM search "could only widen" the gap and that the grouped ratio is a "lower bound" were unsupported and are reworded; the ridge comparison holds on MPa RMSE only (log-scale 1.04, 0.997-1.084); and the judge's alternative readings:
  - "about as well" read as R2 (0.80 vs 0.88) or with a very wide margin could be called loosely true;
  - Abrams3, the strictest "few-parameter" reading, is far worse (ratio 1.88);
  - the age curve ln(1+age/tau) was never varied;
  - the bootstrap leaves out training-set variance, which does not change the verdict because the gap is far above the interval width.

## Reproduce
```
uv sync
uv run python src/get_data.py   # download, sha256, screening
uv run python src/run.py        # all models, about 2.5 min on one thread
uv run python src/summarize.py  # results/summary.md
```
