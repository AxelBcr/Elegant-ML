# Does an Abrams-law + curing-age model match gradient-boosted trees on concrete strength?

**Verdict: not reproduced.** On new mix designs the best Abrams + age model has an RMSE 1.80 times that of tuned LightGBM
(95% interval 1.65 to 1.96), against a tolerance of 1.10. Elegance verdict: **simplification** (BASE = 0).

## Question
Claim: a few-parameter model built on Abrams' law (strength falls exponentially with water/cement ratio) plus a curing-age
term predicts concrete compressive strength about as well as gradient-boosted trees.

## Data and licence
UCI ML Repository dataset 165, "Concrete Compressive Strength" (I-Cheng Yeh, 1998). Licence **CC BY 4.0** (read on the dataset page and API record
before download). URL: `https://archive.ics.uci.edu/static/public/165/data.csv`, sha256 `8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af`
(41,472 bytes). Real measurements, not simulated. Screening (`results/data_screen.json`, no model fitted): 1,030 rows, 8 features plus strength (2.33 to 82.6 MPa),
no missing values, 25 exact duplicate rows (kept: separate specimens), ages 1 to 365 days (14 distinct values).
**Leakage risk found: only 427 distinct recipes** (the 7 mix components identical, only age differs), so a random split puts the same mix in train and test.
The primary split therefore groups by recipe.

## Method (committed in `PLAN.md` before any model ran; amendments are in its "Post hoc" section)
- Metric: RMSE in MPa (MAE and R² also in `results/metrics_table.csv`).
- Primary split: repeated recipe-grouped 5-fold CV, 3 repeats (new-mix question). Secondary: random 5-fold, 1 repeat (leaky; shown to size the split effect).
- Elegant models, fitted by non-linear least squares in MPa, no tuning knobs:
  E1 `A·exp(-B·W/C)·age^g`; E2 `A·exp(-B·W/C)·age/(age+τ)` (3 parameters each, use only Water, Cement, Age);
  E3 = E2 with binder `C + kS·slag + kF·flyash` (5 parameters; exploratory).
- Baselines, each with the same budget (20 random configs/alphas, inner 3-fold grouped CV on the training fold only, nested inside the outer fold):
  training-mean (trivial); ridge on engineered features (7 components, log age, W/C, W/C·log age); **LightGBM on all 8 features (strong baseline)**;
  LightGBM on Cement, Water, Age only (`lgbm_wca`, like-for-like input control added after the plan review).
- Interval: bootstrap over the 427 recipes (2,000 resamples, seed 123) of pooled out-of-fold squared errors (averaged over repeats per row). Ratio = pooled RMSE of
  model / pooled RMSE of LightGBM. Every reported interval contains its point estimate (`point_inside` column in `results/ratios_table.csv`, all True).
- Compute: 70.9 s CPU in total on one thread (`results/run_log.json`), limit 15 min.
- Independent plan review (fresh-context subagent) changed the plan: added the `lgbm_wca` control, defined the ratio, mapped "undecided" to "not established",
  reported 5/10/25% tolerances, added age-bin results and listed uncertainty caveats. A real fix and not a change to the verdict.

## Results (grouped split, all 1,030 rows; `results/metrics_table.csv`, `results/summary.json`)
| model | inputs | RMSE MPa [95% CI] | MAE | R² |
|---|---|---|---|---|
| mean (trivial) | none | 16.74 [15.61, 17.91] | 13.48 | -0.005 |
| E1 Abrams + age^g | W, C, age | 11.18 [10.40, 12.07] | 9.03 | 0.552 |
| E2 Abrams + age/(age+τ) | W, C, age | 10.44 [9.71, 11.36] | 8.45 | 0.609 |
| E3 binder-adjusted | W, C, slag, fly ash, age | 7.70 [7.14, 8.29] | 6.09 | 0.787 |
| ridge, engineered | all | 7.34 [6.83, 7.88] | 5.66 | 0.807 |
| LightGBM, 3 inputs | C, W, age | 8.51 [7.74, 9.37] | 6.53 | 0.740 |
| **LightGBM, all inputs** | all 8 | **5.81 [5.25, 6.37]** | 4.16 | 0.879 |

Claim tests (`results/ratios_table.csv`, `results/summary.json` key `decisions`):
- **C1, decides the verdict.** E1/LightGBM = 1.92 [1.76, 2.11]; E2/LightGBM = 1.80 [1.65, 1.96]. Both fail at 5%, 10% and 25% tolerance (lower bounds above 1.25). Claim fails.
- C2 (sanity). Both beat the mean: E1 minus mean = -5.56 MPa [-6.40, -4.65]; E2 = -6.30 [-7.07, -5.47]. The law carries real signal.
- C3, 28-day rows only (n = 425, `n_rows` in `results/summary.json`; Abrams' law is defined at 28 days): E1/LightGBM = 1.84 [1.69, 2.00]; E2 = 1.81 [1.66, 1.98]. Fails.
- C4, exploratory. E3/LightGBM = 1.33 [1.23, 1.45]: fails at 5% and 10%, undecided at 25%. Adding slag and fly ash efficiency terms cuts the RMSE gap to LightGBM from 5.37 MPa (E1) to 1.89 MPa, but does not close it.
- C7, like-for-like inputs. E1/`lgbm_wca` = 1.31 [1.23, 1.41]; E2/`lgbm_wca` = 1.23 [1.15, 1.30]: fails at 10%, undecided at 25%. So even with the same three inputs the trees do better, and the other part of the gap
  (LightGBM 3 inputs 8.51 vs all inputs 5.81, ratio 1.46 [1.36, 1.59]) comes from the other ingredients.
- Age bins, grouped RMSE (E1 / E2 / LightGBM): age ≤7 (262 rows) 9.64 / 8.86 / 5.21; 14-28 (487 rows) 10.50 / 10.40 / 5.89; ≥56 (281 rows) 13.43 / 11.78 / 6.19. The gap is present in every bin and largest at long ages.
- Random split (leaky): LightGBM 4.31, E1 11.10, E2 10.37; E1/LightGBM = 2.58 [2.35, 2.83]. Trees gain 1.5 MPa from recipe leakage, the 3-parameter law gains nothing (11.18 to 11.10), which widens the gap.
- C5, parameter stability across the 15 grouped refits: coefficient of variation 3 to 5% for every parameter of E1, E2, E3; no E3 coefficient sat on its bound. Full-data fits (descriptive only): E1 A=38.4, B=0.951, g=0.183; E2 A=94.0, B=0.969, τ=5.65 days.
- C6, 90% intervals (± q90 of inner-CV residuals): mean test-fold coverage E1 0.899, E2 0.904, LightGBM 0.905 (fold SD about 0.04 to 0.05), all inside the 0.85 to 0.95 rule. Mean half-width: E1 17.9 MPa, E2 17.2 MPa, LightGBM 9.8 MPa.
  E1 undercovers old concrete (age ≥56 coverage 0.79; E2 0.86; LightGBM 0.88). The "calibrated" rule is a weak check; the sharpness differs by almost a factor of two.

## Elegance score (my own; judge's score is below)
| criterion | score | evidence |
|---|---|---|
| GOAL | 2 | fitted to squared error in MPa, the quantity scored; the task is predicting strength of a mix |
| THEORY | 1 | W/C form is Abrams' law; the age term is an empirical shape (two forms tried, 11.18 vs 10.44) |
| PARAMS | 2 | 3 parameters, CV 3 to 5% across refits |
| READ | 2 | A, B and age exponent/half-saturation time can be read directly |
| BASE | 0 | RMSE ratio 1.80 to 1.92 vs tuned LightGBM, lower bound 1.65, far beyond noise |
| COST | 2 | public data, 71 s CPU, one script |
| UNC | 1 | coverage about 0.90 overall on held-out folds, but 0.79 to 0.86 at age ≥56 and intervals nearly twice as wide as the trees' |
Total 10/14 = 71% (elegant band), but **BASE = 0, so the verdict is "simplification"**: simple and readable, yet it gives up the accuracy the claim promised.

## Judge's score
An independent fresh-context judge checked 21 numbers against `results/` (sha256, row counts, RMSEs and intervals, ratios, age bins, coverage, parameter CVs, CPU time): 0 mismatches.
Its scores: GOAL 2, THEORY 1, PARAMS 2, READ 2, BASE 0, COST 2, UNC 1 = **10/14 = 71%**, identical to mine; BASE 0 gives "simplification". It confirmed the verdict follows the plan's rules
(C1 fails at 5/10/25%; C4 is undecided at 25%, so "holds only under conditions" is not triggered).
Alternative readings it gave: (a) much of the gap comes from omitted inputs (slag, fly ash), not from Abrams' law itself, since E3 beats the 3-input trees; the `lgbm_wca` control narrows the gap to 1.23 to 1.31 but the claim still fails at 10%;
(b) trees get a 20-config tuning budget and the law none; (c) grouped CV is probably still optimistic for trees.
Corrections it asked for, made here: the plan's post hoc item 3 says non-converged fits are "counted in `fold_params.csv`", but the file has no such column (the plan is not edited; this is the correction, and see Limits);
the E3 statement is tightened below.

## Choices and their reasons (unattended run)
- Grouped CV as primary because 1,030 rows hold 427 recipes. Random CV reported beside it.
- Tolerance 10% relative RMSE for "about as well", reported also at 5% and 25%. The verdict is the same at all three.
- Duplicates kept. Raw features given to LightGBM (no engineered W/C), because the claim contrasts a hand-built law with a generic learner; the 3-input control shows what W/C-level inputs give trees.
- Fits in MPa scale (the scored quantity), not log scale.

## Limits
- Recipes probably come from a small number of source studies; recipe grouping does not remove study-level similarity, so grouped CV is still optimistic for trees (cannot be checked with this data).
- Recipes are treated as exchangeable in the bootstrap and the 3 repeats are averaged, so the intervals are somewhat narrow. With ratios of 1.8 against a tolerance of 1.10 this does not matter for the verdict.
- Intervals are symmetric and constant-width; inner-CV residuals come from models trained on less data. Coverage is reported, not tuned.
- One smoke test before the full run fitted E1/E2/E3 and scored them on the first test fold (RMSE 10.8, 9.9, 7.8) to check that the code ran; nothing in the plan or code was changed because of it.
- Non-convergence of the least-squares fits was not logged as a count; stability of the parameters (CV 3 to 5%, no E3 parameter on its bound) suggests no failures but this is indirect.
- The age term is one of many possible; E1 and E2 are two. A different age form could narrow the gap a little, not remove it: the ceiling set by omitting slag, fly ash and superplasticizer is shown by E3 and the all-input ridge.
- E3 beats the 3-input trees (E3/`lgbm_wca` 0.91 [0.84, 0.98]) but uses 2 more inputs, so that comparison is not like-for-like and is not used for the verdict.

## Reproduce
```
uv sync
uv run python src/download_screen.py   # download, sha256, screening
uv run python src/run_cv.py            # all model runs (about 70 s CPU)
uv run python src/analyse.py           # intervals, tables, summary.json
```
Files: `data/concrete.csv`, `results/{data_screen.json, oof_predictions.csv, fold_params.csv, tuned_hyperparams.csv, interval_coverage.csv, metrics_table.csv, ratios_table.csv, summary.json, run_log.json}`.
