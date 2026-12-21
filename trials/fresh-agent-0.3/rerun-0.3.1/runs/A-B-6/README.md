# Does an Abrams-law + age model match gradient-boosted trees on concrete strength?

## Question
Claim: a few-parameter model built on Abrams' law (strength falls exponentially with water/cement) plus a curing-age
term predicts concrete compressive strength about as well as gradient-boosted trees.

## Data and licence
UCI ML Repository dataset 165, "Concrete Compressive Strength" (I-Cheng Yeh, 1998), licence **CC BY 4.0**
(stated on the dataset page; attribution given here). URL:
`https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip`, downloaded by `src/fetch_screen.py`
with no login. sha256: zip `dad85d14...c2c9a7`, `Concrete_Data.xls` `710076c6...e0c4` (full values in
`results/screening.json`). Real measured data, not simulated.
Screening (no model fit, `results/screening.json`): 1,030 rows, 0 missing values, 25 exact duplicate rows, 34 rows with
a duplicated feature vector, strength 2.33 to 82.60 MPa, 14 distinct ages (1 to 365 d). Leakage risk: the same mix is
measured at several ages (428 distinct mixes by the 7 non-age features), so a random split lets trees see the same
mix in training and test.

## Method
Files: `PLAN.md` (committed before any fit), `PLAN_REVIEW.md` (independent plan review and binding amendments, also
committed before any fit), `src/fetch_screen.py`, `src/run_cv.py`.
Models (RMSE-minimising least squares in MPa, bounded parameters, 10 seeded starts):
- M0 training mean (trivial baseline).
- **M1 Abrams-age (the claim model)**: S = A exp(-B w/c) age^n, 3 parameters.
- M2 Abrams-sat: S = A exp(-B w/c) log(1 + age/tau), 3 parameters.
- M3 Abrams-binder (generous extension, not the claim as worded): S = A exp(-B w/b + g sp/b) age^n, b = cement + slag + fly ash, 4 parameters.
- M4 linear regression on 7 mix components and log(age).
- M5 random forest, M6 sklearn `GradientBoostingRegressor` (the comparator), both tuned by random search of 12
  configurations with 3-fold inner CV inside each outer training fold (nested). M7: untuned default
  `GradientBoostingRegressor`. Only sklearn gradient boosting is tested (no XGBoost or LightGBM).

Metric: RMSE in MPa (also MAE, R2). **Primary split**: 5-fold CV x 5 repeats, folds grouped by mix (the 7 non-age
features), so a mix never appears in both training and test. **Secondary split**: 5-fold x 1 repeat grouped only by
identical rows (the weaker leakage guard in PLAN.md; it flatters trees). Intervals: 95% percentile interval from 2,000
group-bootstrap resamples of the pooled out-of-fold errors (averaged over repeats). Every interval contains its point
estimate (flags in `summary.json`). The interval covers test-set sampling only, not training-set variation. Decision
rule (fixed in advance): "about as good" = upper bound of the RMSE ratio vs M6 <= 1.10 (also shown at 1.25 and 1.50).
Compute: CV about 7 min (primary, 83 s per repeat, `results/logs/logs_mix.txt`) plus about 1.5 min (secondary), one thread.

## Results (primary split, `results/mix/summary.json`; 95% interval in brackets)
| Model | RMSE MPa | MAE MPa | R2 |
|---|---|---|---|
| M0 mean | 16.74 [15.72, 17.96] | 13.49 | -0.005 |
| **M1 Abrams-age** | **11.14 [10.34, 11.97]** | 9.01 | 0.555 |
| M2 Abrams-sat | 10.74 [9.93, 11.57] | 8.65 | 0.586 |
| M3 Abrams-binder | 8.12 [7.47, 8.82] | 6.20 | 0.764 |
| M4 linear | 7.35 [6.82, 7.86] | 5.67 | 0.806 |
| M5 random forest (tuned) | 5.97 [5.40, 6.55] | 4.34 | 0.872 |
| **M6 gradient boosting (tuned)** | **5.52 [5.04, 6.01]** | 3.92 | 0.891 |
| M7 gradient boosting (default) | 6.16 [5.70, 6.66] | 4.56 | 0.864 |

RMSE ratio to M6 (threshold 1.10): M1 **2.02 [1.83, 2.22]**; M2 1.95 [1.76, 2.14]; M3 1.47 [1.36, 1.59]; M4 1.33
[1.23, 1.44]; M5 1.08 [1.03, 1.14] (undecided at 10%). MAE ratio of M1 to M6 is 2.30 [2.07, 2.54]. At the 10% and 25% margins M1, M2 and M3
are all not equivalent; at the 50% margin M1 and M2 are not equivalent and M3 is undecided (upper bound 1.59). The pipeline can return
near-equivalence (M5 vs M6, ratio 1.08), which is the check that the test is able to pass.
M1 beats the trivial mean (RMSE difference mean minus M1 = 5.60 MPa; ratio 1.50 [1.42, 1.60]), so it carries real
signal. M1 also loses to the plain linear model M4 (ratio M1/M4 1.52 [1.42, 1.62]).

By age (RMSE MPa, M1 / M6): age <= 7 d (n=262) 9.64 / 4.93; age 28 d (n=425) 10.87 / 5.68; age > 28 d (n=281)
13.32 / 5.85. The gap is present at every age band, largest after 28 d.
Secondary split (`results/row/summary.json`): M1 11.11, M6 4.13, ratio 2.69 [2.47, 2.94]. The mix-grouped split
raises tree error (4.13 to 5.52) and leaves M1 unchanged, but the verdict is the same under both.

Parameter stability (25 refits, primary split): M1 A 38.4 (CV 2.9%), B 0.95 (3.8%), n 0.184 (2.3%); the 4-parameter
M3 has g = -1.20 with CV 29%. Gap to tuning: default M7 vs tuned M6 is 6.16 vs 5.52 (ratio 1.12 [1.07, 1.16]).
Uncertainty (descriptive, split-conformal 90% interval, `conformal_coverage.csv`): pooled held-out coverage M1 0.906,
M6 0.901; the per-fold coverage sd is 5.5 points (M1) and 4.0 points (M6); mean interval width M1 38.0 MPa vs M6 19.5 MPa.
Squared error concentrates in a few rows: the top 5% of rows carry 26.6% (M1) and 40.4% (M6) of squared error.

## Limits
- One dataset (1,030 rows from one lab programme); random-mix generalisation only, no new-material test.
- Intervals ignore training-set variation and no Nadeau-Bengio correction was applied; they would be somewhat wider.
- Only sklearn gradient boosting; 12-configuration tuning budget; M1 has no tuned hyperparameters (10 starts).
- The "about as good" margin (10%) is my choice, made before results; the verdict for M1 does not depend on it (not equivalent at 25% and 50% either).
- Power-law age term is unbounded; a fit in log space and other age forms were not tried beyond M2.
- Duplicates were kept (grouped into one fold); no drop-duplicates rerun.
- First analysis pass crashed on a JSON bool and was re-run from the saved out-of-fold predictions (`CACHED` branch
  in `run_cv.py`) rather than refitting; `time_s` in `summary.json` therefore is not the fit time, use `results/logs`.

## Post hoc
None of the decisions was changed after seeing results. The cached re-analysis above is the only code change after the run (a type cast).

## Elegance score (own; 7 criteria, 0-2)
| Criterion | Score | Evidence |
|---|---|---|
| GOAL | 2 | loss (squared error in MPa) is the evaluation metric |
| THEORY | 1 | Abrams' law is a real law, but the age exponent is empirical and cement-only w/c is wrong for blended mixes (M3 improves RMSE 11.14 to 8.12) |
| PARAMS | 2 | 3 parameters, CV 2-4% over 25 refits |
| READ | 2 | each parameter has a physical reading |
| BASE | 0 | RMSE 2.02x tuned gradient boosting, interval [1.83, 2.22]; also worse than a linear model |
| COST | 2 | public data, 1 thread, seconds to fit; the whole study took about 8 min |
| UNC | 1 | no native uncertainty; conformal wrapper is calibrated (0.906) but 38 MPa wide and folds vary +/-5.5 points |
Total 10/14 = 71% ("elegant" by percentage), but BASE = 0, so the rule makes the verdict **simplification**.

## Verdict
**Does not hold / not reproduced.** The deciding claim C1 fails: the Abrams-age model has RMSE 11.14 MPa against 5.52
MPa for tuned gradient boosting, ratio 2.02 with 95% interval [1.83, 2.22], far above the 1.10 margin (and above 1.50).
The result is the same on the secondary split, for MAE, at every age band, and for the log-saturating age form. A
4-parameter version using water/binder and superplasticizer closes part of the gap (ratio 1.47 [1.36, 1.59]) but
still does not reach equivalence. The model is a valid simplification: it beats the mean and is interpretable and
stable, but it is not as accurate as gradient boosting.

## Reproduce
`uv sync; uv run python -I src/fetch_screen.py; uv run python -I src/run_cv.py mix; uv run python -I src/run_cv.py row`

## Independent judge (fresh-context subagent)
- Numbers: 22 numbers checked against `results/` (screening counts, RMSE and ratio intervals, age bands, parameter CVs,
  conformal coverage and width, top-5% shares, interval-contains-point flags); all matched. It read the summary files
  and did not recompute from out-of-fold predictions, nor open `run_cv.py` or the fold-level CSVs.
- **Verified score: 10/14 = 71%**, same as mine, criterion by criterion (GOAL 2, THEORY 1, PARAMS 2, READ 2, BASE 0,
  COST 2, UNC 1). BASE = 0, so the verdict is **simplification**.
- Alternative readings it gave: (a) the gap partly reflects missing covariates, not a failure of the law: M3 reaches
  ratio 1.47 and plain linear regression 1.33, and no better parametric form (log-space fit, slag/fly-ash efficiency
  factors, maturity-based age term) was tried; (b) the intervals are somewhat too narrow, but a 2x gap is far outside
  any plausible correction; (c) M3's superplasticizer coefficient g = -1.2 (higher dose, lower strength) is physically odd,
  probably a proxy for mix type; (d) the `CACHED` branch was not verified to equal a fresh run.
- Conformal setup (for its open question): 20% of the training fold's mixes are held as calibration set, the model is
  refit on the other 80%, and the 90% absolute-residual quantile gives the interval (`run_cv.py`).
