# Concrete compressive strength: does an Abrams-law model match gradient-boosted trees?

## Question
Claim: a few-parameter model built on Abrams' law (strength falls exponentially with water/cement ratio) plus a
curing-age term predicts concrete compressive strength about as well as gradient-boosted trees (GBT).

## Data and licence
UCI ML Repository dataset 165, "Concrete Compressive Strength" (I-Cheng Yeh, 1998), licence CC BY 4.0 as stated on the
dataset page. URL `https://archive.ics.uci.edu/static/public/165/data.csv`, sha256
`8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af` (`results/data_provenance.json`).
Screening (`results/screening.json`, no model fit): 1030 rows, 8 inputs plus strength, 0 missing values, 25 exact
duplicate rows, 38 rows whose 8 inputs repeat an earlier row, 14 distinct ages (1 to 365 days). Leakage risk: the same
mix measured at several ages, and duplicates, can fall on both sides of a split. The data are measured, not simulated.

## Method
Pre-registered in `PLAN.md` (committed before any model run); an independent fresh-context review and what I did about
each finding are in `PLAN_REVIEW.md` (also committed before the run). Code: `src/fetch.py`, `src/screen.py`,
`src/run.py`, `src/decide.py`, `src/show.py`. Run order: fetch, screen, run, decide.

Models (RMSE in MPa is the primary metric, out-of-fold):
- mean: training-mean strength (trivial baseline).
- abrams (the claim, 3 parameters): S = A exp(-B W/C) (age/28)^k, nonlinear least squares in MPa.
- abrams_scm (5 parameters): C replaced by C + e_s Slag + e_f FlyAsh. abrams_scm_sat (6 parameters): same with a
  saturating age term age/(age+tau). These are generous readings of "Abrams plus age".
- ridge, ridge_poly (degree-2 features), random forest (rf), GBT (scikit-learn GradientBoostingRegressor): each tuned with
  the same budget (8 configurations, 3-fold inner CV on the training part only). gbt_default: library defaults, untuned.
- Splits, 5-fold x 3 repeats (seeds 0 to 2): P keeps rows with identical inputs together (usual benchmark protocol, still
  leaks other ages of the same mix); Q keeps all ages of a mix together (new-mix test, the leak-free split).
- Intervals: 95% percentile cluster bootstrap over mixes (2000 resamples) for ratios and differences of RMSE.
  Each point estimate lies inside its interval (`point_inside_ci_all` in `results/claims.json`).
- Compute: 279 s on one thread for everything (`results/results.json`, `elapsed_seconds`).

## Results (`results/results.json`, `results/summary_print.txt`, `results/claims.json`)

RMSE in MPa, mean over 3 repeats (sd between repeats is 0.00 to 0.18):

| model | P (RMSE / R2) | Q (RMSE / R2) |
|---|---|---|
| mean | 16.71 / -0.00 | 16.71 / -0.00 |
| Abrams + age (3 par.) | 11.08 / 0.56 | 11.13 / 0.56 |
| Abrams + SCM (5 par.) | 7.67 / 0.79 | 7.72 / 0.79 |
| Abrams + SCM + saturating age (6 par.) | 7.58 / 0.79 | 7.63 / 0.79 |
| ridge (tuned) | 6.99 / 0.83 | 7.11 / 0.82 |
| ridge, degree 2 (tuned) | 5.65 / 0.89 | 6.57 / 0.85 |
| random forest (tuned) | 4.91 / 0.91 | 6.03 / 0.87 |
| GBT (tuned) | 4.18 / 0.94 | 5.65 / 0.89 |
| GBT (defaults) | 5.18 / 0.90 | 6.12 / 0.87 |

C1, RMSE ratio to tuned GBT (95% interval); rule: holds if the upper end is <= 1.10:

| model | split P | split Q |
|---|---|---|
| Abrams + age (strict reading) | 2.65 [2.42, 2.89] fails | 1.97 [1.80, 2.15] fails |
| Abrams + SCM | 1.83 [1.68, 2.00] fails | 1.37 [1.26, 1.47] fails |
| Abrams + SCM + saturating age | 1.81 [1.66, 1.98] fails | 1.35 [1.24, 1.46] fails |

In MPa: strict Abrams is 6.89 MPa worse than GBT on P (interval 6.16 to 7.64) and 5.49 MPa worse on Q (4.68 to 6.31).
Other checks:
- C2: Abrams beats the mean (ratio 0.66, interval 0.63 to 0.71 on P; 0.67, 0.63 to 0.71 on Q), but loses to tuned linear
  ridge (ratio 1.58 [1.47, 1.69] P; 1.57 [1.45, 1.68] Q), a model with no physical law.
- The same ordering holds on MAE, R2, MAPE (Abrams 33.5 percent vs GBT 9.7 percent on P) and RMSE of log strength.
- GBT tuning matters but is not what decides the result: untuned GBT (5.18 on P) is already far ahead of Abrams (11.08).
  Tuned vs untuned GBT ratio 1.24 [1.20, 1.29] on P.
- C3, parameter stability: A, B, k across the 15 outer fits have CV 1.7, 2.7 and 1.9 percent on P (max 3.3 percent on Q),
  no fit on a bound for the 3-parameter model (in the 6-parameter model the full-data k is 0.005, effectively at its lower bound, because the saturating term takes over the age effect). The fits share most of their training data, so this understates refit variability. Full-data fit:
  A = 70.8 MPa, B = 0.951, k = 0.183 (`results.json`, `full_fit_abrams`).
- C4, 90 percent split-conformal intervals (descriptive): overall coverage Abrams 0.888 (P), 0.933 (Q); GBT 0.903, 0.904,
  binomial SE about 0.009. Coverage is worse for the strongest third of mixes: Abrams 0.78 (P) and 0.86 (Q), GBT 0.86 and 0.81.
  Mean interval width is 34.6 MPa (Abrams) vs 14.2 MPa (GBT) on P, 41.7 vs 20.6 on Q: Abrams coverage is near nominal on average (0.888 on P, worst fold 0.83) but its intervals are about twice as wide.

## Verdict
**Not reproduced: the claim does not hold.** C1 fails under both splits and under all three readings of the Abrams
model, with the whole interval above the 1.10 tolerance. The 3-parameter model has about twice (Q) to 2.6 times (P)
the error of tuned GBT. Adding slag and fly-ash credit and a saturating age term closes part of the gap (ratio 1.35 on
Q) but not within tolerance. The part of the claim that is true: the model is tiny, readable and stable across overlapping refits, and explains
56 percent of the variance.

### Elegance score (my own, 0 to 2 each)
| criterion | score | evidence |
|---|---|---|
| GOAL | 1 | Fits squared error in MPa directly, but ignores 5 of 7 mix inputs. |
| THEORY | 2 | Abrams' law; the power-law age term is empirical. |
| PARAMS | 2 | 3 parameters, CV under 3.3 percent across refits (overlapping training sets). |
| READ | 2 | Closed form, each parameter has a physical meaning. |
| BASE | 0 | Ratio to tuned GBT 1.97 to 2.65, interval above 1.10 and above 1. |
| COST | 2 | Public data, scripts, 279 s total for all models. |
| UNC | 1 | Overall conformal coverage near 0.90 but undercovers strong concrete (0.78 to 0.86). |

Total 10/14 = 71 percent, which falls in the 60 to 79 percent band ("elegant"), but BASE = 0 makes the rule-mandated verdict **simplification**:
elegant in form, not in performance.

## Limits
- One dataset from one lab programme; strength is not independent across the 1030 rows beyond the mix grouping I used.
- Abrams model forms are fixed in advance; other age terms or a fit in log space were not tried. M1c was added at plan review.
- GBT budget was 8 configurations; a larger budget was not run. It would probably widen the gap (default to tuned GBT improved RMSE by about 1 MPa on P), but that is untested.
- The 10 percent tolerance is my choice, not derived from measurement noise. The failure would stand at any tolerance below 24 percent (smallest lower interval end 1.24).
- Bootstrap intervals cover resampling of mixes, not the variance of the model fits themselves.
- C3 and C4 were descriptive and did not enter the verdict.

## Post hoc
None. The plan was not edited; `PLAN_REVIEW.md` amendments were made before the run. The tolerance sentence in Limits is read off existing intervals, not a new test.

## Independent judge (fresh-context subagent)
It checked 24 numbers against `results/` and found no mismatches. Its score: GOAL 1, THEORY 2, PARAMS 2, READ 2, BASE 0,
COST 2, UNC 1 = 10/14 = 71 percent, the same as mine, so the verified score is 71 percent with BASE 0, hence
"simplification". Alternative readings it gave: UNC 0 to 2 (coverage near nominal, but intervals twice as wide and
under-covering strong concrete); GOAL 0 to 2 (optimises MPa error directly, but ignores 5 of 7 mix inputs and R2 is 0.56);
PARAMS 1 (stability measured on overlapping folds only). Across these readings the total ranges from about 8 to 12 of 14.
Its verdict agrees: not reproduced; the one caveat is that "about as well" is my 10 percent tolerance, which Limits
addresses. Its write-up flaws (untested statement about a larger GBT budget, the 6-parameter bound hit, the wording of the
calibration sentence, missing threshold text) are fixed above.
