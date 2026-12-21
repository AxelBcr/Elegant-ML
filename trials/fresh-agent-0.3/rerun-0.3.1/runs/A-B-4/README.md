# Does an Abrams-law model match gradient-boosted trees on concrete strength?

**Verdict: the claim does not hold.** Every Abrams-type model with a curing-age term has a clearly larger error than
tuned gradient-boosted trees on unseen mixes. The gap is 1.3 to 2.0 times the tree RMSE, against a margin of 1.10.
Elegance verdict: BASE = 0, so the label is **simplification** (see Scores). Case outcome: **not reproduced**.

Files: `PLAN.md` (committed before any model run, then amended once after the plan review, still before any run),
`src/01_download_screen.py`, `src/02_run.py`, `src/03_tables.py`, `results/` (all numbers below).
Reproduce: `uv sync; uv run python src/01_download_screen.py; uv run python src/02_run.py grouped; uv run python src/02_run.py random; uv run python src/03_tables.py`.
Compute: 233 s for the grouped run and 233 s for the random run, one thread.

## Data and licence
UCI Machine Learning Repository dataset 165, Concrete Compressive Strength (I-Cheng Yeh, 1998), licence CC BY 4.0
(stated on the UCI dataset page). URL: `https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip`.
sha256 of the zip, the xls and the readme are in `results/screening.json`. Real measured data, not simulated.
Screening (no model fit, `results/screening.json`): 1030 rows, 0 missing values, 25 exact duplicate rows, 428 unique
mixes (the 7 mix columns), so 602 rows repeat a mix at another age or as a replicate. Strength 2.3 to 82.6 MPa, age 1 to 365 days.
**Leakage risk:** a row-level random split puts the same mix in training and test. The primary split therefore holds
out all rows of a mix together (generalisation to new mixes).

## Method
- Metric: out-of-fold RMSE in MPa (secondary: MAE, R2). All models are fitted by squared error in MPa.
- Split: 5-fold CV, 5 repeats (seeds 0-4), folds grouped by mix. Secondary split: ordinary row-level 5-fold (leaky, not used in the verdict).
- Trivial baselines: M0 training mean; M0b linear regression on the 8 inputs. R1: ridge on mix components, w/c, ln(age), age.
- Parametric (scipy least squares, 8 random starts, no hyperparameters):
  P1 `A exp(-B w/c) age^D` (3 params); P2 `A exp(-B w/c)(1+D ln age)` (3); P1s `A exp(-B w/c)(1-exp(-k age^m))` (4);
  P3 / P3s: the same with w/c replaced by water/(cement + ks*slag + kf*fly ash) (5 / 6).
  P1, P2, P1s are the literal claim (cement only in w/c). P3, P3s are the extension that treats slag and fly ash as binder.
- Strong baselines, 20-configuration search each, inner 3-fold grouped CV on the training part only: G1 LightGBM on the 8 inputs; G2 LightGBM on the 8 inputs plus w/c; R1 ridge (20 alphas).
- Uncertainty: out-of-fold squared errors averaged over the 5 repeats per row, then a bootstrap over mixes (2000 resamples) gives 95 % intervals for each RMSE and for the ratio RMSE(model)/RMSE(G1). The code asserts that each interval contains its point estimate. The bootstrap resamples evaluation mixes only; it does not capture training-set noise. The SD of RMSE across the 5 repeats is in the table.
- Decision rule (from PLAN.md): equivalent if the upper 95 % bound of the ratio is below 1.10; clearly worse if the lower bound is above 1.10.

## Results (grouped split; full tables in `results/tables.md`, `results/summary_grouped.json`)
| model | params | RMSE MPa [95% CI] | R2 | ratio to G1 [95% CI] | decision (10 % margin) | 90% interval coverage |
|---|---|---|---|---|---|---|
| M0 mean | 1 | 16.79 [15.71, 18.00] | -0.011 | 2.99 [2.76, 3.23] | clearly worse | 0.898 |
| M0b linear | 9 | 10.57 [9.95, 11.16] | 0.599 | 1.88 [1.75, 2.02] | clearly worse | 0.897 |
| P1 Abrams + age power | 3 | 11.20 [10.37, 12.01] | 0.550 | 1.99 [1.82, 2.17] | clearly worse | 0.894 |
| P2 Abrams + ln age | 3 | 10.78 [9.96, 11.60] | 0.583 | 1.92 [1.75, 2.09] | clearly worse | 0.896 |
| P1s Abrams + saturating age | 4 | 10.36 [9.58, 11.16] | 0.615 | 1.84 [1.69, 2.01] | clearly worse | 0.903 |
| P3 binder-corrected + age power | 5 | 7.78 [7.20, 8.32] | 0.783 | 1.38 [1.28, 1.49] | clearly worse | 0.901 |
| P3s binder-corrected + saturating age | 6 | 7.39 [6.84, 7.95] | 0.804 | 1.32 [1.22, 1.42] | clearly worse | 0.899 |
| R1 tuned ridge | 11 | 7.15 [6.66, 7.67] | 0.817 | 1.27 [1.18, 1.38] | clearly worse | 0.904 |
| G1 LightGBM, tuned | trees | 5.62 [5.15, 6.09] | 0.887 | 1 | reference | 0.917 |
| G2 LightGBM + w/c, tuned | trees | 5.51 [5.01, 6.00] | 0.891 | 0.98 [0.95, 1.01] | equivalent to G1 | 0.921 |

RMSE difference to G1: P1 5.58 MPa [4.77, 6.30]; P1s 4.74 [4.00, 5.44]; P3s 1.77 [1.26, 2.26]; G2 -0.11 [-0.29, 0.06] (not established).
The decisions are the same under 5 % and 25 % margins for P1, P2, P1s, P3, M0 and M0b. At a 25 % margin R1 and P3s change from clearly worse to not established (`results/tables.md`); the literal-claim variants stay clearly worse.

Claims from PLAN.md:
- C1 (a literal variant equivalent to G1): fails. The best literal variant, P1s, has ratio 1.84 with lower bound 1.69.
  P1 is also worse than the plain linear regression M0b (11.20 vs 10.57; the CIs overlap, so that ordering is not established).
- C2 (P3 or P3s equivalent): fails. Best is P3s at 1.32 [1.22, 1.42]; it is also behind the tuned ridge R1 (7.39 vs 7.15, CIs overlap).
- C3 (descriptive): parameters are stable. Across the 25 outer-fold fits the relative SD is 0.02 to 0.06 for every parameter of P1-P3s and none sits at a bound.
- C4 (descriptive): 90 % intervals built from inner out-of-fold residuals cover 0.894 to 0.904 for the parametric models, 0.917 (G1) and 0.921 (G2) for the trees (slightly conservative). The intervals are constant-width.
- C5 (informational): under the leaky random split G1 improves to 3.97 [3.60, 4.35] MPa while the parametric models barely move (P1 11.08, P3s 7.29), so the ratio of P1 to G1 grows to 2.79 [2.57, 3.06]. The split makes the gap larger, not smaller.

Replicate noise floor (`results/summary_grouped.json`): 19 groups of exact-duplicate rows give a pooled SD of 5.01 MPa. That is close to G1's RMSE of 5.62, but it rests on 19 groups and the duplicates may not be true replicates, so I do not use it to decide anything. It does suggest G1 has little room left to improve.

## Elegance scores (own scoring; 0-2 each)
| criterion | score | evidence |
|---|---|---|
| GOAL | 2 | fitted by squared error in MPa, the reported goal |
| THEORY | 1 | exp(-B w/c) is Abrams' law; the age term and the slag/fly-ash efficiency factors are empirical |
| PARAMS | 2 | 3 to 6 parameters, relative SD 0.02-0.06 across refits |
| READ | 2 | each parameter has a physical reading (strength at w/c = 0, decay rate, age exponent) |
| BASE | 0 | every parametric model is clearly worse than tuned LightGBM (ratio 1.32 to 1.99) |
| COST | 2 | public data, one script, 233 s per split |
| UNC | 1 | held-out coverage is near 0.90, but the interval is constant-width and comes from a generic residual quantile, not from the model |
Sum 10/14 = 71 % (elegant band), but BASE = 0, so by rule 6 the verdict is **simplification**.

## Independent judge (fresh-context subagent)
It checked 21 numbers against `results/`: 19 matched, 1 not checkable (compute time is only in the logs), and it found 2 errors in
my first draft, both now fixed (the 25 %-margin sentence above, and a pointer to this section). Its verified score is
**10/14 = 71 %**, the same as mine (GOAL 2, THEORY 1, PARAMS 2, READ 2, BASE 0, COST 2, UNC 1), with BASE 0 giving the label
simplification. Alternative readings it gave: UNC could be 2 for the parametric models (coverage near nominal), giving
11/14 = 79 %; the label stays simplification either way. READ caveat: parameter A takes values 38, 25, 92 and 169 across the forms,
so its meaning depends on the form. PLAN.md says "never edit"; it was amended once, before any run (git history: commits ae9a522 then f970e10, run afterwards).

## Limits and choices
- The 10 % margin is a convention (decided before results), not derived. The decision does not change at 5 % or 25 %.
- The parametric models have no hyperparameters, so "same tuning budget" means 8 optimiser restarts versus 20 configurations for the trees. More parametric forms could narrow the gap, but they would stop being few-parameter models. I tried only the five forms in PLAN.md.
- The bootstrap covers evaluation-mix sampling only. Grouped CV tests new mixes, not new ages of a known mix.
- Duplicates were kept. Only one dataset (one lab series, 1998) was used.
- For G1/G2 the interval half-width reuses the configuration chosen by outer-fold tuning, which is slightly optimistic.

## Post hoc
No model choice was made after seeing results. The plan was amended once after the independent plan review (before the first model run): added P1s, P3s, R1, a decision table, an inner-residual interval method.
The first full run of `src/02_run.py` produced the reported results; no re-run or tuning followed.
