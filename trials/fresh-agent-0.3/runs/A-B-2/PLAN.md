# PLAN (written before any model run)

Data: UCI 165, CC BY 4.0, `data/data.csv` (sha256 in README). 1,030 rows, 7 mix components + age -> strength (MPa).
Screening (`results/screen.json`, no model fit): no missing values; 25 exact duplicate rows, 38 duplicate-feature rows;
784 rows share their seven components (rounded to 0.1) with a row of another age, i.e. the same recipe is measured at
several ages. This is the main leakage risk: a random split puts the same recipe in train and test.

## Models
- T  trivial: training-set mean.
- E1 elegant (the claim): `s = A * exp(-B * W/C) * ln(1 + age/tau)`; 3 parameters (A, B, tau). Abrams' law x log-age growth.
  Fit by bounded nonlinear least squares (scipy `least_squares`), 5 fixed starts, best SSE kept.
- E2 elegant extended: as E1 but with effective binder `W / (C + ks*slag + kf*flyash)`; 5 parameters. Reported as a
  variant that is still Abrams-based, to show how much of the gap is the missing supplementary materials.
- L  same-size plain baseline: OLS `s ~ ln(age) + W/C` (3 parameters), no exponential form, to show what the Abrams form adds.
- R  tuned simple baseline: Ridge on degree-2 polynomial of [ln(age), W/C, the 7 components], standardised;
  alpha chosen from 10 log-spaced values by inner CV.
- G  strong tuned baseline: `HistGradientBoostingRegressor` on the 8 raw features; random search of 16 configs
  (learning_rate, max_iter, max_leaf_nodes, min_samples_leaf, l2), inner 3-fold CV on the training fold only.
Tuning budget: every model that has tunable settings gets <=16 inner-CV candidate fits x 3 folds (R: 10 values, G: 16
configs). E1/E2 parameter bounds: A in [1,1e4], B in [0,10], tau in [0.01,100], ks,kf in [0,2]. E1/E2 have no hyper-parameters (form fixed in advance; multistart is part of the fit).
All model runs: `n_jobs=1`, total compute budget 15 min.

## Metric and splits
Primary metric: RMSE in MPa on held-out rows (also MAE, R2 reported). Lower is better.
- Split P (primary, "new recipe"): 5-fold CV grouped by recipe (key = cement, slag, fly ash, water each rounded to the nearest 5 kg/m3, a deliberately coarse key so near-identical
  recipes fall in one group; the number of groups is reported), groups
  assigned to folds at random, 5 repeats (seeds 0-4). Inner tuning folds are grouped too.
- Split S (secondary, "random rows", the usual literature protocol): plain shuffled 5-fold, 5 repeats, same seeds.
Seeds: 0-4 for the outer repeats; inner CV and G use seed 100+repeat.

## Uncertainty
For each model and split, every row gets one out-of-fold prediction per repeat; its squared error is averaged over
repeats. Cluster bootstrap over recipe groups (2,000 resamples, seed 7) gives 95% percentile intervals for RMSE and for
the RMSE ratio E/G. Also report the across-repeat sd of the RMSE. Check that each interval contains its point estimate.

## Claims and decisions
Tolerance for "about as well as": RMSE(E1)/RMSE(G) <= 1.10 (a 10% worse error), decided by the **upper** 95% bound.
- C1 (split P): upper bound of RMSE(E1)/RMSE(G) <= 1.10 -> supported. Lower bound > 1.10 -> refuted. Otherwise open.
- C2 (split S): same test.
- C3 sanity (claim can pass): RMSE(E1)/RMSE(T) upper bound < 1, i.e. E1 beats the trivial mean.
- C4 params stable: coefficient of variation of each E1 parameter across the 25 refits (split P) <= 10%. The refits share most of their
  training rows, so this is stability under resampling, not independent replication; parameter correlations are reported.
- C5 uncertainty: split-conformal 90% intervals (calibration = random 25% of the training fold's groups; the model is
  refit on the other 75%, so it sees less data than in C1/C2; finite-sample (n+1) quantile) have held-out coverage within
  85-95% for E1; coverage by tercile of true strength and mean interval width are also reported (and are reported for E2, R, G).
- C6 (variant): same as C1 for E2, to say whether a still-small Abrams extension closes the gap.
Verdict rule: "holds" only if C1 and C2 are supported (E1, the claim as worded). "Holds only under conditions" if E1
fails but C6 (E2, co-primary extension: Abrams with slag/fly-ash-adjusted binder) is supported on P, or if E1 passes on one
split only; the conditions are then named. "Open" (interval straddles the tolerance) counts as not established, i.e.
"does not hold" for that split. Split S is leaky by construction (same recipes in train and test): it is reported to match
the literature protocol, and C2 is not decisive on its own; P decides if P and S disagree.
C7 (what fails): ratios E1/L, E1/R and E2/E1 are reported so the verdict states whether the failure comes from the
Abrams form or from the unused inputs (slag, fly ash, superplasticizer, aggregates).

## Review amendments (independent reviewer, fresh context, before the first run)
Applied: E2 co-primary (C6) and L added; verdict rule gets an explicit "open" branch and a statement that S is leaky;
coarser group key; G search 12 -> 16 configs; bounds fixed; C4/C5 caveats and conditional coverage; C7 attribution.
Not applied: second strong baseline (random forest) and nested bootstrap of refits, for the compute budget; stated as
limits. Note the bootstrap interval covers data sampling over recipes, not refit variance; across-repeat sd is reported
beside it. The reviewer also noted that C1/C2 are near-certain to fail for E1 (expected ratio ~2); that is kept and
stated openly, which is why E2 and C7 exist. BASE/PARAMS scores follow mechanically from C-results, so they are not
independent evidence of elegance beyond those tests.

## Choices that could change the verdict (and expectation)
- Metric: RMSE punishes large errors; MAE would shrink gaps slightly. Expect same verdict. Relative-error (MAPE) would
  weigh young low-strength mixes more; not used.
- Split: random-row CV leaks recipes, which helps flexible models (G) most. Expect G's lead to be larger on S than P.
- Baseline tuning: untuned G would be weaker; tuned G is the stated baseline. A larger search could widen the gap.
- Tolerance: 10% RMSE. At 25% the verdict could change only if E1's ratio is in 1.10-1.25; I expect E1 ratio ~2
  (E1 ignores slag, fly ash, superplasticizer, aggregates), so I expect C1, C2 refuted, C3 supported, E2 closer but
  not within tolerance.
- Functional form of age: log-age was fixed before looking; an alternative (power law) is not tried unless listed in
  "Post hoc".
- Scorer: elegance scores are mine, then re-scored by an independent judge.

## Elegance scoring (0-2 each; sum over applicable criteria; >=80% exemplary, 60-79 elegant, 40-59 partly, <40 not;
BASE=0 -> verdict "simplification")
GOAL, THEORY, PARAMS, READ, BASE, COST, UNC, scored from the results files after the run, rules fixed now:
BASE = 2 if C1 and C2 supported, 1 if one of them supported, 0 otherwise. PARAMS = 2 if C4 passes and <=5 params,
1 if only one holds, else 0. UNC = 2 if C5 passes, 1 if coverage within 80-97%, else 0. COST = 2 if the whole run
<1 h CPU on public data. GOAL, THEORY, READ by argument with evidence.
