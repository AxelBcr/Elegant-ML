# PLAN (written before any model run; not edited afterwards — later choices go in "Post hoc" in README.md)

## Question
Does a few-parameter model built on Abrams' law (strength ~ exp(-B * w/c)) plus a curing-age term predict the
compressive strength of UCI-165 concrete about as well as gradient-boosted trees?

## Data screening (done before this plan, no model fit; see results/screening.json)
1030 rows, 0 missing, 25 exact duplicate rows, but only 428 unique mixes (7 mix columns): 602 rows are the same mix
measured at another age (or a replicate). **Leakage risk:** a random row split puts the same mix in train and test.
Choice: primary split groups rows by identical 7-column mix (grouped CV = prediction for unseen mixes). Random KFold is
reported as a secondary, leak-prone split because it is what most papers use. Exact duplicates are kept (they may be
real replicates); grouping handles them. Licence CC BY 4.0 (UCI page), URL and sha256 in results/screening.json.

## Metric
Primary: RMSE in MPa on out-of-fold predictions. Secondary: MAE, R². Fits minimise squared error in MPa for all models
(so every model optimises the reported metric).

## Models
Trivial: M0 mean of training strengths. M0b ordinary linear regression on the 8 raw inputs (reference, not a claim target).
Parametric (scipy least_squares, bounded, 8 starting points, same data as the GBT):
- P1 (literal claim, 3 params): S = A * exp(-B * w/c) * age^D
- P2 (log-age variant, 3 params): S = A * exp(-B * w/c) * (1 + D*ln(age))
- P3 (extended, 5 params): S = A * exp(-B * w/(c + ks*slag + kf*flyash)) * age^D   (cementitious-efficiency of slag/fly ash)
Strong baselines, same tuning budget (20 random-search configs, inner 3-fold grouped CV on the training part only, then
refit on the whole training part):
- G1: LightGBM on the 8 raw inputs. G2: LightGBM on the 8 inputs + w/c (so trees also see the Abrams ratio).
Search space: n_estimators 100-600, learning_rate 0.02-0.2 (log), num_leaves 4-31, min_child_samples 3-30, subsample
0.6-1 (bagging every iteration), colsample_bytree 0.6-1, reg_lambda 0-10. `n_jobs=1`. The parametric models have no
tuning beyond the starting points (they have no hyperparameters); this is stated as a limit.

## Split, seeds
Outer: 5-fold grouped CV (groups = unique mix), repeated 5 times with split seeds 0-4 (groups reassigned to folds
randomly each repeat). Same folds for all models. Secondary: same scheme with ordinary row-level KFold (shuffled).
LightGBM seed 0; random-search seed = split seed. Compute cap: whole run < 15 min on one thread.

## Uncertainty
Out-of-fold squared errors averaged across the 5 repeats per row; cluster bootstrap over mixes (2000 resamples, seed 0)
gives 95 % percentile intervals for each RMSE and for the paired difference RMSE(model) - RMSE(G1). The point estimate
must lie inside its interval (checked in code). Interval containing 0 = difference not established.
Interval calibration: for every model a 90 % prediction interval = prediction ± q90 of the absolute residuals on the
training part of that fold (naive, in-sample); empirical coverage on held-out rows is reported. Parameter stability:
parameters of P1-P3 per outer fold (25 fits): mean, SD, coefficient of variation.

## Numbered claims and decision rules
Equivalence margin (chosen before results): "about as well" = RMSE no more than 10 % above G1 (delta = 0.10 * RMSE(G1)).
- C1 (the claim, literal): P1 is equivalent to G1 under grouped CV: upper 95 % bound of RMSE(P1) - RMSE(G1) < delta.
  Holds if so; does not hold if the lower bound > delta (clearly worse than margin); otherwise undecided.
- C2: same test for P2 and for P3 (P3 is the only way the verdict can become "holds under conditions").
- C3: P1-P3 parameters stable: CV < 0.10 for every parameter.
- C4: 90 % intervals of P1 and G1 reach coverage in [0.85, 0.95].
- C5: the C1/C2 decisions are the same under random-KFold.
Verdict mapping: C1 holds -> holds; C1 fails but C2 (P3) holds -> holds only under conditions (extended model needed);
else -> does not hold. BASE score 0 if the best parametric model is worse than G1 beyond noise (CI of difference > 0 and
excluding the margin test) — then verdict label "simplification".

## Choices that could change the verdict and what I expect
- Metric: RMSE vs MAE; expect same ordering. Relative margin 10 %: with 5 % or 25 % I expect the same verdict for P1.
- Split: random KFold lets GBT memorise same-mix rows, widening the gap further (expect G1 RMSE ~4-5 vs ~5-6 grouped);
  parametric models barely change. So split cannot rescue the claim; it can only enlarge the gap.
- Baseline tuning: untuned GBT would be a little worse; I expect P1 (RMSE ~ 10+) still far behind G1 (~5).
- P3 expected ~7-9: still beyond the 10 % margin. Expected verdict: does not hold; BASE = 0.
- Scorer: parametric fitted by squared error in MPa (not log-space); a log-space fit would change params, not the ordering.
- Tolerance 10 %: an extremely wide tolerance (>100 %) would be needed to make P1 pass.

## Elegance scoring (0-2 each; GOAL THEORY PARAMS READ BASE COST UNC), done after results; judged by an independent subagent.

---
## Review amendments (added after the independent plan review, still before the first model run)
Reviewer findings and what was changed (the text above is unchanged; where it conflicts, this section wins):
1. Age term too weak -> added saturating-age variants P1s (literal w/c, 4 params: A*exp(-B*w/c)*(1-exp(-k*age^m))) and
   P3s (effective binder + saturating age, 6 params). C1 now counts as "holds" if ANY literal variant (P1, P2, P1s) is
   equivalent to G1 (multiple chances favour the claim; this is deliberately generous to it). Also M0b (linear) is the
   reference showing whether P1 beats a plain linear fit.
2. Headline: the literal claim is w/c = water/cement with a age term (P1, P2, P1s). P3/P3s (slag, fly ash handled)
   are the "conditions" variant. This was already the C1/C2 split; stated explicitly.
3/4. Decision table (RMSE ratio R = RMSE(model)/RMSE(G1), cluster-bootstrapped so the margin moves with each resample):
   equivalent if upper 95 % bound of R < 1.10; clearly worse if lower bound > 1.10; else "not established".
   Verdict: C1 holds (any literal variant equivalent) -> "holds"; else any of P3/P3s equivalent -> "holds only under
   conditions"; else if all literal variants clearly worse -> "does not hold"; else "not established" (reported as such).
   BASE = 0 if the best parametric model is clearly worse than G1; BASE = 1 if equivalent but point estimate worse; 2 if
   equivalent-or-better with CI for difference including 0 or below. The 10 % margin is a convention, not derived; to
   ground it the code reports the replicate noise floor (RMSE implied by exact-duplicate rows) and the verdict is also
   reported under margins 5 % and 25 %. What would make me say "holds": upper bound of R < 1.10 for a literal variant.
5. Uncertainty: the bootstrap resamples evaluation mixes only (not training noise); I add per-repeat RMSE (spread over
   the 5 split seeds) as supplementary. Prediction-interval half-width is now the 90 % quantile of inner 3-fold grouped
   out-of-fold absolute residuals on the training part, for every model (not in-sample residuals); for GBT the config
   chosen by the outer tuning is reused for the inner residuals. C4 is descriptive (coverage reported; nominal 0.90),
   not a verdict input.
6. C3 dropped as a decision: parameter mean, SD, and share of fits at a bound are reported descriptively; the CV is
   shown only for parameters whose mean is not near 0.
7. Added R1: ridge on [7 mix components, w/c, ln(age), age] with alpha tuned on 20 values by the same inner grouped CV
   (a tuned simple non-trees baseline). Tuning-budget difference stands: parametric models have no hyperparameters but
   get 8 optimiser restarts; stated as a limit.
8. Random KFold is leak-prone and excluded from the verdict (C5 informational). Grouping holds all ages of a mix
   out together, so it tests generalisation to new mixes, not to new ages of known mixes.
