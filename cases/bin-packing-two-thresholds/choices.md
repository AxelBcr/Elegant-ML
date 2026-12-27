---
slug: bin-packing-two-thresholds
frozen: 2026-12-27T15:23
author: Claude Code session (lead), who also builds the case
reviewed_by: an independent agent in the case-judge role (choices review), 2026-12-27; reviews/choices-review.md
rubric: 0.2.0
---

# Frozen choices: two whole numbers against FunSearch on online bin packing

Written and committed before the first run of the method; never edited afterwards. Choices made after the first run
go into the README's "Post hoc" section, labelled as such.

## Decision and regime

- **Decision line**: one bin opened too many costs one bin; nothing else is counted (no cost for time or for bins left
  open). The judged quantity is the number of bins used.
- **Regime**: items arrive one at a time, independent draws from a known distribution, whole sizes, every bin stays
  open for ever; 5,000 items (Weibull) or 500 items (uniform); laptop CPU, 4 threads, under one hour in all.

## Licence

| Fetch by script | Derive and commit results | Redistribute data | Clause quoted |
|---|---|---|---|
| yes | yes | yes (not done: fetched by script) | FunSearch repository: "All software is licensed under the Apache License, Version 2.0 [...] All other materials are licensed under the Creative Commons Attribution 4.0 International License (CC-BY)" |

The EoH heuristic and the two-threshold rule are copied from the paper itself (arXiv 2510.27353v2, CC BY 4.0). The
1,000 test instances are simulated here. The authors' own code (gitlab.inria.fr) needed a login on 2026-12-27 and was
left unread.

## Key claim

- **Claim**: on Weibull(3, 45) items with bins of 100 and 5,000 items, ab-WorstFit with a = 1 and b = 21 uses 0.12 %
  fewer bins on average than c14, the heuristic FunSearch evolved for this distribution (arXiv 2510.27353v2, section
  4.3, p. 14, and Fig. 10d). How the source chose (a, b) reads two ways: once per distribution, on the instances it
  reports ("over 1000 runs", p. 14), or in hindsight for every instance ("separately for each problem instance", p. 15).
  This case fixes one pair per distribution. The hindsight choice is run only if a target is missed, to explain it.
- **Statistic**: gap = 100 x (1 - mean bins of the rule / mean bins of the rival), both on the same 1,000 fresh
  instances in the same arrival order. Interval: 95 % percentile bootstrap over instances (10,000 resamples, pairs kept).
  Reported beside it: the difference of the mean ratios to BestFit and the median ratio, the source's own summaries.
- **Rule**: match when the gap lies within the tolerance and the interval stays above 0; contradicted when the interval
  lies wholly below 0; anything else is inconclusive.

## Targets and tolerances

| # | Rule against rival | Source | Tolerance (points) |
|---|---|---|---|
| T1 (key) | Weibull: ab-WorstFit(1, 21) against c14 | 0.12 % | 0.05 |
| T2 | Weibull: ab-WorstFit(1, 21) against EoH | 0.15 % | 0.05 |
| T3 | Weibull: ab-WorstFit(1, 21) against BestFit | 3.39 % | 0.20 |
| T4 | Uniform: ab-FirstFit(5, 24) against c12 | 0.71 % | 0.15 |
| T5 | Uniform: ab-FirstFit(5, 24) against BestFit | 2.71 % | 0.20 |

Why these tolerances: the boxes of Fig. 10d suggest a spread near 0.3 % per instance, so about 0.01 point of standard error
over 1,000 instances, on each side; 0.05 leaves room for two independent samples and for the unknown rounding of sizes.

Setup check before any target, on DeepMind's public instances, exact equality required: BestFit 2067.0 and c14 2001.4
mean bins on the 5 Weibull instances; BestFit 212.0 and c12 207.45 on the 20 OR3 instances (outputs printed in the
FunSearch notebook).

Status: reproduced when T1 to T5 all match; not-reproduced when T1 is contradicted; partly-reproduced otherwise when at
least one target matches.

## Verdict-deciding choices

| Choice | Fixed value | Why | Alternative | Verdict under the alternative (expected) | Flip test |
|---|---|---|---|---|---|
| Scorer | number of bins used, averaged over instances | the problem's own objective | the source's: mean and median of per-instance ratios to BestFit | same, the ratios barely vary | rerun |
| Baseline family | BestFit, FirstFit, WorstFit, c12 or c14, EoH (Weibull), Sum-of-Squares (Csirik et al., 1999), its variant SS' that never makes a level no items can complete (Uniform), and the reviewer's baseline. BASE: take the rival with the fewest mean bins on each of the two distributions and the paired interval of the gap; 2 if above 0 on both, 0 if wholly below 0 on either, 1 otherwise | the source compares with greedy rules and LLM rules only; Sum-of-Squares is older, has no parameter and an asymptotic theorem for this setting | the source's family, without Sum-of-Squares | unknown: Sum-of-Squares could win, above all with many items | rerun |
| Baseline tuning budget | 25 settings on 100 development instances for the reviewer's baseline; the other rivals have no parameter. The rule keeps the published integers | FunSearch evolved c14 on 5 instances and c12 on 20, with about a million samples | the rule chosen again here: a in 0..10, last banned hole in a..40, three fallback orders, the same 100 development instances, scored on the same 1,000 | same sign, slightly larger gap | rerun |
| Tolerances (per seed or pooled) | pooled over 1,000 instances | the source pools 1,000 | per instance: T1 holds if the rule uses fewer bins than c14 on more than half of the instances | holds, with some instances the other way | rerun |
| Whole sizes from the Weibull law | truncate to an integer, then clip to 1..100 | the mean of DeepMind's 25,000 public Weibull items is 39.75; truncation gives 39.68, rounding 40.18, five standard errors away | round to nearest | same sign, T1 may leave its tolerance | rerun |
| Items too large for the band | the published priority functions, taken literally: when every bin, the empty one included, falls in the banned band, the first bin in opening order takes the item. This touches items of 79 and more on Weibull (0.45 % of them) and none on Uniform | Algorithms 4 to 6 give -2 to all of them and the first maximum wins. The listings ban a < hole < b for first and best fit, a < hole <= b for worst fit | open a new bin, as the prose says | gap smaller by a few hundredths of a point | rerun |
| Number of items | 5,000 and 500 | the source's | 100 to 20,000 items (200 instances each) and 100,000 (10 instances) | the rule loses to BestFit under about 100 items (the source says so); against Sum-of-Squares the order may flip as items grow | rerun |
| UNC criterion | an interval for the bins a new instance will need: mean +/- 1.96 standard deviations over 200 development instances. 2 if it covers 93 to 97 % of the 1,000 test instances on both distributions, 1 otherwise | the rule itself gives no forecast; whoever orders the bins needs one | N/A, as for a deterministic optimisation, which would move the maximum to 12 | the total moves, the verdict stays | argued |

## Ablations, one per explanation

1. The banned band is the reason: the full rule against the same rule with no band. Expected: most of the gain goes.
2. The tight fit needs its tolerance: the full rule against exact fits only (a = 0, same last banned hole).
3. The order used past the band matters little: first, best and worst fit with the same banned holes (2 to 21 on
   Weibull, 6 to 23 on Uniform). "Little" means the three stay within 0.12 point of each other, the size of the key gap.
4. Few small items is the condition (H2 of the source, p. 13): Uniform{1..100}, bins of 150, 500 items, where small items
   are common; published integers of the uniform case, and integers chosen again. Expected: the gain over BestFit goes.
5. The two integers are pinned by the data: the choice on development instances repeated on 200 bootstrap resamples of
   them; the spread of a and of the last banned hole is reported.
6. Transfer: the published integers, unchanged, on Uniform(40, 120) with bins of 250 and Weibull(5, 60) with bins of
   300, two of the source's other settings, beside the two integers chosen again there, c12 or c14, EoH and
   Sum-of-Squares.

## Reviewer's baseline

**Weighted Sum-of-Squares** ("hard-to-fill" in the review). With $N(h)$ the number of open bins at level $h$ and $F(g)$ the
share of items of size at most $g$ under the known law, each level gets the weight
$w(h) = \max(F(C - h), 10^{-4})^{-\gamma}$, large when few items could still fit. Each item goes where
$\sum_{0<h<C} w(h) (N(h)^2 + \lambda N(h))$ ends smallest, ties to the highest level. $\gamma = \lambda = 0$ is
Sum-of-Squares. Budget: $\gamma$ in {0, 0.5, 1, 2, 4} and $\lambda$ in {0, 1, 4, 16, 64}, 25 pairs on the 100 development
instances of each distribution, the fewest mean bins kept, then one scoring on the 1,000.

## Review notes

1. Base rule over two distributions: adopted as written (row "Baseline family").
2. Same band for the three orders, threshold of 0.12 point, range of the band defined by its last banned hole: adopted.
3. Two readings of the source's choice of (a, b): both named in the claim; the hindsight choice only explains a miss.
4. "Asymptotic" added; SS' added on Uniform; 100,000 items added on 10 instances. The review solved a linear programme on
   the two size laws and found zero optimal waste; that figure is the reviewer's and is not used here.
5. Ties of Sum-of-Squares: the code ranks by change of the sum, then by highest level, and a test compares it with the
   definition recounted bin by bin.
6. Boundary corrected to 79 on Weibull, none on Uniform; README step 4 now says what the listings do.
7. Mean and median ratios to BestFit reported beside the frozen gap.
8. Uniform{1..100} added; "without any tight fit" removed, exact fits always stay allowed.
9. Reason of the tolerances written; the per-instance alternative has its threshold.
10. UNC conditions frozen.

Claimed score, same reviewer, from the source alone: 7/14, verdict "unverified" (BASE gate).
