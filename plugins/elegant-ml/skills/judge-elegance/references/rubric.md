# The elegance rubric

Rubric version: 0.2.0. Bump this line (to the plugin version that ships the change) whenever an anchor, a band or a
gate changes; every scorecard and every case's front matter names the version it was scored under, so an old score
stays readable after the rubric moves. History: 0.1.1 (GOAL and BASE gates), 0.2.0 (UNC 2 needs a passed held-out
calibration check within a tolerance fixed before the run; COST 2 accepts a rented 4-thread CPU machine).

Seven criteria, each scored 0, 1 or 2, each score backed by evidence a reader can check (a quote with its page or
table, a file and line, a run's output). A score without evidence counts as 0.

| Code | Criterion | The question |
|---|---|---|
| GOAL | Optimises the true goal | Is the quantity the method optimises the one the problem is judged on? |
| THEORY | Theory-grounded | Does its structure come from a named law, theorem or mechanism whose assumptions hold here? |
| PARAMS | Few parameters | Does every parameter earn its place and can the data pin it down? |
| READ | Interpretable | Can a domain expert read the mechanism and predict how the output moves? |
| BASE | Beats a strong baseline | On the real metric, held out, does it match or beat the strongest reasonable alternative? |
| COST | Cheap to reproduce | Can anyone rerun it from public inputs with one command on modest hardware? |
| UNC | Calibrated uncertainty | Does it say how sure it is, with coverage checked on held-out data and found to hold? |

## GOAL: optimises the true goal

Write two lines first: the loss or objective the method trains or tunes on, and the metric the problem is judged on
(a cost, a utility, the competition metric, a constraint violation rate). Then compare them.

- **0**: a proxy (accuracy, MSE, likelihood) with no link shown to the judged metric, and evaluation on the proxy only.
- **1**: a proxy, evaluated on the judged metric; or a proxy linked to it by an argument without proof.
- **2**: the judged metric itself is optimised (decision-focused learning, policy search on cost, direct metric
  optimisation), or a theorem makes the proxy equivalent: the proxy is the scoring rule induced by the decision's own
  cost (for a one-period newsvendor, the pinball loss at the critical fractile, whose minimiser is the cost-optimal
  order).

Trap: a pipeline that forecasts and then decides separately scores 1 at most, unless its training loss is the
cost-induced scoring rule above. A generic proper scoring rule (log score, CRPS, mean pinball over many levels) ranks
whole distributions, and with a misspecified model it can rank forecasts differently from the decision cost: it
scores 1.

## THEORY: theory-grounded

- **0**: the structure is generic capacity (a deep net, a big ensemble) with nothing problem-specific.
- **1**: motivated by theory in words (seasonality, mean reversion, diminishing returns) without a derivation, or
  derived from a named result whose assumptions were never checked on this data.
- **2**: derived from a named, citable result (a conservation law, an SDE family, a queueing law, a symmetry or
  invariance, an optimality theorem), and its key assumptions are checked on the data (residual diagnostics,
  stationarity tests, the invariance holding on held-out shifts).

Evidence: the reference (textbook chapter, paper and equation number) and the check that was run.

## PARAMS: few parameters

Count the fitted parameters p (for tree ensembles and nets, also report the effective degrees of freedom or the
number of leaves and weights) and the number of independent observations n.

- **0**: p is large against n and only heavy regularisation or early stopping keeps it in check, or nobody counted.
- **1**: moderate p; estimates are stable but several parameters have no meaning of their own; or each parameter has
  a meaning while the stability of the estimates is unreported.
- **2**: each parameter has a meaning and units, and the estimates are stable: narrow confidence intervals, or small
  spread across bootstrap resamples or time folds.

Trap: a "simple" model fed hundreds of hand-made features hides its parameters in the feature engineering; count
them.

## READ: interpretable

- **0**: a black box; the only story is its score.
- **1**: post-hoc explanations (feature importance, SHAP, partial dependence) over a black box.
- **2**: the parameters themselves read as domain quantities (a mean-reversion half-life in days, a seasonal
  amplitude in units sold, an elasticity), and an expert can say in advance how the output moves when an input
  moves.

## BASE: beats a strong baseline

The baseline must be the strongest reasonable alternative for this problem, tuned with the same effort: a tuned
gradient-boosted model, the seasonal naive and ETS for forecasting, the top public kernels of a Kaggle competition,
the baselines from the field's reality-check papers. Compare on the judged metric, out of sample (time-ordered
splits for time series), with uncertainty: several seeds, folds or a bootstrap interval.

- **0**: no baseline, a weak or untuned one, in-sample results, or the method loses beyond noise.
- **1**: matches the strong baseline within noise. With fewer parameters or more insight, that is already a win
  for elegance.
- **2**: beats the strong baseline beyond noise on the judged metric.

Trap: Kaggle public-leaderboard scores; use the private leaderboard. Trap: beating a baseline on the proxy metric
while losing on the judged one.

## COST: cheap to reproduce

- **0**: needs private data, paid APIs, or GPU-days; or no code and too vague to rebuild.
- **1**: public data and code, but hours of compute, a GPU, or manual steps.
- **2**: public data, pinned dependencies, one command, under an hour on a laptop CPU. A run on a rented CPU machine
  limited to 4 threads stands in for the laptop; say which hardware the time comes from.

## UNC: calibrated uncertainty

- **0**: point outputs only.
- **1**: intervals, quantiles or sampled trajectories whose calibration was never checked, or was checked and fails
  the tolerance set before the run.
- **2**: coverage checked on held-out data and within the tolerance set before the run (empirical coverage of the
  nominal intervals, PIT histogram, CRPS against a baseline), or a finite-sample guarantee (conformal prediction)
  whose assumptions hold or are corrected for (time series break exchangeability: use a time-series variant and
  still check coverage). The criterion is calibration: a check that was run and failed scores 1.

N/A when the problem has no uncertainty to report (a deterministic combinatorial optimisation, for example). Say why.

## Scoring

- **Score** = sum over applicable criteria, out of 2 per applicable criterion; report both `x / max` and the
  percentage. A criterion is N/A only with a one-line reason.
- **Bands** (rules of thumb): 80 % and above exemplary; 60 to 79 % elegant; 40 to 59 % partly elegant; under 40 %
  not elegant.
- **Gate BASE**: in a verified pass, or in a claimed pass whose source shows the method losing, BASE = 0 makes the
  verdict "simplification" whatever the total. Elegance is the least machinery that still solves the problem; a
  method that loses to a strong baseline has dropped part of the problem. In a claimed pass where BASE = 0 for want
  of located numbers or of a strong baseline, the verdict is "unverified": the source has yet to show the comparison.
- **Flag GOAL**: GOAL = 0 adds the flag "proxy-optimised" to the verdict.

## Two passes

1. **Claimed**: scored from the source alone (paper, write-up, repo), before any reproduction. Every score cites the
   source. Unverifiable claims score as if absent.
2. **Verified**: rescored after the reproduction, from the case's own runs. Report both rows; the gap between them
   is itself a finding (a claimed 2 on BASE that became 0 means the result did not reproduce).

## Pseudo-elegance: red flags

- **Elegance by omission**: the simple method solves an easier problem (shorter horizon, no lead time, no
  constraint, a cleaned subset of the data).
- **Leakage**: future information in the features, target encoding fitted on the full set, random splits on time
  series, normalisation statistics from the test period.
- **Weak or untuned baselines**, or baselines from an older paper run with default settings.
- **Hidden capacity**: the complexity lives in preprocessing, features or a pretrained component nobody counts.
- **Leaderboard overfitting**: many submissions tuned on the public leaderboard; private-leaderboard shake-up.
- **Cherry-picked series or seeds**: results on a few hand-picked items, a single seed, or a single split.
- **Theory as decoration**: a named law in the introduction that the model does not use, or whose assumptions fail
  on the data.

Each red flag found goes in the scorecard's "Red flags" line with its evidence, and lowers the criterion it touches.

## Scorecard format

```markdown
### Scorecard: <candidate or case>  (pass: claimed | verified; rubric: <version>)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 0/1/2 or N/A | <quote + location, or run output> |
| THEORY | | |
| PARAMS | | |
| READ | | |
| BASE | | |
| COST | | |
| UNC | | |

Score: x / max (pp %). Verdict: exemplary | elegant | partly elegant | not elegant | simplification | unverified. Flags: <proxy-optimised, red flags>.
Red flags: <each with evidence, or "none found">.
Open checks: <what would change a score, and how to run it>.
Alternative readings: <each other reasonable reading of an anchor or a frozen choice, the score it gives, and why the pre-set one governs>.
```

Alternative readings are recorded and never adopted: the pre-set rules govern, and the readings show a reader how
far the score would move under another reasonable choice.
