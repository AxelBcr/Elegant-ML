---
name: elegant-ml
description: The entry point for finding, judging and reproducing elegant solutions to ML, optimisation and AI problems - what "elegant" means as seven checkable criteria, the principles behind them (optimise what the problem is judged on, structure before capacity on small data, the strongest baseline decides, primary sources and reproduction, calibrated uncertainty), patterns that often make a solution elegant, the workflow from problem to reproduced case, and which skill or agent handles each step. Use whenever someone asks for a better, simpler, more principled or more interpretable way to solve a modelling, forecasting, optimisation or decision problem, asks what the state of the art or the winning approach is, questions whether accurate predictions lead to good decisions, or starts a case in this plugin, even if they never say "elegant".
---

# Elegant solutions to ML, optimisation and AI problems

An elegant solution solves the real problem with the least machinery, and its structure comes from understanding the
problem. It is usually small, readable and cheap, and it holds up against the strongest alternative on the metric
that matters. This plugin turns that idea into checks, a search method and reproducible cases.

## The seven criteria

| Code | Criterion | In one line |
|---|---|---|
| GOAL | Optimises the true goal | It optimises the quantity the problem is judged on, or a proxy proven equivalent |
| THEORY | Theory-grounded | Its structure comes from a named law, theorem or mechanism whose assumptions hold |
| PARAMS | Few parameters | Each parameter has a meaning and the data pins it down |
| READ | Interpretable | An expert can read the mechanism and predict how the output moves |
| BASE | Beats a strong baseline | Out of sample, on the judged metric, it matches or beats the strongest alternative |
| COST | Cheap to reproduce | Public inputs, one command, modest hardware |
| UNC | Calibrated uncertainty | It says how sure it is, and the coverage is checked |

Scoring anchors, bands, gates and the scorecard format are in the `judge-elegance` skill's rubric
(`../judge-elegance/references/rubric.md` from this skill's folder).

## Principles

1. **The judged metric comes first.** A forecast exists to feed a decision; a model exists to serve a metric. When
   the training loss and the judged metric differ, the gap is where better solutions hide. A model with the best
   forecast loss can still make the costliest decisions.
2. **Structure before capacity when data is small.** A mechanism (a conservation law, an SDE, a queue, a symmetry)
   supplies what a few hundred observations cannot. Capacity wins when data is plentiful and the mechanism unknown;
   the elegant move is to tell which regime you are in.
3. **The strongest baseline decides.** A simple method that loses to a tuned gradient-boosted model has dropped part
   of the problem. Matching it within noise with a tenth of the parameters is already elegant.
4. **A claim counts once it is rerun.** Read primary sources, then reproduce. Reported numbers drift, baselines are
   often weak, leakage is common.
5. **Uncertainty is part of the answer** whenever a decision depends on it. Calibrate it and check the coverage.

## Patterns worth looking for

`references/patterns.md` (in this skill's folder) lists recurring shapes of elegant solutions (decide on the cost
directly, mechanistic models with few parameters, shrinkage and pooling, invariances, calibration wrappers,
reformulated targets, closed forms), each with the classic result behind it and the problem features that call for
it. Use it to generate search angles and to recognise elegance in a candidate.

## Workflow and who does what

| Step | Skill | Agent (when available) | Output |
|---|---|---|---|
| 1. Frame the problem | `find-elegant` (problem card) | | decision, judged metric, data size, known mechanisms, constraints, strong baseline |
| 2. Search wide, verify every candidate | `find-elegant` | `case-finder`, one per source family | candidate table with verification notes |
| 3. Score the candidates (claimed) | `judge-elegance` | `case-judge` | scorecards, ranked |
| 4. Write the case, plan the reproduction | `write-case` | | `cases/<slug>/README.md`, status `planned` |
| 5. Reproduce | `reproduce-case` | `case-reproducer` | uv project, results, verdict |
| 6. Score again (verified) | `judge-elegance` | `case-judge` | verified scorecard |
| 7. Finish the case | `write-case` | | final write-up, cases index |

Keep the judge independent: the agent that scores a candidate should be a different one from the agent that found or
built it, and should get the sources without the others' reasoning.

## Boundaries

Ask the user before using credentials (Kaggle API, cloud accounts, gated datasets), before any spend (GPU rental,
paid APIs) and before touching private data that belongs to other people. Public data and the user's own data need no
permission. Datasets are fetched by script and never committed.

## The founding example

The first case lives in the plugin's source repository (AxelBcr/Elegant-ML-Solution,
`cases/inventory-sde-vs-xgboost-cqr/README.md`); installed copies of the plugin carry this summary only. It is the
pattern in miniature: for a coupled inventory, demand and supply problem, the repository's author reports that an
XGBoost quantile model with conformal calibration (CQR) beats a seasonal Ornstein-Uhlenbeck SDE on forecast loss,
while the SDE, whose parameters read as domain quantities, gives the lower total cost once the same Bellman decision
step acts on either forecast. Its write-up separates the explanations (temporal dependence of the scenarios, the
quantile levels the decision needs, the mechanism's structure, the supply information each side gets) and plans the
ablations that test each.
