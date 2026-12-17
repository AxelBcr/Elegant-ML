# Elegant ML Solution

![Claude Code plugin](https://img.shields.io/badge/Claude%20Code-plugin-8A63D2)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)
![uv](https://img.shields.io/badge/deps-uv-DE5FE9)
![Version 0.2.0](https://img.shields.io/badge/version-0.2.0-informational)

A Claude Code plugin marketplace with one plugin, `elegant-ml`: skills and agents that teach an agent what an
elegant solution to an ML, optimisation or AI problem is, how to find one, how to judge it and how to reproduce it.

An elegant solution solves the real problem with the least machinery, and its structure comes from understanding
the problem. The plugin makes that checkable with seven criteria, searches arXiv, statistical laws and theory, Kaggle
top solutions and GitHub for candidates, verifies each one on its primary source, scores it with an independent
judge, and records it as a case with a runnable reproduction.

> [!NOTE]
> **The founding example.** Axel reports that an XGBoost quantile model with conformal calibration forecasts demand
> better than a seasonal Ornstein-Uhlenbeck SDE, while the SDE gives the lower total inventory cost once the same
> Bellman decision step acts on either forecast. Accurate forecasts and good decisions are different targets; on
> small data, a readable mechanism can win on the one that matters. [Case 1](cases/inventory-sde-vs-xgboost-cqr/README.md)
> plans its reproduction on public data, with ablations that separate the possible causes.

## Install

```bash
claude plugin marketplace add AxelBcr/Elegant-ML-Solution   # private repo: your GitHub login (gh) must have access
claude plugin install elegant-ml@elegant-ml-solution
```

Inside a session: `/plugin marketplace add AxelBcr/Elegant-ML-Solution`, then
`/plugin install elegant-ml@elegant-ml-solution`. To try it without installing, from a clone:

```bash
claude --plugin-dir plugins/elegant-ml
```

Skills appear as `elegant-ml:<skill>` and agents as `elegant-ml:<agent>`.

## What counts as elegant

| Code | Criterion | In one line |
|---|---|---|
| GOAL | Optimises the true goal | It optimises the quantity the problem is judged on, or a proxy proven equivalent |
| THEORY | Theory-grounded | Its structure comes from a named law, theorem or mechanism whose assumptions hold |
| PARAMS | Few parameters | Each parameter has a meaning and the data pins it down |
| READ | Interpretable | An expert can read the mechanism and predict how the output moves |
| BASE | Beats a strong baseline | Out of sample, on the judged metric, it matches or beats the strongest alternative |
| COST | Cheap to reproduce | Public inputs, one command, modest hardware |
| UNC | Calibrated uncertainty | It says how sure it is, and the coverage is checked |

Each criterion scores 0, 1 or 2 with evidence; the anchors, bands and red flags for pseudo-elegance are in
[the rubric](plugins/elegant-ml/skills/judge-elegance/references/rubric.md).

## Skills

| Skill | For |
|---|---|
| `elegant-ml` | the entry point: the criteria, the principles, patterns that often make a solution elegant, the workflow, who does what |
| `find-elegant` | from a problem card to a wide, verified candidate list across arXiv, theory, Kaggle top write-ups and GitHub |
| `judge-elegance` | scoring a candidate or a case on the rubric, a claimed pass from the source and a verified pass after reproduction |
| `reproduce-case` | a reproduction plan with tolerances fixed in advance, a uv project per case, baselines first, parameter-recovery tests, a verdict |
| `write-case` | the case write-up, its template and the cases index |

## Agents

| Agent | Role |
|---|---|
| `case-finder` | read-only search of one source family, every candidate verified on its primary source |
| `case-judge` | independent read-only scoring, kept apart from the finder's and the reproducer's reasoning |
| `case-reproducer` | builds and runs a case's reproduction and fills its results |

## Workflow

1. Frame the problem: decision, judged metric, data size, known mechanisms, constraints, strong baseline.
2. Search wide with one `case-finder` per source family; verify every candidate.
3. Score the candidates with `case-judge` (claimed pass) and pick one.
4. Write the case and its reproduction plan (`cases/<slug>/README.md`, status `planned`).
5. Reproduce it with `case-reproducer`.
6. Score it again with `case-judge` (verified pass).
7. Finish the write-up and the cases index.

## Cases

Twelve cases across inventory control, finance, sports, recommender systems, scientific computing, earthquake
forecasting and calibration; the index with status and scores is [cases/README.md](cases/README.md). The founding
example (case 1) was not reproduced: on public demand data the XGBoost + CQR pipeline cost less than the seasonal OU
SDE, and a base-stock policy tuned directly on cost was the most elegant arm.

Each case is a write-up plus a self-contained uv project (Python 3.12). Datasets are public (or the user's own),
fetched by a script that checks their hash, and never committed.

## Repository layout

```
.claude-plugin/marketplace.json     the marketplace
plugins/elegant-ml/                 the plugin: .claude-plugin/plugin.json, skills/, agents/
cases/                              the cases: one folder each, plus the index
AGENTS.md                           commands and rules for agents working on this repository
```

## Boundaries

The skills ask the user before using credentials (Kaggle API, cloud accounts, gated datasets), before any spend (GPU
rental, paid APIs) and before touching private data that belongs to other people.

## Status

Version 0.2.0: the five skills and the three agents, with the judge's UNC and COST anchors made precise from the
first verified passes. Cases: seven run to a verdict and judged (one reproduced, one partly reproduced, five not
reproduced); five with code and runs in progress.
