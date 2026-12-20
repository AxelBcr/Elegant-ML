# Elegant ML Solution

![Claude Code plugin](https://img.shields.io/badge/Claude%20Code-plugin-8A63D2)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)
![uv](https://img.shields.io/badge/deps-uv-DE5FE9)
![Version 0.3.1](https://img.shields.io/badge/version-0.3.1-informational)

A Claude Code plugin marketplace with one plugin, `elegant-ml`: skills and agents that teach an agent what an
elegant solution to an ML, optimisation or AI problem is, how to find one, how to judge it and how to reproduce it.

An elegant solution solves the real problem with the least machinery, and its structure comes from understanding
the problem. The plugin makes that checkable with seven criteria, searches arXiv, statistical laws and theory, Kaggle
top solutions and GitHub for candidates, verifies each one on its primary source, scores it with an independent
judge, and records it as a case with a runnable reproduction.

> [!NOTE]
> **The founding example.** Axel reported that an XGBoost quantile model with conformal calibration forecasts demand
> better than a seasonal Ornstein-Uhlenbeck SDE, while the SDE gives the lower total inventory cost once the same
> Bellman decision step acts on either forecast. [Case 1](cases/inventory-sde-vs-xgboost-cqr/README.md) reran it on
> public demand data: the forecast part held and the cost part was contradicted (XGBoost plus CQR 6.19M against
> 11.17M for the SDE, all 20 seeds agreeing). A base-stock policy tuned directly on cost was the most elegant arm.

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
| `reproduce-case` | a frozen-choices sheet reviewed before any run, a uv project per case, baselines first, parameter-recovery tests, a run record per run, a lint, a verdict |
| `write-case` | the case write-up with its first-screen card, the templates, the cases index and the dropped-candidates log |

## Agents

| Agent | Role |
|---|---|
| `case-finder` | read-only search of one source family, every candidate verified on its primary source |
| `case-judge` | independent read-only scoring, kept apart from the finder's and the reproducer's reasoning, and the review of a case's frozen choices before its first run |
| `case-reproducer` | builds and runs a case's reproduction and fills its results |

## Workflow

1. Frame the problem: decision, judged metric, data size, known mechanisms, constraints, strong baseline.
2. Search wide with one `case-finder` per source family; verify every candidate.
3. Score the candidates with `case-judge` (claimed pass) and pick one.
4. Write the case and its reproduction plan (`cases/<slug>/README.md`, status `planned`).
5. Freeze the verdict-deciding choices in `cases/<slug>/choices.md` (scorer, baseline family and tuning budget,
   tolerances, licence), have `case-judge` review them (`reviews/choices-review.md`), commit both.
6. Reproduce it with `case-reproducer`; every run goes through the run-record wrapper into `results/runs.jsonl`.
7. Run the lint, then score it again with `case-judge` (verified pass, with alternative readings, saved in
   `reviews/judge.md`).
8. Finish the write-up with its card, the cases index and the dropped-candidates log.

## Cases

Twelve cases across inventory control, finance, sports, recommender systems, scientific computing, earthquake
forecasting and calibration; the index with status and scores is [cases/README.md](cases/README.md), and every case
opens with an "At a glance" card (verdict, score, deciding choice, regime, main failure, checks). Candidates that
never became cases, with the reason, are in [cases/DROPPED.md](cases/DROPPED.md).

Each case is a write-up plus a self-contained uv project (Python 3.12). Datasets are public (or the user's own),
fetched by a script that checks their hash, and never committed.

## Repository layout

```
.claude-plugin/marketplace.json     the marketplace
plugins/elegant-ml/                 the plugin: .claude-plugin/plugin.json, skills/, agents/
cases/                              the cases: one folder each, plus the index
trials/                             trials of the plugin itself (fresh-agent-0.3: plugin against a hand-written brief)
AGENTS.md                           commands and rules for agents working on this repository
```

## Boundaries

The skills ask the user before using credentials (Kaggle API, cloud accounts, gated datasets), before any spend (GPU
rental, paid APIs) and before touching private data that belongs to other people.

## Status

Version 0.3.1: the five skills and the three agents, plus what the first twelve cases taught (a frozen-choices sheet
before any run, a run record and a lint as scripts, a first-screen card, a dropped-candidates log, a rubric version on
every score). Since 0.3.1 the two `case-judge` passes are required steps of a reproduction: the run record refuses
to run before a committed choices review, and the lint fails a finished case without its saved verified pass.
Cases: twelve run to a verdict and independently judged: two reproduced, four partly reproduced, six
not reproduced. No case reached the exemplary band (80 percent); the highest verified score is 11/14.

Fresh-agent trial of 0.3.0 (`trials/fresh-agent-0.3/`, 18 headless Claude Code runs on three public problems): with
the plugin named, runs took about 40 percent of the time and cost of runs given the hand-written brief and landed in
the same judged band, but fixed fewer of their deciding choices before the results (56 against 83 percent), and none
spawned the plugin's review or judge agents. Installed but unnamed, the plugin did not trigger. Version 0.3.1 makes
those two agents required; a rerun of problem A under 0.3.1 (3 runs per arm) waits until the weekly Claude limit
allows it.
