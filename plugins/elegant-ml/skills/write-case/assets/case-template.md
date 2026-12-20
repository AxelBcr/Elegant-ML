---
title: "<one line naming the problem and the elegant idea>"
slug: <kebab-case, same as the folder>
status: planned            # planned | reproduced | partly-reproduced | not-reproduced
domain: <forecasting, inventory control, ranking, scheduling, ...>
problem: "<one line naming the decision or prediction and the metric it is judged on>"
sources:
  - <primary source: arXiv id, DOI, write-up URL, repo URL>
data:
  name: <dataset name>
  url: <direct download URL>
  licence: <licence>
  sha256: <hash of the downloaded file, filled in by the fetch script's first run>
score_claimed: <x/max>     # judge-elegance, pass claimed
score_verified: n/a        # judge-elegance, pass verified, after reproduction
rubric: <rubric version>   # the version line at the top of judge-elegance's rubric.md
plugin_version: <x.y.z>    # elegant-ml version the case is built under
updated: <YYYY-MM-DD>
---

# <Title>

## At a glance

- **Verdict**: <status> (<band or gate label of the verified score>)
- **Score**: verified <x/max or n/a>; claimed <y/max>; rubric <version>
- **Deciding choice**: <choice from choices.md that decides the verdict>; flips if <alternative> (<tested by rerun | argued | not run>)
- **Regime**: <data size, hardware and time budget where the verdict holds>
- **Main failure**: <the claim that failed, with its number, or "none">
- **Checks**: script <lint result and date, or "not run">; judge <independent judge pass and date, or "none">

## In one paragraph

<The problem, the elegant idea, the result, and the lesson, in five sentences at most.>

## The problem

- **Decision or prediction**: <what is decided or predicted, at what granularity and horizon>
- **Judged metric**: <the quantity the problem is judged on, with its formula>
- **Data**: <source, size, period, granularity; what is real and what is simulated>
- **Constraints**: <lead times, capacities, budgets, latency, anything that shapes the solution>

## The elegant solution

<The method in enough detail to rebuild it: model, equations, estimation, decision step. Name the law or theorem it
rests on, with a reference, and state its assumptions.>

## Baselines

<The strongest reasonable alternatives, how each is tuned, and why they are the right comparison.>

## Why it is elegant

<Scorecards from judge-elegance: the claimed pass, then the verified pass once reproduced. Keep the rubric's format.>

## Results

| Metric | Source's claim | Reproduced | Tolerance | Match |
|---|---|---|---|---|
| <judged metric> | <value + location in source> | <value or "pending"> | <agreed before the run> | <yes / no / pending> |

## Reproduction

<While planned: the reproduction plan (data, steps, models, evaluation protocol, ablations, tolerances, compute
budget, risks). Once reproduced: the exact commands, the run time and hardware, and where the outputs are.>

```bash
uv sync
uv run python -m <package>.fetch
uv run python -m <package>.run
```

## Post hoc

<Analyses chosen after the first run (extra arms, other conventions, rescored variants), each labelled with the date
and who approved it. They are reported beside the pre-set results and never change the verdict or the scores.>

## Lessons

<What generalises: the problem features that call for this pattern, and when it fails.>

## Limits and open checks

<What was simplified, what was left untested, which check would change the verdict.>

## Sources

<Numbered list: primary sources first, each with its link and what was taken from it.>
