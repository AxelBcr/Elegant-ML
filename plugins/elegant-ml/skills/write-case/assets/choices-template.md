---
slug: <kebab-case, same as the folder>
frozen: <YYYY-MM-DDTHH:MM, written just before the commit that freezes this sheet>
author: <agent or person who wrote the sheet>
reviewed_by: <case-judge (choices review) or a person, and the date; the report is in reviews/choices-review.md>
rubric: <rubric version the claimed pass used>
---

# Frozen choices: <case title>

Written and committed before the first run of the method; never edited afterwards. Choices made after the first run
go into the README's "Post hoc" section, labelled as such.

## Decision and regime

- **Decision line**: <what a wrong answer costs, in one line; "no cost function here" is a valid answer, and then the
  scorer row below carries the weight>
- **Regime**: <data size, hardware, time budget; the verdict holds for this regime only>

## Licence

| Fetch by script | Derive and commit results | Redistribute data | Clause quoted |
|---|---|---|---|
| yes / no / ambiguous | yes / no / ambiguous | yes / no / ambiguous | <the licence sentence that decides it> |

Any "ambiguous" goes to the user, with the clause quoted, before the first download.

## Key claim

- **Claim**: <the claim the case stands on, with its location in the source>
- **Statistic**: <what decides it, how per-unit results are combined, the interval and its level>
- **Rule**: <which interval outcome counts as match, contradicted, inconclusive>

## Verdict-deciding choices

One row per choice that could change the verdict or a gate. The first four rows are required.

| Choice | Fixed value | Why | Alternative | Verdict under the alternative (expected) | Flip test |
|---|---|---|---|---|---|
| Scorer | | | | | rerun / argued / not run |
| Baseline family | | | | | |
| Baseline tuning budget | <trials or hours, same as the method's> | | | | |
| Tolerances (per seed or pooled) | | | | | |
| <constraint convention, split, metric variant> | | | | | |

## Reviewer's baseline

<The reviewer names one baseline the author would not have picked and that could beat the method, with its tuning
budget. It joins the baselines above.>

## Review notes

<Each finding of reviews/choices-review.md, with how it was resolved before the commit.>
