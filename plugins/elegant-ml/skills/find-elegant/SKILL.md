---
name: find-elegant
description: Find elegant solutions to an ML, optimisation or AI problem by a wide scan of four source families - arXiv papers with their citation graph, statistical laws and textbook theory, Kaggle top solution write-ups (private leaderboard), and GitHub - with every shortlisted candidate verified on its primary source (numbers located, baseline strength, leakage, retractions, replications) before it is ranked. Starts from a problem card (decision, judged metric, data size, known mechanisms, constraints, strong baseline). Use whenever someone asks how others solved a problem, what the winning or state-of-the-art approach is, whether a simpler or more principled method exists, or wants papers, Kaggle solutions or theory for a modelling, forecasting, optimisation or decision task.
---

# Finding elegant solutions

The goal is a candidate list that is wide (nothing important missed because of one phrasing or one source) and
trustworthy (every candidate checked on its primary source). Time spent here is cheap compared with reproducing the
wrong candidate. `references/sources.md` holds the endpoints, query syntax, limits and verification checks for each
source family; read the section of a family before searching it.

## 1. Problem card

Write it before searching; it is the brief for every finder and the yardstick for every candidate.

```markdown
- Decision or prediction: <what is decided or predicted, granularity, horizon>
- Judged metric: <what the outcome is judged on; if only a proxy is known, say so>
- Data: <size, granularity, period, number of units, share of zeros, what is simulated>
- Known mechanisms: <laws, dynamics, constraints, symmetries the domain suggests>
- Constraints: <lead times, capacities, latency, interpretability needs, compute>
- Strong baseline: <the strongest reasonable alternative, as a starting guess>
```

## 2. Search angles

A wide scan comes from many angles, decided before searching:

- **Patterns**: go through the `elegant-ml` skill's patterns (`../elegant-ml/references/patterns.md` from this
  skill's folder) and keep each pattern that fits the card; each kept pattern gives queries (for a decision with
  asymmetric costs: "decision-focused learning", "predict then optimize", "newsvendor quantile").
- **Vocabulary across fields**: the same problem has names in ML, statistics, operations research, econometrics and
  control (inventory: "replenishment", "stock control", "newsvendor", "lot sizing", "base-stock"). Use each.
- **The judged metric**: search by the metric itself ("expected cost", "CRPS", "quadratic weighted kappa").
- **The mechanism**: search by the law or model family ("Ornstein-Uhlenbeck demand", "queueing staffing").
- **The repeated calculation**: name what the usual method computes again and again (a refit per left-out row, a retuning per
  price, a simulation per setting), then search for the identity that gives it in one pass ("leave-one-out closed form").
- **Reality checks**: search for critiques and failed reproductions of the leading approach.

Write the angles down; at least five per source family.

## 3. Scan four source families

| Family | Where (details in `references/sources.md`) |
|---|---|
| Papers | arXiv API and listings; Semantic Scholar for the citation walk; Hugging Face Papers for linked code |
| Theory | free textbooks and the classic results table; a textbook chapter often holds the elegant closed form a paper builds on |
| Kaggle | the kaggle.farid.one index, then the write-ups (private leaderboard) and the winners' repositories |
| GitHub | repository search with qualifiers; reproduction signals |

When agents are available, run one `case-finder` agent per family in parallel, each with the problem card, its
family and its angles. Otherwise scan the families one after another.

Then **snowball** from the three strongest candidates: their references (what they build on) and their citations
(what improved on them, and who failed to reproduce them; the citing sentences say which).

**When to stop**: every family scanned with all its angles, and the last two angles or snowball steps brought no new
candidate. Report the counts: scanned, shortlisted, dropped and why, and append every dropped candidate that was a
serious contender to `cases/DROPPED.md` (format in the `write-case` skill) with its stage and reason. The log is the
denominator of any later "nothing better exists" claim: licence, login and cost filters remove candidates before a
judge ever sees them, and a reader needs to know how many.

## 4. Verify every shortlisted candidate

Verification happens before ranking, on the primary source: the paper, the write-up, the repository. For each
candidate fill the verification row of `references/sources.md` (numbers matched to the source's table, baseline
strength, leakage and split, retraction or withdrawal, independent replication, reviews, Kaggle private score, code).
Label it `verified`, `partly verified` (open check named) or `unverified` (reason given). An unverified candidate
stays in the table, labelled: a reader needs to know it exists and why it is not trusted.

## 5. Output

```markdown
## Candidates for <problem>

Problem card: <the card>
Angles: <per family>
Counts: scanned <n>, shortlisted <n>, dropped <n> (<reasons>)

| # | Candidate | Family | Primary source | Core idea | Claimed result (location) | Baseline (tuned?) | Verification | Patterns | Red flags |
|---|---|---|---|---|---|---|---|---|---|

Dropped (serious contenders only, for cases/DROPPED.md):
| Candidate | Stage dropped | Reason | Source of the decision | Date |
|---|---|---|---|---|

Gaps: <angles or sources that found nothing or could not be reached>
Next: score the candidates with judge-elegance (case-judge agent), claimed pass.
```

## Permissions

Searching and reading need no account. Ask the user before using Kaggle credentials (CLI, downloads), GitHub code
search or `gh` under their account, an OpenAlex or OpenReview account, or any paid service.
