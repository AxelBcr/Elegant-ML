<div align="center">

# Elegant ML

**Find, judge and reproduce elegant solutions to ML, optimisation and AI problems, with a Claude Code plugin.**

[![Version](https://img.shields.io/badge/version-0.5.0-informational)](plugins/elegant-ml/.claude-plugin/plugin.json)
[![Claude Code plugin](https://img.shields.io/badge/Claude%20Code-plugin-8A63D2)](plugins/elegant-ml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)](https://www.python.org/)
[![uv](https://img.shields.io/badge/deps-uv-DE5FE9)](https://github.com/astral-sh/uv)
[![Cases](https://img.shields.io/badge/cases-13-2E7D32)](cases/README.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Install](#install) · [Quickstart](#quickstart) · [How it works](#how-it-works) · [The rubric](#what-counts-as-elegant) ·
[Cases](#case-library) · [Trial](#does-the-plugin-help) · [Contributing](#contributing)

</div>

An elegant solution solves the real problem with the least machinery, and its structure comes from understanding the
problem: a closed form, a law from statistics, a model with a handful of parameters that each mean something.
`elegant-ml` gives a coding agent the means to recognise one, search for one, score it against the strongest
baseline, and rerun it on public data until the claim holds or breaks.

**Know a method that wins with less machinery? [Propose it as a case](#contributing).**

## Highlights

- **A seven-criterion rubric** with 0/1/2 anchors, gates for proxy optimisation and lost baselines, and a list of
  red flags for pseudo-elegance.
- **A wide, verified search** across arXiv, statistical laws and textbooks, Kaggle top write-ups and GitHub, with
  every candidate checked on its primary source.
- **An independent judge** that scores a claim from its source, reviews the frozen choices before any run, and scores
  again from the reproduction.
- **Reproductions anyone can rerun**: one uv project per case, hash-checked public data, baselines first,
  parameter-recovery tests on simulated data, a run record per run and a lint.
- **Thirteen published cases** with their verdicts, the seven that did not reproduce included.
- **Two trials of the plugin itself** against a hand-written brief, published with their grades, the lost one included.

## Install

```bash
claude plugin marketplace add AxelBcr/Elegant-ML
claude plugin install elegant-ml@elegant-ml
```

Inside a session: `/plugin marketplace add AxelBcr/Elegant-ML`, then
`/plugin install elegant-ml@elegant-ml`. To try it from a clone without installing:

```bash
git clone https://github.com/AxelBcr/Elegant-ML
cd Elegant-ML
claude --plugin-dir plugins/elegant-ml
```

Running a case needs Python 3.12 and [uv](https://github.com/astral-sh/uv).

## Quickstart

Open your request with the entry skill:

```text
/elegant-ml:elegant-ml I forecast daily demand for 50 SKUs with XGBoost, then choose order quantities.
Is there a more elegant solution, and does it beat my pipeline on total cost?
```

The agent frames the problem (decision, judged metric, data size, strong baseline), searches the four source
families, scores the candidates, and proposes a case. With your go-ahead it freezes the verdict-deciding choices,
has them reviewed, builds and runs the reproduction, lints it and has it scored again.

> [!TIP]
> In the plugin trial, a request that did not name the plugin never triggered it. Start with `/elegant-ml:elegant-ml`
> or call a skill directly.

| Skill | Use it to |
|---|---|
| `/elegant-ml:elegant-ml` | start here: the criteria, the principles, common patterns of elegant solutions, the workflow |
| `/elegant-ml:find-elegant` | turn a problem card into a wide, verified list of candidates |
| `/elegant-ml:judge-elegance` | score a candidate from its source (claimed) or a case from its reproduction (verified) |
| `/elegant-ml:reproduce-case` | freeze the choices, build the uv project, run baselines and method, set the verdict |
| `/elegant-ml:write-case` | write the case with its first-screen card, update the index and the dropped-candidates log |
| `/elegant-ml:ml-project` | carry a whole project, from its data to a model that runs every day and is watched, with the fewest parts |
| `/elegant-ml:show-elegance` | show a result so that a newcomer sees why it works: a mostly visual notebook and one interactive page |
| `/elegant-ml:watch-training` | judge a training while it runs: better than a simple rival, a score to believe, who is missed, what to try next |

`ml-project` stands alone: call it directly for a model that has to run. [`projects/shop-orders/`](projects/shop-orders/)
is a project delivered by following it: the evening orders of 50 products, from the raw sales to the alarms. Its
[`report/`](projects/shop-orders/report/) is the first one made with `show-elegance`.

## How it works

```mermaid
flowchart LR
    P[Problem card] --> F[Search<br/>case-finder]
    F --> C[Claimed score<br/>case-judge]
    C --> S[Frozen choices<br/>choices.md]
    S --> R[Choices review<br/>case-judge]
    R --> X[Reproduction<br/>case-reproducer]
    X --> L[Run record<br/>and lint]
    L --> V[Verified score<br/>case-judge]
    V --> W[Case write-up<br/>and index]
```

| Agent | Role |
|---|---|
| `case-finder` | read-only search of one source family, every candidate verified on its primary source |
| `case-judge` | independent read-only scoring, kept apart from the finder's and the reproducer's reasoning, and the review of a case's frozen choices before its first run |
| `case-reproducer` | builds and runs a case's reproduction and fills its results |

Three rules carry the method:

1. **Choices are frozen before results.** The scorer, the baseline family and its tuning budget, the tolerances and
   the licence go into `choices.md`, reviewed by `case-judge` and committed before the first run. The run-record
   wrapper refuses to run without them, and every later choice is labelled post hoc.
2. **The strongest baseline comes first.** If it misses the level its source reports, the setup differs and the
   method waits.
3. **Every number traces to a recorded run.** Each run appends commit, data hashes, hardware, wall time and cost to
   `results/runs.jsonl`; the lint checks the write-up against it.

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

Each criterion scores 0, 1 or 2 with evidence. The total over the applicable criteria gives the band: 80 percent and
above exemplary, 60 to 79 elegant, 40 to 59 partly elegant, below 40 not elegant. A method that loses to a strong
baseline beyond noise (BASE 0) gets the verdict "simplification" whatever its total. Anchors, gates and red flags:
[the rubric](plugins/elegant-ml/skills/judge-elegance/references/rubric.md).

## Case library

Each case is a write-up with an "At a glance" card plus a self-contained uv project. Scores are verified by an
independent judge after the reproduction; the full index with claimed scores is [cases/README.md](cases/README.md),
and the candidates that never became cases are in [cases/DROPPED.md](cases/DROPPED.md).

| Case | Elegant candidate against its rival | Verdict | Verified | Finding |
|---|---|---|---|---|
| [inventory-sde-vs-xgboost-cqr](cases/inventory-sde-vs-xgboost-cqr/README.md) | seasonal OU SDE against XGBoost plus CQR, same Bellman step | not reproduced | 7/14 | XGBoost plus CQR costs 6.19M against 11.17M; a base-stock policy tuned on cost scores 9/14 |
| [bin-packing-two-thresholds](cases/bin-packing-two-thresholds/README.md) | two whole numbers against the packing rules FunSearch evolved | not reproduced | 11/14 | fixed in advance, the two numbers tie FunSearch on 5,000 items; Sum-of-Squares, a 1999 rule with nothing to set, uses 0.16 percent fewer bins |
| [etas-vs-neural-point-processes](cases/etas-vs-neural-point-processes/README.md) | ETAS, nine parameters, against five neural point processes | partly reproduced | 9/14 | ETAS leads AutoSTPP by 1.06 nats per event, mostly from its long memory of past events |
| [garch-evt-tail-risk](cases/garch-evt-tail-risk/README.md) | GARCH filter plus a generalised Pareto tail for VaR and ES | reproduced | 8/14 | violation counts match the paper in 24 of 24 cells; the volatility filter does most of the work |
| [intermittent-demand-metric-decides](cases/intermittent-demand-metric-decides/README.md) | quantile fit at the critical fractile against pooled regression | not reproduced | 7/14 | the quantile fit costs 4.7 percent more in stock decisions |
| [james-stein-batting-averages](cases/james-stein-batting-averages/README.md) | James-Stein shrinkage against MLE, empirical Bayes and boosted trees | partly reproduced | 9/14 | models trained on nine earlier seasons beat shrinkage in 15 of 15 seasons |
| [msd-item-knn-asymmetric](cases/msd-item-knn-asymmetric/README.md) | item-based kNN with an asymmetric cosine against EASE and iALS | partly reproduced | 11/14 | beats EASE by +0.0093 mAP@500 and iALS at 2,048 factors by +0.0014 |
| [naive-diversification](cases/naive-diversification/README.md) | 1/N against 13 optimised portfolio rules | not reproduced | 9/14 | under the pre-set convention, constrained mean-variance beats 1/N on two of four datasets |
| [ncf-vs-dot-product](cases/ncf-vs-dot-product/README.md) | a tuned dot product against NeuMF's learned similarity | reproduced | 5/14 | MF beats NeuMF by +0.018 HR@10; the training recipe moves the metric more than the combiner |
| [pinn-vs-finite-elements](cases/pinn-vs-finite-elements/README.md) | finite elements against physics-informed neural networks | not reproduced | 11/14 | FEM is faster by at least 1.22 decades; one tuned PINN goes below the P1/P2 round-off floor |
| [soccer-elo-ordered-logit](cases/soccer-elo-ordered-logit/README.md) | Elo plus an ordered logit against boosted trees | not reproduced | 10/14 | boosted trees win by 0.00145 RPS over 45,129 matches; a published 0.1925 traces to test leakage |
| [symbolic-regression-physical-laws](cases/symbolic-regression-physical-laws/README.md) | symbolic regression (PySR) against a tuned MLP and power-law OLS | not reproduced | 8/14 | PySR beats the tuned MLP in extrapolation, and power-law OLS ties PySR on the seven monomial laws |
| [temperature-scaling-calibration](cases/temperature-scaling-calibration/README.md) | one fitted temperature against binning and matrix calibrators | partly reproduced | 11/14 | best ECE across 11 networks; MS-ODIR has the lower NLL on 10 of them |

No case reached the exemplary band; the highest verified score is 11/14. Scores carry the rubric version they were
given under, and versions 0.1.1 and 0.2.0 differ on the UNC and COST anchors.

## Does the plugin help?

**Whole projects, `ml-project` (0.4.0): yes against no help, weakly against a plain page.** Fresh agents took three public
problems from the data to a model that runs and is watched. A judge that was not told the arm ran each delivery against a
checklist of 24 practices, frozen before the first run ([trial write-up](trials/ml-project/README.md)).

| Given to the agent (9 runs each) | Practices carried out | Cost per run |
|---|---|---|
| nothing | 54% | 1.23 USD |
| one page of plain instructions | 92% | 1.42 USD |
| `/elegant-ml:ml-project` | 98% | 1.61 USD |

Most of the gain comes from having the practices written down at all. The command adds 6 points to the plain page
(95% interval 2 to 11), in five practices that it spells out more precisely; on the problem kept unseen while it was
written, it adds 3 (-7 to 13). The trial grades practices; it did not compare how well the models predict.

**`show-elegance` and `watch-training` (0.5.0): not yet compared with a plain page of instructions.**

**Elegant solutions, the other commands (0.3): no measured gain yet.** 18 headless Claude Code runs on three public
problems, a plugin arm against an arm given a hand-written brief, each run scored by a blind judge
([trial write-up](trials/fresh-agent-0.3/README.md)).

| Measure | Plugin 0.3.0 (9 runs) | Hand-written brief (9 runs) |
|---|---|---|
| Deciding choices fixed before results | 27 of 48 (56%) | 53 of 64 (83%) |
| Judge score, mean | 8.4 of 14 | 8.8 of 14 |
| Numbers matching a results file | 189 of 195 | 184 of 188 |
| Time per run | 5.1 min | 12.4 min |
| Cost per run | 0.42 USD | 1.01 USD |

The plugin runs were faster and cheaper and landed in the same judged band, and none started the review or the
judge agent. Version 0.3.1 makes both required: the run record refuses to run before a committed choices review, and
the lint fails a finished case without its saved verified pass. A rerun of problem A under 0.3.1 (3 runs per arm)
showed the gate missed: no plugin run committed a choices review before its results, because none called the run
record or the lint, and deciding choices fixed before results fell to 9 of 18 against 16 of 17 for the brief.

## Repository layout

```
.claude-plugin/marketplace.json     the marketplace
plugins/elegant-ml/                 the plugin: .claude-plugin/plugin.json, skills/, agents/
cases/                              the cases: one folder each, the index and the dropped-candidates log
projects/                           whole projects delivered with ml-project, and worked examples with their report
trials/                             trials of the plugin itself
AGENTS.md                           commands and rules for agents working on this repository
```

## Boundaries

The skills ask the user before using credentials (Kaggle API, cloud accounts, gated datasets), before any spend (GPU
rental, paid APIs) and before touching private data that belongs to other people. Datasets are fetched by script into
git-ignored folders and keep their own licences, stated in each case's data section; some allow research use only.

## Contributing

The skills grew out of the case library (the 0.3 changes came from the first twelve cases), and thirteen cases cover a
small part of ML, optimisation and AI. The most
valuable pull request proposes a new elegant solution: a closed form, a statistical law, a model with a handful of
meaningful parameters, a well-chosen loss, in any field, that matches or beats a strong baseline on the metric the
problem is judged on. Claims that may fail are welcome too; seven of the thirteen cases did not reproduce, and each one
taught something about the rubric.

A pull request can stop at either level:

| Level | What it adds | Status |
|---|---|---|
| **Proposal** | `cases/<slug>/README.md` from the [case template](plugins/elegant-ml/skills/write-case/assets/case-template.md): the problem and its judged metric, the elegant candidate, its primary source with the claimed result located (table, figure or page), the strongest baseline, the public data with its licence, and a claimed scorecard under [the rubric](plugins/elegant-ml/skills/judge-elegance/references/rubric.md) | `planned` |
| **Reproduction** | the proposal plus a uv project: `choices.md` from the [choices template](plugins/elegant-ml/skills/write-case/assets/choices-template.md), reviewed and committed before the first run, the runs recorded in `results/runs.jsonl`, and the verified pass in `reviews/judge.md` | `reproduced`, `partly-reproduced` or `not-reproduced` |

A good candidate has:

- data anyone can download without a login, under a licence that allows the use;
- a reproduction whose hardware and wall time are stated; GPU runs and runs of several hours are welcome, and the
  compute shows only in the COST score (under an hour on a CPU earns COST 2, hours or a GPU COST 1);
- a primary source that states the result, and a baseline its own field would call strong.

The plugin does most of the work: start with `/elegant-ml:elegant-ml` on your problem, then `/elegant-ml:write-case`.
Check [cases/DROPPED.md](cases/DROPPED.md) first, since a dropped candidate needs new evidence to come back. Not sure
a candidate fits? Open an issue with the source and the claimed result, and the scoring can start there.

Fixes to the skills, the agents and the rubric are welcome as well; [AGENTS.md](AGENTS.md) holds the commands and
the writing rules. Before opening a pull request:

```bash
claude plugin validate .
claude plugin validate plugins/elegant-ml
python plugins/elegant-ml/skills/reproduce-case/scripts/lint_case.py cases/<slug>
cd cases/<slug> && uv run pytest
```

## Citation

```bibtex
@software{elegant_ml,
  author  = {AxelBcr},
  title   = {Elegant ML: find, judge and reproduce elegant solutions to ML problems},
  year    = {2026},
  version = {0.5.0},
  url     = {https://github.com/AxelBcr/Elegant-ML}
}
```

## License

[MIT](LICENSE). The licence covers the code, skills, agents, write-ups and result files written for this repository.
Datasets are fetched from their owners into git-ignored `data/` folders and stay under the terms listed in each case
README; those terms bind whoever runs the fetch. Quoted passages and published numbers stay the work of the cited
authors.

Exceptions:

- `cases/temperature-scaling-calibration/src/temperature_scaling_calibration/zoo_resnet.py` is BSD-3-Clause (notices
  in the file).
- `cases/symbolic-regression-physical-laws/` is GPL-3.0 ([its LICENSE](cases/symbolic-regression-physical-laws/LICENSE)),
  because `exact.py` contains code from [SRBench](https://github.com/cavalab/srbench).
- `projects/shop-orders/` contains sales and product names from [Online Retail II](https://doi.org/10.24432/C5CG6D)
  (Daqing Chen, UCI Machine Learning Repository), CC BY 4.0, reduced to 50 products and daily totals.
- `projects/clothes-doubt/` contains images from [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist),
  MIT, © 2017 Zalando SE ([its notice](projects/clothes-doubt/README.md)).
- `cases/bin-packing-two-thresholds/` contains packing rules and five Weibull instances from
  [FunSearch](https://github.com/google-deepmind/funsearch), © 2023 DeepMind Technologies Limited: the rules (`rules.py`, ported
  in `report/`) are Apache-2.0 ([the licence](cases/bin-packing-two-thresholds/LICENSE-APACHE-2.0)), modified; the instances
  (in `report/`) are CC BY 4.0. Its other rules come from [arXiv 2510.27353](https://arxiv.org/abs/2510.27353) (Herrmann and
  Pallez), CC BY 4.0.

The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may
contact Retrosheet at "www.retrosheet.org".
