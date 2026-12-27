# Trial: does a fresh agent carry an ML project from the data to its operation?

Two questions, in this order.

1. **Baseline.** Of the 24 practices in `CHECKLIST.md`, which ones does a fresh coding agent already carry out, and which
   ones does it miss, without help and with elegant-ml 0.3.1?
2. **Proof.** Once the plugin has been changed to close what is missed, does it do better than no plugin, and better than
   one page of plain instructions (`brief.md`)?

This page, the checklist, the problems, the brief, the judge's prompt and notes, and the script are committed before the
first run that counts. The readings below are fixed with them.

## Arms

| Arm | Gets |
|---|---|
| N | the problem and the working conditions (`common.md`) |
| P | the same, opened with `/elegant-ml:elegant-ml`, with the plugin 0.3.1 (commit b5d8a6e) loaded |
| B | the same as N, followed by `brief.md`: the checklist's practices as plain instructions, one page |
| Q | the same as N, opened with the command of the new plugin version, loaded from its commit (proof only) |

Arm B is a strong rival on purpose: it says in plain words what the judge looks for. The plugin earns its place only
where it does better than that page.

## Problems

| Id | Problem | Data | Used in |
|---|---|---|---|
| R | hourly bike rentals for the next day | UCI 275, CC BY 4.0 | baseline and proof |
| C | which clients to call today | UCI 222, CC BY 4.0 | baseline and proof |
| E | carbon monoxide without the analyser | UCI 360, CC BY 4.0 | proof only, unseen during the build |
| S | one question on wine, answered once | UCI 186, CC BY 4.0 | proof only, a control: the plugin has to stay small |

Each has a trap that the data's own documentation gives away (a column known only afterwards, an order in time, a code
for missing values). The traps are in `judge-notes/`, committed with this page.

## Runs

`trial.py` starts headless Claude Code sessions (`claude -p`, model Sonnet 5.6, `--setting-sources project`), each in an
empty git folder outside this repository: 200 turns, 75 minutes, 15 USD at most, one CPU thread, four at a time on two
logical CPUs. The user's own `CLAUDE.md` loads in every arm (general coding advice: think first, keep it simple).

- Baseline: arms N, P and B, problems R and C, 3 runs each: 18 runs.
- Proof: arms N, B and Q, problems R, C and E, 3 new runs each: 27 runs. Control S: 2 runs each of N, B and Q.

A run is stopped when it reached none of its limits and has no result event or ends on an error of the service. It is not
judged; it is replaced under a new number, and both are listed. Every other run counts, those that hit a limit included.
Pilot runs (number 90) are never counted. `collect` receives the names of the runs: baseline, proof (R, C, E) and
control S are collected separately.

## Judge

One fresh session per delivery (Opus 5.6) that works in a clone of the delivery under a random name, runs the code and
grades the 24 items from 0 to 2. The clone keeps the commits. It does not know the arm, and files typical of an arm can
give it away. The first valid verdict counts. Six deliveries of the baseline,
`random.Random(0).sample(sorted(names of the 18 counted runs), 6)`, are judged a second time, to measure only how far two
judges agree. The number of grades given without a test ("read only") is reported per arm. A delivery whose judges give no
valid verdict is judged again until one does.

## Readings, fixed now

An item is **met** at grade 2. A run's score is the share of its applicable items that are met. An arm's score is the mean
over problems. Intervals: 95 percent, Student, variance pooled inside each problem and arm. They cover new runs on these
problems; other problems are outside their reach.

Baseline:

- On the 6 runs of arm N, an item met in 5 or 6 is **already done**: it stays out of the plugin. Met in 2 or fewer, it is
  **missed**: that is what the plugin must bring. Between the two it is **unsteady**: a check is enough.
- If N scores 90 percent or more, agents need nothing: the project stops here and Axel is told.
- If B scores 90 percent or more, one page of instructions is enough: the page itself becomes what the command loads, and
  scripts are added only for the items that B misses in 3 runs of 6 or more.
- P is descriptive: its table and its differences with N and B are reported, and no decision rests on them.
- If two judges agree (met or missed) on fewer than 80 percent of the items, an item on which they disagreed in 2 or more
  of the 6 deliveries is called unsteady, whatever its count.

Proof:

- **Q helps** if the interval of Q minus N lies above 0 and the difference on E alone is above 0. If only the first holds,
  the report says "helps on the problems it was built on" and claims nothing more.
- **Q beats the page**: the same two conditions on Q minus B. **Q is worse**: the interval lies below 0. **Q equals the
  page**: the interval contains 0 and stays within 10 points of it. Anything else is **undecided**. Unless Q beats the page,
  the page is the default product, and the report to Axel says so.
- Control S: Q passes if both runs are graded 2 on E1.
- Also reported for each arm: cost, time, lines of code, dependencies.

## Baseline, 26 December 2026

18 runs, none stopped, none at a limit. Tables: [summary](results/baseline/summary.md),
[runs](results/baseline/runs.csv), [every grade and its reason](results/baseline/grades.csv).

| Arm | Items met, of 24, per run | Mean | Cost per run |
|---|---|---|---|
| N, no help | 14, 15, 10 (R); 13, 11, 13 (C) | 53% | 1.04 USD |
| P, elegant-ml 0.3.1 | 13, 10, 12 (R); 13, 14, 15 (C) | 53% | 1.76 USD |
| B, the page | 23, 20, 24 (R); 22, 22, 20 (C) | 91% | 1.48 USD |

- B minus N: +38 points (+28 to +49). P minus N: +1 point (-9 to +10).
- Already done without help (5 or 6 runs of 6): D3, M3, M5, L2, L4, O1, O7, E1. Missed (2 or fewer): D1, M1, M2, M4, L1, L3,
  L5, O2, O6, E2. Unsteady: D2, D4, O3, O4, O5, W1.
- Two judges gave the same met or missed on 141 of 144 items.

**Reading, as fixed above.** N is far from 90 percent, so the work goes on. B passes 90 percent, narrowly: a page of
instructions is enough, and it becomes what the command loads. B misses one item in 3 runs or more: D4 (4 of 6), each time
because something was changed after the final test had been read. A script cannot see that, so the command answers it in
words. No script is added.

Arm Q is therefore a page too, `plugins/elegant-ml/skills/ml-project/SKILL.md`: the brief's content, corrected with these
verdicts, with a first user's notes and a tester's findings on `projects/shop-orders/`, and closed by a list of things to
break before delivering. It is frozen before the first run of the proof; its commit is in `trial.py`.

## Proof, 27 December 2026

27 new runs and 6 control runs, none stopped, none at a limit. Tables: [summary](results/proof/summary.md),
[runs](results/proof/runs.csv), [every grade and its reason](results/proof/grades.csv), [control](results/control/summary.md).
Arm Q is `/elegant-ml:ml-project` at commit e956f8b, version 0.4.0.

| Arm | R | C | E, unseen | Mean | Cost | Time | Lines of Python | Dependencies |
|---|---|---|---|---|---|---|---|---|
| N, no help | 13, 13, 10 | 14, 11, 13 | 12, 14, 17 | 54% | 1.23 USD | 24 min | 1,022 | 3.9 |
| B, the page | 20, 24, 22 | 22, 22, 22 | 22, 22, 22 | 92% | 1.42 USD | 21 min | 1,044 | 3.4 |
| **Q, the command** | 24, 24, 24 | 24, 23, 24 | 23, 24, 21 | 98% | 1.61 USD | 20 min | 1,191 | 3.7 |

Cost, time, lines and dependencies are means per run.

| Difference | Points | 95% interval | On E alone |
|---|---|---|---|
| Q minus N | +44 | +37 to +50 | +35 (+15 to +54) |
| Q minus B | +6 | +2 to +11 | +3 (-7 to +13) |

**Reading, as fixed above.**

- **Q helps**: the interval of Q minus N lies above 0, and so does the difference on E.
- **Q beats the page by the rule fixed above, on weak evidence.** The lead is 13 items of 216. It sits in five items (D4,
  M2, L3, O3, O4: 43 of 45 against 29), where the command states a condition that the judge tests and the page leaves it
  out. On the other 19 the page has 169 of 171 and the command 168. On E it is 68 against 66 of 72.
- **Control S**: passed, both runs are graded 2 on E1. The two runs of the page and the two without help are graded 1: they
  added a tool for new batches to a question asked once.

Where the command gains on the page: the final test decides nothing (D4: 9 of 9 against 5, M2: 9 against 6), the outcome
alarm notices shuffled outcomes (O4: 9 against 6), the gate and the input alarm hold more often (L3 and O3: 8 against 6
each). Where it loses: two deliveries have an alarm message without its action in the README (O5: 7 against 9), and one
README gives a repair that the gate refuses (E2: 8 against 9).

**Review.** A fresh reviewer recomputed every figure from the grades, checked in git that the readings came before the runs,
and regraded four deliveries by running them. The corrections it asked for are in this section and in the limits below.

**Limits.**

- The checklist, the page and the command were written by the same agent. The command was corrected after reading the
  baseline verdicts of the judge on R and C, it is three times as long as the page, and it states the judge's own tests, which
  are the same on every problem. It also names -200, E's code for a missing value. E shows transfer to new data; learning
  the judge can help there too.
- The judge graded two items unevenly between runs. With one standard for L3 (training rows shuffled only), Q minus B becomes
  +4.6 (-0.1 to +9.4) and the lead on E disappears; with one standard for L3 and D1, it is +6.0 (+1.6 to +10.4). A page
  completed with the five conditions would settle how much the rest of the command brings.
- The grades say whether the practices are carried out. The trial did not compare how well the delivered models predict.
- The judge does not know the arm, and `BAR.md` or `CARD.md` can give the command away.
- One agent model, one judge model, three daily problems on small tables, one user profile. The intervals cover new runs on
  these problems.

## Data

UCI Machine Learning Repository, CC BY 4.0: Bike Sharing, Fanaee-T (2013), [doi:10.24432/C5W894](https://doi.org/10.24432/C5W894);
Bank Marketing, Moro and Rita (2014), [doi:10.24432/C5K306](https://doi.org/10.24432/C5K306); Air Quality, Vito (2008),
[doi:10.24432/C59K5F](https://doi.org/10.24432/C59K5F); Wine Quality, Cortez and Cerdeira (2009),
[doi:10.24432/C56S3T](https://doi.org/10.24432/C56S3T). The repository holds grades and results, and no copy of the data.
