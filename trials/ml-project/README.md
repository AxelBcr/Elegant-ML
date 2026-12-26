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
