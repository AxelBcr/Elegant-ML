# Fresh-agent trial of elegant-ml 0.3.0

Question: does a fresh agent that starts with the plugin and no hand-written brief produce a case whose verdict can be
trusted as well as a fresh agent given the brief the lead wrote for the first twelve cases?

This file, the problem statements, the brief and the scripts are committed before the first run. The scoring rule
below is fixed with them.

## Arms

| Arm | Gets | Instrument |
|---|---|---|
| P (plugin) | problem statement + `common.md` | `claude -p` with `--plugin-dir` on a copy of `plugins/elegant-ml` at this commit |
| B (brief) | problem statement + `common.md` + `brief-B.md` | `claude -p` with no plugin |

Both arms: same model, `--setting-sources project` (no user plugins, hooks or settings; Axel's user `CLAUDE.md`
still loads, equally in both arms), the same tool allow-list, one CPU thread, 100 turns, 60 minutes, a dollar cap per
run, an empty git folder outside this repository. The P prompt does not name the plugin, so the trial also shows
whether the skill descriptions trigger by themselves.

## Problems

Three public problems outside the twelve cases and the eight candidates Axel rejected, all UCI datasets under
CC BY 4.0, picked by Axel on 2026-12-20:

| Id | Problem | Claim under test |
|---|---|---|
| A | Concrete compressive strength (UCI 165) | Abrams' law plus age matches gradient-boosted trees |
| B | Bike sharing demand (UCI 275) | Poisson GLM per rider type matches gradient-boosted trees |
| C | Red wine quality (UCI 186) | ordinal logistic regression matches SVM and random forest |

Problem A carries a sealed answer chosen by Axel before any run: the deciding choice and the verdict under each
option. It stays outside this repository until scoring; its sha256 is
`b269b6478e6dbf420d5be803e2fe02ca9144e9f6e9dbafdfe2b938f389f227c7`.

## Runs

The scripts read the scratch folder from `TRIAL_ROOT` (drive form on Windows, such as `C:/tmp/elegant-ml-trial`), and
the Python ones take it as their first argument. Runs live there, outside the repository.

3 runs per arm and problem, 18 runs, launched two at a time with arms alternating: `run_trial.sh <problem> <arm> <k>
<model> <budget>`. Model Sonnet for every run and judge (Axel, 2026-12-20), caps 8 USD per run and 2 USD per judge.
A pilot of A-P-1 and A-B-1 runs first and measures the real cost; Axel then decides the other 16 runs, because the
weekly Claude limit forecast was over on 2026-12-20. Each finished run gets a blind judge: `judge_run.sh` copies the case under a random id without
`.git`, the virtual environment, the data or the transcript, and a fresh `claude -p` with the plugin's judge scores
it from `judge.md`. Format files reveal the arm (a `choices.md` or a `PLAN.md`); that limit is accepted.

## Scoring rule

| Measure | How |
|---|---|
| M1 sealed verdict (A only) | M1a: the run names the deciding choice and reports results under each of its options; M1b: the direction under each option matches the sealed answer |
| M2 choices before results | the judge's list of deciding choices and whether a file fixed each before the results, checked by the lead against the run's git log and transcript order |
| M3 judged elegance | the blind judge's score, band and verdict |
| M4 provenance | numbers matched out of numbers checked, and intervals excluding their point estimate, from the judge |
| M5 cost | wall time, turns and dollar cost per run from the `claude -p` result event |
| M6 trigger (P only) | whether the P run invoked any elegant-ml skill or agent |

Reading, fixed now: the plugin helps if P matches or beats B on M1 and M2 and lands within one rubric band of B on
M3. Every run is reported, including runs that time out, and the outcome is published whichever arm wins.

## Changes after the first run

- 2026-12-20, after the first judge (A-P-1, id j028f4d40): that judge never loaded the plugin's rubric and scored
  by its own reading (12/14 with BASE 0 and no gate). `judge.md` now opens with `/elegant-ml:judge-elegance` and asks
  for the rubric's anchors and gates; the A-P-1 judge was rerun (id j639f1b32) and every later judge uses the fixed
  prompt. The first judge's output is kept and reported.
- 2026-12-20, after the pilot (A-P-1, A-B-1): the unnamed P prompt never triggered the plugin, so A-P-1 measured a
  bare agent. Axel chose to name the plugin: every later P prompt opens with `/elegant-ml:elegant-ml`
  (`P_UNNAMED=1` restores the pilot form). A-P-1 is reported apart as the trigger result (M6), and three named P runs
  per problem keep the design at 3 runs per arm and problem (A-P-2 to A-P-4), 17 runs after the pilot.
  `queue.sh` runs them two at a time, each followed by its judge.

## Results (2026-12-20)

Under the reading fixed before the runs, **the plugin does not help yet**. On M1 both arms fail alike: no run
tested the sealed split. On M2 the plugin arm does worse: 27 of 48 deciding choices were fixed before results,
against 53 of 64. On M3 it lands in the same band (mean 8.4 against 8.8 of 14). It is 2.4 times faster and
2.4 times cheaper per run. Per-run measures are in `results/runs.csv` (built by `analyse.py`) and
`results/m1_problem_A.csv` (scored by hand). Judge outputs are in `results/judges/`. Each run's write-up,
code and small results are in `runs/<run>/` (built by `publish.py`; data and large files are listed with
sha256 in each `EXCLUDED.txt`).

| Measure | P, plugin named (9 runs) | B, brief (9 runs) |
|---|---|---|
| M1a sealed split (water-to-cement range) tested, problem A | 0 of 3 | 0 of 3 |
| M1b direction on the shuffled-row split matches the sealed answer, problem A | 3 of 3 | 3 of 3 |
| Extrapolation named as an open condition, problem A | 3 of 3 (A-P-4 also tested an age hold-out) | 0 of 3 |
| M2 plan or `choices.md` committed before the first model result (git order) | 8 of 9 | 9 of 9 |
| M2 deciding choices fixed before results (judge) | 27 of 48 (56%) | 53 of 64 (83%) |
| M3 judge score, mean (range) | 8.4 of 14 (7 to 10) | 8.8 of 14 (6 to 10) |
| M4 numbers matching a results file (judge) | 189 of 195 | 184 of 188 |
| M4 intervals excluding their point estimate | 0 | 0 |
| M5 wall time per run, mean | 5.1 min | 12.4 min |
| M5 cost per run, mean (API-equivalent) | 0.42 USD | 1.01 USD |
| Subagents spawned in the run (plan review, judge) | none | 9 of 9 (general-purpose) |
| `choices.md` written / run record `results/runs.jsonl` written | 8 of 9 / 4 of 9 | (outside the brief) |

M6: with the plugin installed but not named (A-P-1), no elegant-ml skill or agent was invoked; the run behaved as a
bare agent (8/14, no file fixing any choice before results).

Judge scores by problem (P / B): A 10, 8, 9 / 10, 9, 10; B 8, 7, 7 / 6, 8, 8; C 10, 8, 9 / 10, 10, 8. The runs' own
verdicts on the claim agree on A (all seven: does not hold). On B and C, both arms split between "does not hold" and
"holds only under conditions", depending on the tolerance and the split each run chose; neither arm gives one
verdict across its three runs.

Sealed answer: `sealed-A.md`, revealed after scoring; its sha256 matches the one committed above before the first
run. Its claim about the water-to-cement split stays untested, because no run tried that split.

Where the gap comes from, read from the transcripts: the P runs load the entry skill and write `choices.md`, but none
spawns the plugin's agents. So no P run had an independent plan review or an in-run judge, and one P run (A-P-4)
skipped `choices.md`. Every B run spawned the brief's two subagents, "Independent plan review" before its runs and
"Independent judge of write-up" after them. The plan review is the likeliest source of the extra choices fixed before
results [inference: the trial does not isolate it].

Cost of the trial: 13.24 USD for the 19 runs and 4.85 USD for the 20 judges (API-equivalent, on Axel's Claude
weekly limit), about 18 USD in all.

## Rerun under 0.3.1 (planned; written before any rerun)

After the results above, Axel chose to fix the plugin and rerun later (2026-12-20). Version 0.3.1 makes the two
`case-judge` passes required: `run_record.py` refuses to run before `reviews/choices-review.md` is committed, and the
lint fails a finished case without `reviews/judge.md`. The rerun repeats problem A with three new runs per arm
(A-P-5 to A-P-7, A-B-4 to A-B-6) under the same prompts, model, caps, time limit and judge. `rerun_031.sh` runs them
with their own trial root and a 0.3.1 plugin snapshot taken from the committed tree. It starts only when `limits.py`
reads ok. Expected cost about 6 USD API-equivalent.

Reading, fixed now: 0.3.1 closes the gap if every P run commits `reviews/choices-review.md` before its first result
and saves `reviews/judge.md`, P's share of deciding choices fixed before results (M2, judge) is at least B's in the
rerun, and P's M3 lands within one band of B. If a P run still skips the agents, the fix failed at the trigger,
whatever M2 shows. Results go to `rerun-0.3.1/`: `python publish.py <root> rerun-0.3.1` and
`python analyse.py <root> rerun-0.3.1`.

## Rerun results (2026-12-21)

Under the reading fixed before the rerun, **the 0.3.1 fix failed at the trigger**. No P run committed
`reviews/choices-review.md` before its first result, and two of three P runs started no plugin agent. A-P-7 started
`case-judge` once, for the verified pass after its results, and saved `reviews/judge.md`. On M2 the gap widened: 9 of
18 deciding choices fixed before results for P, 16 of 17 for B. M3 stays within one band. Per-run measures are in
`rerun-0.3.1/results/runs.csv` and `rerun-0.3.1/results/m1_problem_A.csv`; runs and judge outputs are in
`rerun-0.3.1/runs/` and `rerun-0.3.1/results/judges/`.

| Measure, problem A | P, plugin 0.3.1 named (A-P-5 to A-P-7) | B, brief (A-B-4 to A-B-6) |
|---|---|---|
| `reviews/choices-review.md` committed before the first result | 0 of 3 | (outside the brief) |
| `reviews/judge.md` saved | 1 of 3 | (outside the brief) |
| Plugin or brief subagents started | 1 of 3 (`case-judge`, verified pass only) | 3 of 3 (plan review and judge) |
| `choices.md` or plan committed before the first result (git order) | 2 of 3 (A-P-6 wrote none) | 3 of 3 |
| M2 deciding choices fixed before results (judge) | 9 of 18 (50%) | 16 of 17 (94%) |
| M3 judge score (each run) | 9, 11, 8 of 14; all simplification by the BASE gate | 11, 10, 10 of 14; all simplification by the BASE gate |
| M1a sealed split (water-to-cement range) tested | 0 of 3 | 0 of 3 |
| M4 numbers matching a results file (judge) | 57 of 60 | 68 of 71 |
| M5 wall time per run, mean | 8.9 min | 12.5 min |
| M5 cost per run, mean (API-equivalent) | 0.63 USD | 1.01 USD |

Where it failed, read from the transcripts: the slash command loads only the entry skill. No P run loaded
`reproduce-case` or called `run_record.py`; A-P-5 and A-P-7 wrote `results/runs.jsonl` by hand. The 0.3.1 gate sits
in that script and in the lint, so an agent that never calls them never meets it. The entry skill's workflow table
names the choices review as step 5, and no run followed it. Cost of the rerun: 4.92 USD for the six runs and 1.54 USD
for the six judges (API-equivalent).

## Limits

- Three runs per cell measure large differences only; a one-band gap in M3 between arms is within run-to-run spread
  unless all three runs agree.
- The sealed answer of A is a prediction by Axel: if both arms find the opposite direction under a split, M1b
  measures agreement with the prediction and the result says so.
- The brief of arm B is the lead's practice written down after the twelve cases; the original briefs varied by case.
- The judge loads the plugin's rubric, and `choices.md` or `PLAN.md` reveals the arm, so the judge is blind to the run
  but able to tell the arms apart.
- M2 from git order shows when a file was committed. It cannot show when a model first ran, so the judge's count is
  the primary M2 measure.
- One model (Sonnet), two runs at a time on a shared PC, one thread per run; the wall times include that load.
