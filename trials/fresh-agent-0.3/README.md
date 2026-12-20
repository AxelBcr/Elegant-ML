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

## Limits

- Three runs per cell measure large differences only; a one-band gap in M3 between arms is within run-to-run spread
  unless all three runs agree.
- The sealed answer of A is a prediction by Axel: if both arms find the opposite direction under a split, M1b
  measures agreement with the prediction and the result says so.
- The brief of arm B is the lead's practice written down after the twelve cases; the original briefs varied by case.
