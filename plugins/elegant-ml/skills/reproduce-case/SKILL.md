---
name: reproduce-case
description: Reproduce an elegant solution to an ML, optimisation or AI problem as a runnable case - a reproduction plan with tolerances set before any run, a self-contained uv project (Python 3.12) under cases/<slug>/, a fetch script that downloads public data and checks its hash, the strongest baseline first, parameter-recovery tests on simulated data, time-ordered evaluation on the judged metric with uncertainty, ablations that test why it wins, and a reproduced / partly / not-reproduced verdict. Use whenever a paper, Kaggle write-up, textbook method or the user's own approach must be rerun, checked, re-implemented or compared on real data, or when a case's status is "planned" and its code is due.
---

# Reproducing a case

A reproduction answers one question: does the claimed result hold when someone else rebuilds it from the source?
The answer is useful either way, so the work is set up to make the answer trustworthy: targets fixed before the run,
the strongest baseline built first, every estimator tested on data where the truth is known.

Two independent passes by the `case-judge` agent belong to every reproduction: a review of the frozen choices before
the first run, and the verified scoring after the last. When time runs short, cut ablations and secondary targets and
keep both passes: in the fresh-agent trial of 0.3.0, runs that skipped them fixed 56 percent of their deciding
choices before seeing results, against 83 percent for runs that had them. When agents are available, give the build
to the `case-reproducer` agent with the case write-up as its brief.

Two sentences hold the whole discipline: the plan, the tolerances, the baseline family with its tuning budget and the
scorer are frozen and reviewed before any run; every choice made after the first run is labelled post hoc and never
changes the verdict. In the first twelve cases, most alternative readings that would have changed a verdict or a gate
turned on one of those choices (a scorer, a constraint convention, an interval type, a tolerance, a baseline's family
or tuning).

## Boundaries (ask the user first)

- Credentials of any kind (Kaggle API, cloud accounts, gated datasets).
- Any spend: GPU rental, paid APIs, cloud jobs.
- Private data belonging to other people.
Public data and the user's own data are fine. Everything else waits for an explicit yes.

## 0. Step zero: the frozen-choices sheet (before any download or code)

Copy `${CLAUDE_SKILL_DIR}/../write-case/assets/choices-template.md` to `cases/<slug>/choices.md` and fill it:

- **Licence line** (fetch by script, derive and commit results, redistribute data), each yes, no or ambiguous, with
  the deciding clause quoted. An ambiguous answer goes to the user before the first download.
- **Decision line**: what a wrong answer costs. "No cost function here" is honest, and then the scorer carries the
  verdict, so it gets its own row and its alternative.
- **Regime line**: data size, hardware and time budget the verdict will hold for.
- **Key claim, statistic and rule**: which interval outcome counts as match, contradicted or inconclusive.
- **Verdict-deciding choices**, one row each with its alternative and the verdict expected under it: scorer, baseline
  family, baseline tuning budget (the same budget as the method's), tolerances (per seed or pooled), and any
  convention (constraints, splits, metric variant). The tuning budget row deserves care: several of the first twelve
  verified verdicts were "simplification" (the BASE gate), and a BASE result is only as strong as the baseline's
  tuning.

Then start the `case-judge` agent for a **choices review**, before any code. Brief it with the problem, `choices.md`
and the plan, and none of your reasoning. It returns its findings, one baseline the author would not have picked and
that could beat the method (a plugin whose patterns all favour simplicity needs a reviewer with the opposite prior),
and "ready to freeze" or "changes needed". Save its final message verbatim in `cases/<slug>/reviews/choices-review.md`,
resolve each finding in the sheet's "Review notes", and commit the sheet and the review together. Without agents, a
person reviews and the file holds their notes; a subagent that cannot start agents stops here and returns the review
brief to its caller. From then on neither file is edited: the run record stores both hashes and refuses to run
without a committed review, and the lint refuses a sheet or review changed after a run.

## 1. The plan (in the write-up, before code)

Fill the "Reproduction" section of `cases/<slug>/README.md` (skill `write-case`) with:

- **Targets**: each claimed number to reproduce, its location in the source, and the tolerance that counts as a
  match. Set tolerances now; afterwards they would bend to the result. Name the key claim, the one the case stands
  on, and the statistic that decides it (with how per-unit results are combined: sums, scaled means, ratios).
- **Data**: URL, licence, what is real and what is simulated (and the simulator's generating process).
- **Protocol**: splits (time-ordered for time series: rolling origin, no shuffling), the judged metric, proxy
  metrics, the uncertainty estimate (seeds, folds, bootstrap).
- **Baselines**: the strongest reasonable alternative, tuned with the same budget as the method.
- **Ablations**: one per competing explanation of why the method wins.
- **Compute budget**: expected run time and hardware; CPU on a laptop is the default.
- **Risks**: what could make the comparison unfair or the result fragile.

## 2. The project

One uv project per case, so each case pins its own dependencies. `--vcs none` keeps uv from creating a nested git
repository, `--author-from none` keeps the user's name and email out of `pyproject.toml`, and an existing
`README.md` is left untouched:

```bash
cd cases/<slug>
uv init --package --python 3.12 --name <slug_with_underscores> --vcs none --author-from none .
uv add numpy pandas scipy        # whatever the method needs; uv.lock pins them
uv add --dev pytest
```

Layout:

```
cases/<slug>/
  README.md              the write-up
  choices.md             the frozen-choices sheet (step zero)
  reviews/               choices-review.md (before the first run), judge.md (verified pass, after the last)
  pyproject.toml         uv project, Python 3.12
  uv.lock                committed
  src/<pkg>/fetch.py     downloads data/ and checks its sha256
  src/<pkg>/...          one module per model or step
  src/<pkg>/run.py       the full experiment; writes results/
  tests/                 pytest
  results/               small committed outputs: metrics.json, figures, runs.jsonl
  data/                  ignored by git
```

Commands every case supports: `uv sync`, `uv run python -m <pkg>.fetch`, `uv run python -m <pkg>.run`,
`uv run pytest`.

## 3. Data

- `fetch.py` downloads to `data/`, computes the sha256, and on the first run prints it so it goes into the write-up's
  front matter; later runs refuse a mismatch.
- Clean in code and log what was dropped (rows, items, dates) with counts.
- Look at the data before modelling: missing periods, outliers, units, the share of zeros. Small surprises here
  explain most failed reproductions.

## 4. Build order

1. **Baselines first.** If the strong baseline does not reach the level the source reports for it, the setup
   differs from the source's; find out why before building the method.
2. **Each estimator on simulated data with known parameters.** An SDE fit recovers its drift and diffusion; a
   conformal procedure reaches its nominal coverage; a dynamic programme matches a closed form on a case that has
   one (the newsvendor critical fractile for one period). These are the tests in `tests/`.
3. **The method**, then the full evaluation on the judged metric with its uncertainty.
4. **Ablations**, one per explanation in the plan.

Fix seeds, log library versions (uv.lock does it) and hardware, and time the full run.

## 4b. The run record

Run every experiment command through the run-record wrapper, so that each result says which code, data and sheet it
came from:

```bash
python ${CLAUDE_SKILL_DIR}/scripts/run_record.py --case cases/<slug> --part base -- uv run python -m <pkg>.run --part base
```

It appends one line to `results/runs.jsonl` (commit, dirty flag, sha256 of `choices.md`, of its review and of the
data files, host, threads, wall time, exit code, cost when given) and returns the command's exit code. It refuses to
start when `choices.md` or `reviews/choices-review.md` is missing or has uncommitted changes, or when there is no git
and no `--commit`. A number in the write-up that no recorded run produced is a number a judge cannot trust.

On a rented machine, copy the case folder with its commit (`--commit <sha> --machine pod:<id> --cost-usd <x>`) and
keep these guards, each learned from a failed pod run:

- Archive `results/` and logs on the machine before the job ends; a launcher that deletes the machine in a `finally`
  block loses everything a failed job wrote.
- Push data files fetched and hash-checked locally; some academic hosts time out from cloud machines.
- Keep shell scripts in LF line endings (`.gitattributes`), or bash fails on the machine.
- Check that the code pushed is the commit you meant: compare a hash of the pushed tree with the local one.
- Killing a local launcher leaves the machine billing; list machines after any kill.

## 5. Verdict

Compare each target with its tolerance and set the case's `status`:

- `reproduced`: every target within tolerance.
- `partly-reproduced`: some targets match and the key claim is not contradicted, or the ranking holds while the
  magnitudes differ.
- `not-reproduced`: the key claim is contradicted, or no target matches. Record what differed and what was tried.

Run the lint and fix every error before calling the case done:

```bash
python ${CLAUDE_SKILL_DIR}/scripts/lint_case.py cases/<slug>
```

It checks the front matter, the card against the front matter, that every `results/` file the write-up names exists,
that `choices.md` and its review were unchanged since each run, that the verified pass is saved, that each interval
contains its point estimate, and that the card's numbers trace to a file in `results/`. Warnings need a reason in the
write-up or a fix.

Then start the `case-judge` agent for the verified pass (skill `judge-elegance`, with the lint output in its brief),
save its final message verbatim in `reviews/judge.md`, and update the write-up, its card and the cases index (skill
`write-case`). A case beyond `planned` without `reviews/judge.md` fails the lint.
