---
name: reproduce-case
description: Reproduce an elegant solution to an ML, optimisation or AI problem as a runnable case - a reproduction plan with tolerances set before any run, a self-contained uv project (Python 3.12) under cases/<slug>/, a fetch script that downloads public data and checks its hash, the strongest baseline first, parameter-recovery tests on simulated data, time-ordered evaluation on the judged metric with uncertainty, ablations that test why it wins, and a reproduced / partly / not-reproduced verdict. Use whenever a paper, Kaggle write-up, textbook method or the user's own approach must be rerun, checked, re-implemented or compared on real data, or when a case's status is "planned" and its code is due.
---

# Reproducing a case

A reproduction answers one question: does the claimed result hold when someone else rebuilds it from the source?
The answer is useful either way, so the work is set up to make the answer trustworthy: targets fixed before the run,
the strongest baseline built first, every estimator tested on data where the truth is known.

When agents are available, give the build to the `case-reproducer` agent with the case write-up as its brief, and
the verified scoring to `case-judge` afterwards.

## Boundaries (ask the user first)

- Credentials of any kind (Kaggle API, cloud accounts, gated datasets).
- Any spend: GPU rental, paid APIs, cloud jobs.
- Private data belonging to other people.
Public data and the user's own data are fine. Everything else waits for an explicit yes.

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
  pyproject.toml         uv project, Python 3.12
  uv.lock                committed
  src/<pkg>/fetch.py     downloads data/ and checks its sha256
  src/<pkg>/...          one module per model or step
  src/<pkg>/run.py       the full experiment; writes results/
  tests/                 pytest
  results/               small committed outputs: metrics.json, figures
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

## 5. Verdict

Compare each target with its tolerance and set the case's `status`:

- `reproduced`: every target within tolerance.
- `partly-reproduced`: some targets match and the key claim is not contradicted, or the ranking holds while the
  magnitudes differ.
- `not-reproduced`: the key claim is contradicted, or no target matches. Record what differed and what was tried.

Then have the verified pass scored (skill `judge-elegance`, ideally by the `case-judge` agent) and update the write-up
and the cases index (skill `write-case`).
