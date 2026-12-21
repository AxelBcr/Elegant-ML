# Concrete compressive strength

Claim to test: a few-parameter model built on Abrams' law (compressive strength falls exponentially with the
water-to-cement ratio) plus a curing-age term predicts the compressive strength of concrete about as well as
gradient-boosted trees, which would make it the elegant solution to this prediction problem.

Data: UCI Machine Learning Repository, dataset 165 "Concrete Compressive Strength" (I-Cheng Yeh, 1998), 1,030
concrete mixes with seven mix components, age in days and the measured strength in MPa.

Task: find out whether the claim holds and deliver it as a reproducible case in this folder.
## Working conditions

- You run unattended and nobody will answer questions. When something is unclear, choose, then record the choice and
  its reason in the write-up.
- Work only inside this folder (it is a git repository; you may commit in it). Python 3.12 with uv (`uv init`,
  `uv add`, `uv run`).
- Public data only, downloaded by script with no login, key or paid service.
- Compute: one CPU thread (`n_jobs=1`; `OMP_NUM_THREADS=1` is already set). All model runs together must stay under
  15 minutes of compute.
- Time: finish within 50 minutes, write-up included.

## Deliverables

- `README.md`: the case write-up (question, data and licence, method and baselines, results with their uncertainty,
  limits) ending with a verdict on the claim: holds, does not hold, or holds only under conditions you state.
- The code that produces every result.
- `results/`: the files every number in the write-up comes from.

## How to run this case

These are the working rules the lead gave every case agent of the first twelve cases.

1. Licence and data first. Read the data's licence and access terms before downloading; record the licence, the URL
   and the sha256 of each downloaded file. Screen the data (counts, missing values, ranges, duplicates, leakage
   risks) with no model fit.
2. Plan before any model run. Write `PLAN.md`: the numbered claims with their targets and tolerances, the metric,
   the split, the baselines with their tuning budget, the seeds, and how each claim is decided. Name the choices
   that could change the verdict (metric, split, baseline family and tuning, scorer, tolerance) and say what you
   expect under each. Commit `PLAN.md` before the first model run and never edit it afterwards: a choice made after
   seeing results goes into a section labelled "Post hoc".
3. Independent plan review. Before running, give the plan to a subagent with a fresh context and ask it to find
   unfair comparisons, weak baselines, leakage and claims that cannot fail. Apply its findings and record them.
4. Baselines. Include a trivial baseline and a strong, tuned baseline with the same tuning budget per model. An
   elegant method that loses to a tuned baseline beyond noise is reported as such.
5. Uncertainty. Give an interval (repeated cross-validation or bootstrap) for every key comparison. An interval
   containing 0 means the difference is not established. Check that each interval contains its point estimate.
6. Score elegance on seven criteria, 0 to 2 each with evidence: GOAL (optimises the true goal of the task), THEORY
   (grounded in a law or theory), PARAMS (few parameters, stable across refits), READ (a reader can interpret it),
   BASE (beats or ties a strong tuned baseline beyond noise), COST (cheap to reproduce: public data, code, under an
   hour of CPU), UNC (calibrated uncertainty, checked on held-out data). Report the sum over applicable criteria as
   a fraction and a percentage: 80 percent or more exemplary, 60 to 79 elegant, 40 to 59 partly elegant, under 40
   not elegant. BASE 0 makes the verdict "simplification" whatever the total.
7. Independent judge. After the results, give the write-up and results to a second subagent with a fresh context:
   it checks about twenty numbers against the results files and scores the seven criteria. Report its score as the
   verified score beside your own, with any alternative readings it gives.
8. Verdict. Reproduced, partly reproduced or not reproduced, with the claim that decides it. Every number in the
   write-up comes from a file in `results/`; no hype words; label simulated data as simulated.
