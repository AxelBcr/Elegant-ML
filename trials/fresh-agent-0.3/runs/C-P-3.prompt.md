/elegant-ml:elegant-ml

# Red wine quality

Claim to test: an ordinal logistic regression on the eleven physicochemical inputs predicts the sensory quality grade
of red Vinho Verde wines about as well as the support vector machine and random forest models used on these data,
which would make it the elegant solution to this prediction problem.

Data: UCI Machine Learning Repository, dataset 186 "Wine Quality" (Cortez et al., 2009), the red wine file, 1,599
wines with eleven physicochemical measurements and a quality grade from tasters.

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
