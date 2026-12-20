/elegant-ml:elegant-ml

# Bike sharing demand

Claim to test: a Poisson log-linear regression (a generalised linear model on hour of day, day type, season and
weather terms), fitted separately for casual and registered riders, forecasts hourly bike rentals about as well as
gradient-boosted trees, which would make it the elegant solution to this forecasting problem.

Data: UCI Machine Learning Repository, dataset 275 "Bike Sharing" (Fanaee-T and Gama, 2013), the hourly file of the
Capital Bikeshare system in Washington D.C., 17,379 hours over 2011 and 2012.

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
