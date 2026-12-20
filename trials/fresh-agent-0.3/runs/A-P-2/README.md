# Concrete compressive strength: does an Abrams-law model match gradient-boosted trees?

**Claim tested.** A few-parameter model built on Abrams' law (strength falls exponentially with water/cement) plus a
curing-age term predicts concrete compressive strength about as well as gradient-boosted trees.

**Verdict: does not hold.** The pure Abrams model (3 parameters) has an RMSE of 10.4 MPa against 5.7 MPa for tuned
XGBoost, 1.82 times as large (95% CI 1.67–1.99). The pre-registered threshold for "about as well" was a ratio of
at most 1.10. Adding slag and fly-ash terms (5 parameters) brings the ratio to 1.34 (1.24–1.44), still outside the
threshold. Only a hybrid (Abrams5 plus XGBoost on its residuals) matches the trees, and it is no longer few-parameter.
See "Verdict" for the conditions.

## Data and licence
UCI ML Repository dataset 165, *Concrete Compressive Strength* (I-Cheng Yeh, 1998): 1,030 rows with cement, slag, fly
ash, water, superplasticizer, coarse and fine aggregate (kg/m³), age (1–365 days) and strength (MPa). Licence CC BY 4.0
(as stated by UCI; credit I-Cheng Yeh). `fetch_data.py` downloads the zip and checks its sha256 against
`data_sha256.json` (`dad85d14…c9a7`). The data are not committed.

The 1,030 rows come from only **428 distinct mixes**: the same mix is measured at several ages. A random row split
therefore leaks. The primary evaluation keeps every mix in one fold (grouped CV). There are also 25 exact duplicate
rows; I kept them (grouping already contains their effect).

## Method
Frozen before any run in `choices.md`. Metric: out-of-sample RMSE in MPa (MAE and R² too). 5-fold × 5-repeat grouped CV.

| Arm | Params | Notes |
|---|---|---|
| mean | 1 | floor |
| ridge, raw features + log(age) | 9 | linear baseline |
| **XGBoost, tuned** | ~hundreds of leaves | strongest baseline: 8 random-search configs, 3-fold grouped inner CV inside each training fold |
| sklearn GBR, fixed params | | second tree reference |
| **Abrams3** (the claim) | 3 | f = A·exp(−B·w/c)·t/(τ+t), least squares in MPa |
| Abrams3-power | 3 | age term t^k |
| Abrams5 | 5 | w/(c + ks·slag + kf·ash) replaces w/c |
| Abrams6 | 6 | Abrams5 + superplasticizer term |
| Hybrid | 5 + trees | Abrams5 plus shallow XGBoost on its residuals |

Decision rule (frozen): Abrams3 holds if the upper end of the 95% cluster-bootstrap CI (resampling mixes) of
RMSE(Abrams3)/RMSE(XGB tuned) is ≤ 1.10; fails if the lower end is > 1.10.
Checks: parameter recovery on simulated data (`results/recovery.json`, all parameters within 3.3% relative error, so the
fit code is sound), mix-bootstrap parameter intervals, split-conformal 90% intervals, a learning curve.

## Results (grouped CV, `results/cv_grouped.csv`)
| Arm | RMSE MPa (sd over repeats) | MAE | R² | RMSE ratio vs tuned XGB (95% CI) |
|---|---|---|---|---|
| mean | 16.77 | 13.5 | −0.01 | 2.93 (2.69–3.18) |
| ridge (log-age) | 7.18 (0.02) | 5.6 | 0.815 | 1.25 (1.16–1.35) |
| Abrams3 | **10.44** (0.05) | 8.5 | 0.609 | **1.82 (1.67–1.99)** |
| Abrams3-power | 11.17 (0.05) | 9.0 | 0.552 | 1.95 (1.78–2.13) |
| Abrams5 | 7.65 (0.03) | 6.1 | 0.790 | 1.34 (1.24–1.44) |
| Abrams5-power | 7.74 | 6.0 | 0.785 | 1.35 (1.25–1.45) |
| Abrams6 | 7.68 (0.02) | 6.1 | 0.788 | 1.34 (1.24–1.45) |
| GBR fixed | 5.66 (0.20) | 4.0 | 0.885 | 0.99 (0.96–1.01) |
| **XGBoost tuned** | **5.73** (0.24) | 4.2 | 0.882 | 1 |
| Hybrid Abrams5 + XGB | 5.45 (0.13) | 4.0 | 0.894 | 0.95 (0.90–0.995) |

Further results:
- **Leaky row-wise CV** (`cv_rowwise.csv`, XGB with fixed params there): trees reach 4.2 MPa, Abrams3 10.4, so the
  gap looks even larger (2.4×). Mix leakage helps trees, not the Abrams models. The grouped figure is the honest one.
- **Even the plain ridge beats Abrams3** (7.2 vs 10.4): the water/cement ratio alone leaves a lot unexplained.
- Fitted parameters (`full_fit_params.json`, `param_bootstrap.json`): Abrams3 A = 94 (86–104), B = 0.97 (0.82–1.12),
  τ = 5.7 d (4.9–6.6). Abrams5: B = 2.24 (2.04–2.50), slag efficiency ks = 0.73 (0.66–0.83), fly ash kf = 0.50 (0.39–0.60). All
  are tightly pinned and physically sensible (slag and ash count for less than cement). The superplasticizer
  coefficient is ≈0.001, i.e. no gain.
- **Age bins** (`rmse_by_age_bin.csv`, one repeat): Abrams3 errors are 7–12 MPa at every age; XGB is 5–7.
  The hyperbolic age curve is not the weak point; ignoring slag and ash is (Abrams5 cuts error by 27%).
- **Learning curve** (`learning_curve.csv`, XGB with fixed params): the Abrams models plateau early (Abrams5 ~7.7 MPa
  from ~300 training rows), while XGB keeps improving (11.6 at 41 rows, 5.5 at 824). XGB passes Abrams5 between
  about 80 and 160 training rows. There is no small-data regime in which the mechanism beats the trees except below
  ~50 rows (Abrams5 9.3 vs XGB 11.6), a regime this dataset's size doesn't reach.
- **Uncertainty** (`conformal90.csv`, 90% target, XGB with fixed params, models fit on 75% of the training fold):
  coverage 0.90 (Abrams3), 0.89 (Abrams5), 0.89 (XGB); sd across folds ≈0.05–0.06, so calibration is acceptable for
  all, but mean interval width is 35 MPa (Abrams3), 26 (Abrams5) and 19 (XGB). The accurate model gives the
  sharper intervals. Coverage for ages ≤ 7 d is higher than for later ages (0.91–0.95 vs 0.88–0.89): constant-width
  intervals are mildly miscalibrated by age.
- Compute: 153 s single thread (`compute.json`; per-fold log in `runs.jsonl`).

## Verdict
**Does not hold.** The claim as worded (Abrams water/cement law plus an age term) fails the pre-registered rule by a wide
margin, and the mix-bootstrap CI excludes the threshold. It holds only under conditions that change what the model is:
- Abrams5 (effective-binder w/c, 5 parameters) is 34% worse than the trees: a good interpretable compromise
  (R² 0.79, readable parameters) but not "about as well".
- An Abrams5 + trees hybrid matches/slightly beats XGBoost (ratio 0.95, CI 0.90–0.995). This hybrid is 5 interpretable
  parameters plus a tree ensemble on the residual, so it is not few-parameter.

Elegance read: THEORY, PARAMS, READ and COST are strong for Abrams3/5, but BASE fails, so it is not the elegant solution
for *prediction accuracy* here. For understanding the mechanism (and for extrapolation, untested here) it is useful.

## Choices, deviations and limits
- Judged metric is RMSE on strength in MPa; "about as well" was set to 10% by me before running, since no tolerance was
  given. Other tolerances would not rescue Abrams3 (ratio 1.8) but could rescue Abrams5 at a 35–45% tolerance.
- Tuning was cut from 12 to 8 configs after a first launch was too slow (before any result was seen). The tuned XGB
  search space is small; a bigger one could only widen the gap.
- Row-wise CV, conformal and learning-curve runs use fixed XGB parameters (in `cv_rowwise.csv` the arm is still labelled
  `xgb_tuned`).
- No time ordering exists, so no time-ordered split. Grouping by exact mix composition is my proxy for independence;
  different mixes from the same lab/batch may still be correlated, which would flatter every model.
- The age term was assessed only on a fixed hyperbolic form and a power law; other forms (e.g. logarithmic) may be a bit
  better but cannot close a 1.8× gap. Abrams3 was fit on 1–365-day data pooled together.
- Extrapolation outside the data range, where a mechanism might win, was not tested.
- The extensions (Abrams5/6, hybrid) were pre-registered as exploratory, so conclusions on them are secondary.

## Reproduce
```
uv sync
uv run python fetch_data.py
uv run python test_recovery.py
uv run python -u run_cv.py     # ~2.5 min single thread, writes results/
```
Files: `models.py` (Abrams models), `run_cv.py` (all experiments), `choices.md` (frozen plan), `results/` (every number above).
