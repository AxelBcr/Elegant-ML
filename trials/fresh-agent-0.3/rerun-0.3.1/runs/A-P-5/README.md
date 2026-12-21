# Concrete compressive strength: is an Abrams-law model as good as gradient-boosted trees?

**Verdict: the claim does not hold.** On new mixes, the literal Abrams model (water/cement ratio plus a curing-age term, 3
parameters) has an RMSE of 11.2 MPa. Tuned XGBoost has 5.6 MPa, so the Abrams model's error is 2.0x larger (95% CI 1.83 to
2.20). The tolerance I fixed beforehand was a ratio of at most 1.10. Even the best Abrams-family variant I tried (6
parameters, with slag, fly ash and superplasticiser terms) is 1.40x worse (CI 1.29 to 1.52). The small model is not
"about as good" at any training size up to the full data. It is readable, but it drops too much of the problem.

## Question
Does a few-parameter model built on Abrams' law, plus a curing-age term, predict concrete compressive strength about as
well as gradient-boosted trees? If it does, it is the elegant solution. Judged metric: RMSE in MPa on held-out mixes
(MAE and R2 are secondary).

## Data
UCI ML Repository dataset 165, "Concrete Compressive Strength" (I-Cheng Yeh, 1998). It has 1,030 rows: 7 mix components in
kg/m3, age in days (1 to 365), and strength in MPa. The licence is CC BY 4.0, as listed on the UCI page. `fetch.py`
downloads the zip with no login and checks the SHA-256 of the xls (`710076c6...8e0c4`). Data are not committed.
Facts that shaped the design:
- There are only **428 distinct recipes**. The same recipe is measured at several ages, so a random split leaks.
- 25 rows are exact duplicates. I kept them as real repeat measurements.
- There are no missing values.

## Method
The choices were frozen in `choices.md` and committed before any model ran. The tolerance was set at the same time.

- **Evaluation (primary):** 5-fold grouped CV, with the group being the recipe, repeated 5 times. This mimics predicting a
  new mix. A random 5-fold CV (5 repeats) is shown only to measure the leakage.
- **Uncertainty:** cluster bootstrap over recipes (2,000 resamples) of the per-row squared error, averaged over repeats.
  Ratios are paired.
- **Abrams models** (nonlinear least squares in MPa, bounded, multi-start; wc = water/cement):
  - A0, the literal claim (3 parameters): `f = A exp(-b wc) age^k`
  - A1 (3 parameters): `f = A exp(-b wc) age/(age+tau)`
  - A2 (6 parameters): `f = A exp(-b w/(c + ks slag + kf ash) + d sp) age^k`
- **References:** the mean predictor, OLS on 7 components plus log age (8 parameters), XGBoost with default settings, and
  XGBoost tuned by an inner 3-fold grouped random search of 8 configurations (500 trees, `n_jobs=1`).
- **Parameter recovery:** `tests/test_recovery.py` simulates A0 data and recovers the true parameters (passes).
- **Intervals:** 90% split-conformal intervals per fold, with 25% of the training recipes held out for calibration.
- **Compute:** 333 s in total on one thread (`results/runs.jsonl`), within the 15 minute budget.

## Results
All numbers come from `results/`. RMSE is in MPa. Brackets are 95% cluster-bootstrap CIs.

### Grouped CV (new mixes), `summary.csv` and `ratios_vs_xgb_tuned.csv`
| Model | Params | RMSE | MAE | R2 | RMSE / XGB tuned |
|---|---|---|---|---|---|
| Mean | 1 | 16.7 | 13.5 | -0.01 | 3.01 |
| **A0: Abrams, w/c + age power law (the claim)** | 3 | **11.2** [10.4, 12.1] | 9.0 | 0.55 | **2.01** [1.83, 2.20] |
| A1: Abrams, w/c + saturating age | 3 | 10.5 [9.7, 11.3] | 8.5 | 0.61 | 1.88 [1.71, 2.06] |
| A2: Abrams with binder efficiency and superplasticiser | 6 | 7.8 [7.2, 8.4] | 6.0 | 0.78 | 1.40 [1.29, 1.52] |
| OLS, 7 components + log age | 8 | 7.3 [6.8, 7.9] | 5.6 | 0.81 | 1.32 [1.21, 1.42] |
| XGBoost default | n/a (trees) | 6.0 [5.4, 6.5] | 4.2 | 0.87 | 1.07 [1.03, 1.11] |
| **XGBoost tuned** | n/a (trees) | **5.6** [5.1, 6.0] | 4.1 | 0.89 | 1.00 |

A plain linear regression beats the 3-parameter Abrams model. The A0 training RMSE on all the data is 11.0 MPa, which is
about its CV error. This is structural underfitting, not variance. Fitted values on all data (`abrams_full_fit.json`):
A0 is `f = 38.4 exp(-0.95 wc) age^0.18`.

### Random CV (leaky), same models
| Model | RMSE |
|---|---|
| A0 | 11.1 |
| XGBoost tuned | 4.2 |

Leakage across ages of the same recipe flatters XGBoost: its RMSE falls from 5.6 to 4.2, while the Abrams models barely
move. A random split would therefore overstate the gap. The grouped result is the honest one, and the claim fails under
both.

### Learning curve (grouped hold-out, 10 repeats, `learning_curve_table.csv`; XGBoost here is the default, untuned)
| Training rows | A0 | A1 | A2 | OLS | XGB default |
|---|---|---|---|---|---|
| 32 | 12.6 | 11.1 | 11.9 | 11.7 | 12.9 |
| 62 | 12.3 | 11.1 | 10.2 | 9.4 | 10.0 |
| 123 | 11.5 | 10.4 | 8.9 | 8.1 | 9.1 |
| 251 | 10.9 | 10.2 | 7.8 | 7.3 | 7.7 |
| 502 | 10.8 | 10.1 | 7.8 | 7.3 | 6.3 |
| 825 | 10.9 | 10.1 | 7.7 | 7.2 | 5.9 |

Structure does help when data are tiny, but only against XGBoost. At 32 rows the Abrams models are marginally ahead of
XGBoost (11.1 to 12.6 against 12.9). From about 60 rows the 8-parameter OLS is better than the Abrams variants, and
from about 250 rows XGBoost matches OLS and then pulls ahead. The Abrams models stop improving at about 10 to 11 MPa.

### Where the Abrams model fails (`grouped_rmse_by_age.csv`)
RMSE by age band for A0, A2 and tuned XGBoost:

| Age band | A0 | A2 | XGB tuned |
|---|---|---|---|
| 7 days or less | 9.7 | 6.8 | 5.2 |
| 8 to 28 days | 10.5 | 7.5 | 5.7 |
| 29 to 91 days | 12.6 | 8.5 | 6.3 |
| over 91 days | 14.5 | 10.1 | 4.8 |

A single power-law age factor shared by all mixes cannot capture the age-by-mix interaction. For example, slag and ash mixes
keep gaining strength with age, while plain cement mixes saturate. I did not test an interaction term, so this is the
likely cause and not a proven one.

### Uncertainty (`conformal_grouped.csv`)
All three models reach the target 90% coverage under grouped CV (A0 0.899, A2 0.904, XGB 0.900; standard deviation across
folds 0.04 to 0.06). The intervals differ in width: the half-width is 18.5 MPa for A0, 13.4 for A2 and 9.7 for XGB. The
Abrams model is calibrated, but it is far less informative.

## Elegance reading
- **THEORY, PARAMS and READ:** strong for A0. Each parameter has a meaning, and the fitted w/c sensitivity and age
  exponent are plausible.
- **BASE:** fails. The strongest baseline is 2.0x better, and even OLS beats A0.
- **GOAL:** same metric, RMSE.
- **COST:** all variants are cheap. The whole study takes 5.5 minutes on one thread.
- **UNC:** coverage is fine for every model, but the intervals are wide.

I did not run an independent judge agent. This reading is my own, so treat it as informal.

## Limits
- One dataset from one lab, with 428 recipes, age capped at 365 days, and a rather ad hoc set of cement types and
  admixtures. Conclusions about other data are not tested.
- Only three Abrams variants were tried. A richer mechanistic model (maturity or hydration kinetics, slag and ash
  activity per age, aggregate and air terms) might close more of the gap. A2 closed about half of it, but I did not
  explore further. The verdict is about the claim as written (w/c plus age).
- The XGBoost search is small (8 configurations). A larger search could widen the gap, not shrink it.
- The learning curve uses default XGBoost, not tuned, and 10 repeats with a single hold-out each. It is indicative only.
- The conformal intervals use a 25% calibration split, so they are slightly pessimistic for the fitted models.
- Strength measurements across labs and batches have inherent noise, which sets a floor on the RMSE that I did not estimate.
- Choices I made unattended: the group definition (identical 7-component recipe), the 10% tolerance and A0 as the headline
  model. I set all three before running, and they are in `choices.md`.

## Reproduce
```
uv sync
uv run python -I fetch.py          # downloads and hash-checks data/raw/
uv run python tests/test_recovery.py
uv run python run.py 5             # about 5.5 min, writes results/
```
Files: `models.py` (Abrams models, OLS, data loading), `run.py` (all experiments), `choices.md` (frozen choices),
`results/` (`summary.csv`, `ratios_vs_xgb_tuned.csv`, `oof_*.csv`, `conformal_grouped.csv`, `learning_curve*.csv`,
`grouped_rmse_by_age.csv`, `abrams_full_fit.json`, `runs.jsonl`).
