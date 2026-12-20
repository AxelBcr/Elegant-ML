# Does an Abrams-law model match gradient-boosted trees on concrete strength?

**Verdict: not reproduced (the claim does not hold).** A 3-parameter Abrams-law + log-age model has an RMSE of 10.76 MPa on
held-out new recipes; gradient-boosted trees reach 6.40 MPa (ratio 1.68, 95% CI 1.50-1.86; tolerance was 1.10). Elegance
verdict: **"simplification"** (BASE = 0), see the score below.

## Question
Claim: a few-parameter model built on Abrams' law (strength falls exponentially with water/cement) plus a curing-age term
predicts concrete compressive strength about as well as gradient-boosted trees. "About as well" was fixed in `PLAN.md`
(committed before any model run) as: RMSE ratio model/GBT with the **upper** 95% bound <= 1.10.

## Data and licence
UCI ML Repository dataset 165, "Concrete Compressive Strength", I-Cheng Yeh (1998), DOI 10.24432/C5PK67.
Licence: CC BY 4.0 (stated on the dataset page; the API metadata does not carry a licence field). No login or key.
- URL: `https://archive.ics.uci.edu/static/public/165/data.csv`
- sha256 `data/data.csv`: `8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af`
- sha256 `results/uci_metadata.json` (API response): `e6bf60c33164024edd612f205e429b48cf66a08b639184567e24536c5e3f8e03`

Screening (`results/screen.json`, no model fit): 1,030 rows, no missing values, ages 1-365 d (14 distinct values),
water 121.8-247, cement 102-540 kg/m3. 25 exact duplicate rows, 38 rows duplicated on the features. 784 rows share their
seven components with a row of a different age (same recipe measured at several ages): this is the leakage risk, handled
by the split below. Real measurements, not simulated.

## Method
Models (all in `src/run.py`):
- T: training mean (trivial). L: OLS `s ~ ln(age) + W/C` (3 params, no exponential).
- **E1 (the claim)**: `s = A exp(-B W/C) ln(1 + age/tau)`, 3 params, bounded nonlinear least squares, 5 fixed starts.
- E2 (extension, co-primary after plan review): same, with binder `C + ks*slag + kf*fly ash`; 5 params.
- R: ridge on degree-2 polynomial of ln(age), W/C and the 7 components, alpha tuned by inner CV (10 values).
- G (strong baseline): `HistGradientBoostingRegressor`, 16 random configs x 3-fold inner CV on the training fold.

Splits: **P** (primary) 5-fold CV x 5 repeats grouped by recipe (cement, slag, fly ash, water rounded to 5 kg/m3 =
288 groups), so no recipe is in train and test. **S**: ordinary shuffled 5-fold x 5 repeats; this leaks recipes and is
reported only because it is the common literature protocol. Metric: RMSE (MPa). Intervals: cluster bootstrap over recipe
groups (2,000 resamples) on per-row squared errors averaged over repeats; ratio intervals are bootstrapped on the ratio.
They cover sampling of recipes, not the refit variance; the across-repeat sd is given beside them. All CIs contain their
point estimates (`contains_point` column in `results/tables.md`). Compute: 653 s on one thread, under the 15 min budget.

## Results (`results/summary.json`, `results/tables.md`, `results/claims.json`)
Split P (new recipes), RMSE in MPa:

| model | RMSE | 95% CI | R2 |
|---|---|---|---|
| T mean | 16.76 | 15.65-18.02 | -0.007 |
| L ln(age)+W/C | 11.05 | 10.12-12.05 | 0.562 |
| **E1 Abrams + age** | **10.76** | 9.91-11.65 | 0.585 |
| E2 + binder | 7.48 | 6.87-8.10 | 0.799 |
| R ridge poly-2 | 7.06 | 6.30-7.87 | 0.821 |
| **G boosted trees** | **6.40** | 5.84-6.98 | 0.853 |

RMSE ratios (P): E1/G 1.682 (1.503-1.862); E2/G 1.169 (1.074-1.269); R/G 1.103 (1.010-1.214); E1/T 0.642
(0.601-0.685); E2/E1 0.695 (0.637-0.759); E1/L 0.973 (0.950-0.999).
Split S (leaky): G 4.18, E1 10.68, E1/G 2.553 (2.301-2.822), E2/G 1.759 (1.611-1.937). The trees gain 2.2 MPa from leaked
recipes; E1 gains 0.08 MPa.

Pre-registered claims:
| claim | result |
|---|---|
| C1 E1 within 10% of G on P | **refuted** (lower bound 1.503 > 1.10) |
| C2 same on S | **refuted** (lower bound 2.301) |
| C3 E1 beats the mean | supported (ratio 0.642, upper 0.685) |
| C4 E1 parameter CV <= 10% across 25 refits | passes (max CV 0.091, tau; A 0.032, B 0.050) |
| C5 90% conformal coverage of E1 within 85-95% | passes overall (0.902) |
| C6 E2 within 10% of G on P | **open** (1.074-1.269 straddles 1.10; counted as not established) |
| C7 where the gap comes from | E2 recovers 31% lower RMSE than E1 (E2/E1 0.695), so most of E1's gap is unused inputs (slag, fly ash); but the exponential form itself adds almost nothing over the linear L (E1/L 0.973, 0.950-0.999) |

Parameters (E1, mean over refits): A 14.5, B 0.95, tau 0.19 d (`results/tables.md`). Conformal 90% intervals (P): E1
half-width 17.8 MPa vs G 11.2 MPa; coverage is 0.96/0.94/0.81 in the low/mid/high true-strength terciles for E1
(G 0.94/0.94/0.80), so high-strength mixes are undercovered by every model. Fold-to-fold sd of coverage is 0.06.

## Elegance score (rules fixed in `PLAN.md`)
| criterion | score | evidence |
|---|---|---|
| GOAL | 1 | fits squared error on strength directly, but uses 3 of 8 inputs |
| THEORY | 2 | Abrams' law is an established law; the log-age form is empirical |
| PARAMS | 2 | 3 params, max CV 0.091 across refits (C4) |
| READ | 2 | each parameter has a physical reading |
| BASE | 0 | C1 and C2 refuted; E1 loses to G, and also to ridge (E1/R 1.52, 1.34-1.73) |
| COST | 2 | public data, 653 s on one thread |
| UNC | 2 | by the pre-set rule (coverage 0.902); weakened by undercoverage at high strength (0.81) and 17.8 MPa width |
| **Total** | **11/14 = 79%** | "elegant" by total, but **BASE 0 makes the verdict "simplification"** |

## Independent judge (fresh-context subagent)
It matched about 18 quoted numbers against `results/` with no mismatch, and found the claim decisions follow the pre-set
rules. It could not compute the sha256 values; I checked them myself with `sha256sum` (match). Its scores: GOAL 1, THEORY 2,
PARAMS 2, READ 2, BASE 0, COST 2, UNC 2 = **11/14 = 79% (verified score, equal to mine)**, verdict "simplification" because
BASE = 0. Alternative readings it gave: UNC could be 1 (high-strength tercile coverage 0.81, widest intervals; total 10/14 =
71%); E1 barely beats the same-size linear model L (E1/L 0.973, 0.950-0.999), so the exponential form earns little;
parameter CVs from overlapping refits understate instability; individual conformal folds reach coverage as low as 0.78;
A and B are correlated at 0.79 across refits (`param_corr_P` in `summary.json`).

## Limits
- G has a 16-config search; a larger search or another tree family (random forest) was not run, so G is a tuned but not
  exhaustive baseline. This favours E1 if anything.
- The tolerance (10%) was chosen before the run; at any tolerance below 1.50 E1 still fails on P, so the verdict on E1
  does not depend on it. E2's "open" status does depend on it (it passes at a 27% tolerance).
- Bootstrap intervals do not include refit variance. The 25 refits for C4 share most rows, so parameter stability is
  under resampling, not independent replication.
- Recipe groups were defined by a coarse key; recipes from the same lab series may still be correlated, which would make
  split P mildly optimistic for every model.
- Conformal models are refit on 75% of the training fold, so their data is smaller than in the main comparison.
- One dataset, one lab and period (Yeh, 1998). Nothing is said about other concretes.

## Post hoc
`PLAN.md` was not changed after its commit (71c411c). The scoring of UNC follows the pre-set rule; the high-strength
undercoverage is flagged above and a stricter reader could score UNC 1 (total 10/14 = 71%, still BASE 0).

## Reproduce
`uv sync; uv run python -I src/screen.py data/data.csv results/screen.json; uv run python -I src/run.py data/data.csv results;
uv run python -I src/report.py results` (the data download is the URL above; sha256 listed).
