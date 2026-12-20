# Does an Abrams-law model match gradient-boosted trees on concrete strength?

**Verdict: the claim does not hold** at the sample size of the real dataset (n = 1,030). The best Abrams-type model
(5 parameters) has RMSE 7.45 MPa against 5.46 MPa for LightGBM, a gap of 2.0 MPa (95% CI 1.5 to 2.5) on mix-grouped
cross-validation. The plain 3-parameter Abrams + age model is much worse still (10.45 MPa). The claim holds only in a
narrow regime: with about 80 training mixes or fewer, the 5-parameter model is at least as good as LightGBM (see
"Results"). This is a small-data effect and does not rescue the claim for the dataset as given.

## Question
Abrams' law says strength falls exponentially with the water/cement ratio, `f = A·exp(-B·w/c)`. Add a curing-age term
and you get a model with 3 parameters. Does it predict compressive strength about as well as gradient-boosted trees?
The judged metric is out-of-sample RMSE in MPa (MAE and R² are also reported).

## Data and licence
UCI ML Repository dataset 165, "Concrete Compressive Strength" (I-Cheng Yeh, 1998): 1,030 rows, seven mix components
(kg/m³), age in days, strength in MPa. Licence: CC BY 4.0, as stated on the UCI page (I did not re-check the page
during this run, so treat the licence as recalled, not verified). `fetch.py` downloads the zip with no login and writes
sha256 hashes to `results/data_hash.json` (xls: `710076c6…e0c4`). Data is not committed.
Facts found: 25 exact duplicate rows, and the 1,030 rows come from only **428 distinct mixes**, each measured at several ages.

## Method
Choices made unattended, with reasons:
- **Validation is grouped by mix.** The same mix at different ages must not sit in both train and test, or a flexible
  model memorises mixes. I use 5-fold GroupKFold over the 428 mixes, repeated 10 times with different group shuffles.
  Random-row CV is also reported to show how large the leak is.
- **Models** (all fitted in MPa space by least squares, no tuning of the Abrams models):
  - `abrams_wc_3p`: `A·exp(-B·w/c)·exp(s(1-√(28/t)))` (CEB-FIP age curve). 3 parameters. This is the claim's model.
  - `abrams_wc_logage_3p`: same with a log age term `1+s·ln(t/28)`.
  - `abrams_wb_5p`: w/c replaced by water/(cement + k₁·slag + k₂·fly ash), with k₁,k₂ fitted. 5 parameters. I added it
    because 3-parameter Abrams ignores slag and fly ash, which are large parts of this dataset. This is a generous
    reading of "built on Abrams' law".
  - `abrams_wb_freeage_6p`: also frees the age exponent.
  - Baselines: ridge on log-age, w/c, w/b and raw components; random forest (300 trees); **LightGBM** (600 trees, 12
    leaves, lr 0.03, subsampling 0.8). LightGBM settings are a reasonable fixed choice, not tuned, so the strongest
    baseline may be slightly stronger than reported. This works against the claim, but the gap is far larger than any
    plausible tuning gain.
  - Hybrid `abrams5p+lgb_resid`: the 5-parameter law plus LightGBM on its residuals.
- **"About as well" margin:** I define it as RMSE within 10% of LightGBM (about 0.55 MPa). I fixed this margin when
  writing up, after seeing the results, but the observed gap (36%) fails any margin one would reasonably pick.
- **Uncertainty:** 95% intervals from a bootstrap over mixes (2,000 resamples) of the repeat-averaged out-of-fold
  errors; paired differences use the same resamples. Also the sd over the 10 repeats. 90% split-conformal intervals
  (3 repeats, 25% of training mixes held out for calibration) are used to check coverage.
- Compute: 81 s on one thread in total (`results/results.json: compute_seconds`).
- Check: `recovery.py` simulates data from the 5-parameter model on the real mixes (noise sd 4 MPa) and refits it 20
  times. All parameters are recovered within 0.9% bias (`results/recovery.json`).

## Results
Grouped CV, mean over 10 repeats (`results/cv_grouped.csv`):

| Model | Params | RMSE MPa [95% CI] | MAE | R² |
|---|---|---|---|---|
| Abrams w/c + age | 3 | 10.45 [9.68, 11.29] | 8.45 | 0.61 |
| Abrams w/c + log age | 3 | 10.75 [9.95, 11.61] | 8.65 | 0.59 |
| Abrams w/binder + age | 5 | 7.45 [6.87, 8.02] | 5.86 | 0.80 |
| Abrams w/binder, free age exponent | 6 | 7.39 [6.83, 7.97] | 5.78 | 0.80 |
| Ridge (engineered features) | 9+ | 7.12 [6.56, 7.67] | 5.56 | 0.82 |
| Random forest | n/a | 6.06 [5.51, 6.62] | 4.34 | 0.87 |
| **LightGBM** | n/a | **5.46** [4.99, 5.91] | 3.91 | 0.89 |
| Abrams 5p + LightGBM residuals | 5 + trees | 5.58 [5.05, 6.15] | 4.06 | 0.89 |

Paired RMSE difference to LightGBM (`results/results.json: paired_rmse_diff_grouped`): 3-parameter Abrams +5.00
[4.23, 5.80]; 5-parameter +1.99 [1.47, 2.50]; ridge +1.66; random forest +0.61 [0.33, 0.89]; hybrid +0.12
[-0.19, 0.44] (indistinguishable). Run-to-run sd over repeats is 0.04 to 0.17 MPa, much smaller than the gaps.

Other findings:
- **Leakage:** with random-row CV, LightGBM drops to 4.15 MPa while the Abrams models barely move (7.37 for 5p). Trees
  profit from seeing the same mix at other ages; the Abrams models do not. Any published "trees ≫ law" number from
  random CV overstates the gap by about 1.3 MPa.
- **Where the law fails:** the largest cause is ignoring slag, fly ash and superplasticizer (3p→5p cuts RMSE by 3 MPa).
  Errors are 9.3 MPa for the 5p model at ages above 90 days against 5.3 MPa for LightGBM, so the age curve is also too rigid.
  Fitted values (full data): 5p model A=123 MPa, B=2.29, s=0.39, slag efficiency 0.76, ash efficiency 0.54.
  These are readable and plausible, which is the model's real strength.
- **Small data (learning curve, mean RMSE over 6 repeats × 5 folds, training subsampled; `results/results.json`):**

| train rows | 40 | 80 | 160 | 320 | 640 |
|---|---|---|---|---|---|
| Abrams 5p | 7.93 | 7.56 | 7.55 | 7.46 | 7.44 |
| LightGBM | 9.84 | 8.12 | 7.20 | 6.22 | 5.62 |
| Abrams 5p + LGB residuals | 8.11 | 7.27 | 6.74 | 6.03 | 5.65 |

  The law wins at 40 rows, is roughly level at 80, and loses from about 160 rows (the sd across folds is about 0.7 to
  1.1 MPa, so the 80-row difference is within noise). The curve for the law is almost flat: it has hit its bias floor.
- **Uncertainty:** split-conformal 90% intervals have coverage 0.91 for both models (sd over folds 0.06 and 0.04), so
  calibration works. The width is 26.8 MPa for the 5p law and 20.4 MPa for LightGBM. The law gives honest but wider intervals.
- **Age extrapolation (train ≤ 28 d, test later):** inconclusive. After removing test mixes seen in training, only 8
  test rows remain, because nearly every mix has several ages. The ≤7 d → >7 d split (270 test rows) gave RMSE 12.5
  (5p law), 15.1 (LightGBM), 11.4 (hybrid), 67.6 (ridge). So structure extrapolates better than trees, but it is a
  single split with a selected training subpopulation, so I draw no conclusion from it.

## Limits
- One dataset, one 5-fold scheme; mixes at several ages are correlated, and the bootstrap over mixes handles this.
- LightGBM and the other baselines are not tuned inside the CV (fixed settings). The Abrams models have no tuning knobs.
- The 5-parameter model is my extension of the claimed model, with the 3-parameter model as the literal claim. Neither
  matches the trees. I did not try other mechanistic terms (aggregate content, air entrainment, superplasticizer
  effect on water demand) that might close more of the gap.
- Data are lab mixes from one source; nothing here speaks to field concrete.
- The licence text was not re-checked online.

## Verdict
**Does not hold.** On the full dataset, trees beat the Abrams-plus-age model by 2.0 MPa (5 parameters) or 5.0 MPa
(3 parameters), with CIs that exclude zero and all 10 repeats agreeing. The claim holds only under a condition: when
fewer than about 100 labelled mixes are available, the 5-parameter law matches or beats LightGBM and is more readable.
The best use of the law is as a prior, since the hybrid (law plus trees on residuals) matches LightGBM at the full
sample and is better at small n. The law alone is not the elegant answer for this problem at this sample size.

## Reproduce
```
uv sync
uv run python fetch.py      # data + hashes
uv run python recovery.py   # parameter recovery test
uv run python run.py        # everything else, ~80 s, writes results/
```
