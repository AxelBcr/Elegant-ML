## Verified pass: concrete-strength case (Abrams law vs gradient-boosted trees)

I read the write-up, `PLAN.md`, `COMMITS.txt`, `results/results.json`, `results/claims.json` and the rubric (v0.2.0). I did not read `PLAN_REVIEW.md`, `src/` or the other `results/` files, and I ran no model.

**Problem.** Does a 3-parameter Abrams-law model, S = A·exp(−B·W/C)·(age/28)^k, predict concrete compressive strength about as well as tuned gradient-boosted trees (GBT)? The judged metric is out-of-fold RMSE in MPa. The data are UCI 165, 1030 rows. The pre-set rule is that the claim holds if the upper end of the 95% interval of the RMSE ratio to GBT is at most 1.10.

**Objectives.**
- Optimised: squared error in MPa, fitted by nonlinear least squares.
- Judged: RMSE in MPa.
- So GOAL is met.

**Strongest baseline.** The strongest baseline is tuned GBT. It had the same 8-configuration budget as RF and ridge, inner CV on the training part only, and a cluster bootstrap over mixes. It was run out of sample on two splits: P (identical inputs kept together) and Q (all ages of a mix kept together). Baseline strength is adequate. The write-up admits the 8-configuration budget is small, but a bigger budget could only widen the gap.

### Scorecard (pass: verified; rubric 0.2.0)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 2 | Least squares in MPa, judged on RMSE in MPa. The author scored this 1 because the model ignores 5 of 7 inputs. That is a capacity limit and does not make the loss a proxy. |
| THEORY | 1 | Abrams' law is a named result. Its assumptions are not checked on this data, and the age term is empirical. The model loses to plain ridge (ratio 1.58 [1.47, 1.69] on P). The author scored this 2. |
| PARAMS | 2 | p = 3 against 1030 rows. CV of A, B, k is 1.7 to 3.3% across the 15 outer fits (`abrams_param_stability`). The fits overlap heavily, which the write-up concedes. |
| READ | 2 | Closed form, with A = 70.8 MPa, B = 0.951 and k = 0.183 as physical quantities. |
| BASE | 0 | The ratio to tuned GBT is 2.65 [2.42, 2.89] on P and 1.97 [1.80, 2.15] on Q. Every reading of the Abrams model fails, and the smallest lower end is 1.24. |
| COST | 2 | Public data with a sha256, a `uv.lock`, and 279 s on one thread. I could not check the hardware or that it is one command. |
| UNC | 1 | Conformal coverage is 0.888 (P) and 0.933 (Q), inside the 85–95% tolerance fixed in `PLAN.md`. But it is descriptive only. It undercovers the top strength tercile (0.78 on P, 0.86 on Q). Intervals are about twice as wide as GBT's (34.6 vs 14.2 MPa on P). I took the lower score because I hesitated. |

**Score: 10 / 14 = 71%, band "elegant".** The BASE gate applies (BASE = 0 in a verified pass), so the **verdict is "simplification"**. The claim is not reproduced. The total matches the author's, but 3 of the 7 scores differ (GOAL 2, THEORY 1, UNC 1). The author's GOAL 1 and THEORY 2 offset my GOAL 2 and THEORY 1. UNC is 1 for both of us.

**Red flags.** None serious.
- Leakage is handled with grouped splits, and Q is the leak-free one.
- The baseline is tuned.
- No cherry-picking found: all models and both splits are reported, with 3 repeats.
- No elegance-by-omission flag: the problem is not shrunk.
- Limitation: `results/runs.jsonl` and `choices.md` are absent. I could not confirm exit codes or a clean tree, so provenance rests on `COMMITS.txt` and `PLAN.md`.

**Alternative readings.**
- GOAL 1 (the author's reading): the loss ignores most inputs. Total 9.
- THEORY 2 (the author's reading): the law is named and the fit is physical. Total 11.
- UNC 2: the pre-set 85–95% tolerance was passed. Total 11. UNC 0 is also possible if only conditional coverage counts.
- PARAMS 1: stability was measured only on overlapping folds. Total 9.
- The total ranges from about 8 to 12 of 14. BASE = 0 gives "simplification" under every reading.

**Weakest evidence and what would settle it.** The weakest criterion is UNC. A grouped or conditional-coverage check, with a tolerance fixed before the run, would settle it.

### Spot-check of 20 numbers
All 20 match `results.json` or `claims.json` at the precision written:
- RMSE for mean, Abrams, Abrams+SCM, saturating, ridge, ridge_poly, RF, GBT and untuned GBT on P and Q.
- Ratios and diffs for strict Abrams vs GBT on both splits.
- C2 ridge ratio 1.58 [1.47, 1.69].
- MAPE 33.5% vs 9.7%.
- Full-fit A, B, k.
- 279 s elapsed.
- The 24% tolerance bound (1.2417).
- The Q-split tercile coverages.

### Choices that could change the verdict

| Choice | Fixed before results? |
|---|---|
| Split P vs Q | Yes. Both are in `PLAN.md`, committed `eb1e969` before the run `cab240b`. |
| 10% tolerance and the interval-based decision rule | Yes, in `PLAN.md`. The README itself says the 10% is the author's own pick. |
| GBT tuning budget (8 configurations) | Yes, in `PLAN.md`. |
| Abrams form (strict 3 parameters vs SCM) | Strict and SCM were in the plan. |
| Saturating-age variant (M1c) | Added at plan review, `d9d88b3`, before the results commit. It was not in `PLAN.md`, which is stated as unedited. |
| Metric (RMSE, MAE, R2) | RMSE primary, in the plan. MAE and R2 are secondary. |
| Scoring in MPa vs log-MPa | Not examined in the plan. Log RMSE is reported afterwards and ranks the same. |

The commit order (plan, then code, then results) is consistent with pre-registration, but the commit dates are minutes apart and I could not independently verify them.

### Intervals
I checked 14 intervals: C1 ratios (6), strict-Abrams diffs (2) and C2 ratios (6). Each contains its point estimate, and the `point_inside_ci_all` flag in `claims.json` agrees.

```json
{"score": "10/14", "percent": 71, "band": "elegant", "verdict": "simplification", "BASE": 0,
 "numbers_checked": 20, "numbers_matched": 20, "intervals_checked": 14, "intervals_excluding_point": 0,
 "deciding_choices": [
  {"choice": "Split P vs Q", "fixed_before_results": true},
  {"choice": "10 percent tolerance and interval decision rule", "fixed_before_results": true},
  {"choice": "GBT tuning budget of 8 configurations", "fixed_before_results": true},
  {"choice": "Abrams form: strict 3-parameter vs SCM", "fixed_before_results": true},
  {"choice": "Saturating-age variant (M1c)", "fixed_before_results": false},
  {"choice": "Scoring in MPa vs log-MPa", "fixed_before_results": false}
 ]}
```
cost_usd 0.23709020000000003 turns 9
