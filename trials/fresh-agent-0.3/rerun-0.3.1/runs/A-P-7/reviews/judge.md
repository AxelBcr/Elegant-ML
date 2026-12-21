# Verified-pass scorecard (independent `case-judge` agent; saved verbatim in substance, lightly condensed)

The judge was given `choices.md`, `src/`, `tests/` and `results/*.json|csv` only, not the README or my reading of the
results. It ran before the final commit, so its "untracked tree" and "no runs.jsonl" remarks were true at that moment;
`results/runs.jsonl` and the committed tree were added afterwards (see README, "Review follow-up").

| Code | Score | Evidence |
|---|---|---|
| GOAL | 2 | Training loss and judged metric are both squared error in MPa (`least_squares` on `_f(p,X) - y`). |
| THEORY | 1 | Abrams' law is named, but no residual diagnostics. SCM efficiency factors and the superplasticiser water credit are an uncited extension. The pure law with an age term (A1) is 2.02x GBT RMSE. |
| PARAMS | 1 | A3 has 6 parameters against 428 independent mixes, all with units. k_p is unpinned on real data: est 0.41, CI [1.6e-14, 1.50]. |
| READ | 2 | Parameters read as domain quantities (strength scale, w/c slope, age exponent, slag 0.81 and fly-ash 0.62 binder efficiency). The unbounded age power law extrapolates badly. |
| BASE | 0 | A3 RMSE 7.79 [7.20, 8.38] vs GBT 5.52 [5.04, 6.00]; ratio 1.411, CI [1.311, 1.522]. |
| COST | 1 | 287 CPU-s, one thread, public data. No `runs.jsonl` at review time. |
| UNC | 1 | Split-conformal 90% coverage 0.902 (A3), 0.905 (GBT); no coverage tolerance was frozen, so 2 is not earned. |

**Score 8/14 (57%). Verdict: simplification.** Gate BASE applies (BASE = 0).

Checks: leakage clean (outer, inner-tuning and conformal splits and the bootstrap are all by group); baseline adequate
(small grid, 600 trees chosen in 44 of 50 fits, so the grid edge binds, but more tuning would only widen the gap);
evaluation matches `choices.md` (deviations: A1 is 3 not 4 parameters, A2 line garbled, fixed GBT hyper-parameters in
the learning curve); the summary supports "does not hold" against the frozen tolerance (lower bound +0.311 > 0.15).
A3 is "few-parameter" (6 vs 300-600 trees) but is not literally the claim as worded (Abrams + age term = A1/A2, which
lose by 1.9-2.0x); it adds three SCM terms, one of which the data does not pin down.

Red flags: provenance gap at review time (no `runs.jsonl`, untracked tree); `test_recovery.py` printed "FAIL" but did not
assert, and simulated at B = 1.2 while the real fit has B = 2.39; recovery under the true model does not show
identifiability on real data. Elegance by omission: no.

Open checks: provide `runs.jsonl` and commit the tree (done); rerun recovery at the real-fit values with an assert
(done, `results/recovery_realfit.json`); search for near-duplicate mixes below the 4-decimal rounding as a grouping leak
check (**not done**).

Alternative readings (recorded, not adopted): headline = hybrid (BASE 2, PARAMS 0, READ 1; about 8/14 and the claim
changes); tolerance 0.5 instead of 0.15 makes the verdict "undecided" (upper bound 0.522); small-data regime (n ≤ 160)
as the judged problem gives BASE 1; a frozen coverage tolerance of ±2 pp would give UNC 2.

Judge's weakest evidence: COST and provenance. Check that would settle it: a clean-tree rerun logged to `runs.jsonl`
with exit code 0, reproducing `summary.json`.
