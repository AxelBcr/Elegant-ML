# Plan review (fresh-context subagent) and amendments — written and committed before any model run

PLAN.md stays unedited. These amendments are binding and are made before the first model fit.

Findings applied (reviewer item -> action):
1. Margin invented -> report ratio verdicts at margins 10%, 25%, 50%; primary stays 10% (a common +/-10% engineering
   tolerance for a strength estimate; it was fixed before results, not tuned to them).
2. M1 too narrow -> M1 (w/c, age power), M2 (w/c, log-saturating age) and M3 (w/binder + sp) are all reported as
   Abrams-family candidates. M3 is co-primary "extended" form.
3. Verdict truth table (frozen): at the 10% margin, with equivalence = upper 95% bound of RMSE ratio vs GBR <= margin:
   - M1 or M2 holds -> "holds".
   - neither holds, M3 holds -> "holds only under conditions": needs binder-based w/b and superplasticizer.
   - none holds but some interval straddles the margin -> "undecided / holds only under conditions" as stated.
   - all lower bounds > margin -> "does not hold".
   The claim wording (w/c + age) is the narrow form, so M3 cannot rescue the claim as worded.
4. Can-pass check: ratio M5 (RF, tuned) / M6 (GBR) is reported as a pipeline check that "about as good" can be produced.
   A ratio M1/M6 near 1 would trigger a pipeline audit before reporting.
5. Age: RMSE by age band (<=7, 28, >28) from the same out-of-fold predictions, 28 d as headline engineering case.
6. Fit: bounds are in code (A in [0,1e4], B in [0,10], n in [0,1.5]); 10 seeded starts (seed 0); best cost kept.
7. Only sklearn GradientBoostingRegressor is used (state in README); untuned default GBR (M7) added beside tuned.
8. Leakage: the PRIMARY split now groups by the 7 non-age features (same mix at several ages stays in one fold). The
   row-level duplicate-group split from PLAN.md is a SECONDARY check with 1 repeat of 5 folds (compute budget).
   The PLAN statement that a held-out-mix split "only widens the gap" is withdrawn; either direction is possible.
9. Interval: group bootstrap (by mix) of the pooled out-of-fold errors; percentile 95% two-sided. Training-set
   variability not included (limit, stated). No Nadeau-Bengio correction (limit, stated).
10. Interval is 95% two-sided (stricter than the 90% TOST equivalent); stated.
11. If RMSE-ratio and MAE-ratio verdicts at 10% differ, the outcome is "undecided" for that comparison.
12. C4 is descriptive and outside the verdict; coverage is pooled over rows (weighted by fold size) and width is
    reported. Calibration/training rows can share mixes only if the mix is split; groups are by mix inside the fold.
13. C2 is a sanity check, C3 descriptive. M4/M6 ratio is in the output.
14. SHA-256 of PLAN.md and PLAN_REVIEW.md are written into results/summary.json.
15. Share of total squared error from the top 5% of rows is reported. Exact duplicate rows are kept (they stay in
    one fold by grouping); a drop-duplicates rerun is not done (limit).
