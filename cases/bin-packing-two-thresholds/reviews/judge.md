# Verified pass

### Scorecard: two-threshold rule (pass: verified; rubric: 0.2.0)

| Code | Claimed | Verified | Evidence |
|---|---|---|---|
| GOAL | 2 | 2 | Integers are searched on the judged bin count (`run.py:102-110`; paper p. 14). |
| THEORY | 1 | 1 | Verbal mechanism, supported by ablation (2.777 and 1.949 without the band); thresholds are not derived. |
| PARAMS | 1 | 2 | Over 200 resamples, a is 1 (Weibull) or 5 to 6 (uniform); last banned hole 19 to 24 and 21 to 25; order stable (`choices.json`). |
| READ | 2 | 2 | Tight fit, banned band and fallback are traceable (`rules.py:74-83`). |
| BASE | 0 | 0 | Weibull, against Weighted Sum-of-Squares: -0.251 [-0.2577, -0.2443]. Uniform, against c12: 0.135 [0.1035, 0.166]. |
| COST | 1 | 2 | Public data, lock file, scripted commands, 206 s of recorded runs on a Ryzen 7 7700 desktop, Numba set to 4 threads. |
| UNC | 0 | 2 | Frozen 93 to 97 % criterion; coverage 96.0 and 95.8 % on 1,000 instances each. The interval was built by this case. |

Claimed: 7/14 (50 %). Verified: 11/14 (79 %). Verdict: **simplification** (BASE gate).

**Status.** The frozen rules give none. T1 is 0.008 [-0.0001, 0.0171]: inconclusive, since "contradicted" needs the whole interval below 0. "Partly-reproduced" needs one matching target, and there is none (`choices.md:61-62`). `not-reproduced` is a defensible label if declared as a decision taken after the results. **BASE** follows the frozen rule correctly.

**Numbers.** Targets, setup means, hindsight gaps, rule tables, size table, ablation values, resampling, transfer, coverage and post hoc values agree with `results/`. Exceptions:
- "8.6 % above it here" is derivable (2240.57 / 2063.67); its Fig. 10d counterpart is a figure reading that I could not verify.
- The mean 39.75 of DeepMind's items is absent from `results/`.
- README:139-143 turns "share saved" into "more bins". In "more bins" terms, 2.777, 1.949, 6.164, 1.786 and 3.924 become about 2.86, 1.99, 6.57, 1.82 and 4.08.

**Code.** Sum-of-Squares matches Definition 1.1 and the highest-level tie rule. c12 and c14 match the notebook; EoH and Algorithms 4 to 6 match the paper's listings. Development and test seeds differ. The bootstrap is paired. Runs are clean, exit 0, with the current sheet's hash. After the first run, `src/` changes are two added parts and figures. Post hoc has its own section. The 16 tests pass (3.17 s). SS' and the weighted penalty variant have no test.

**Red flags.**
- Hindsight selection in the source is strongly suggested: medians also match (uniform 2.82 against 2.82; gap to c12 0.885 against 0.88).
- It remains one reading. Page 14 names one pair per distribution. Page 15's "problem instance" may mean a distribution setting.
- Weibull has a second discrepancy: c14 against Best Fit is 3.17 here and about 3.27 implied by the source. Hindsight cannot move that. Rounding to nearest gives 3.25, and EoH 3.23 against 3.24.
- The reviewer's uniform baseline chose λ = 64, the grid edge. c12 is stronger there, so BASE is unaffected as recorded.

**Alternative readings** (the frozen ones govern).
- Source's baseline family (no Sum-of-Squares variants): BASE 1, 12/14, exemplary. The verdict depends on the added rivals.
- UNC scored on the published method: 9/14. UNC N/A: 9/12. Both stay simplification.
- COST 1 on a strict "one command": 10/14.
- PARAMS 1, if a five or six unit spread is wide: 10/14.
- Rounding to nearest: T3 is 3.281 and matches, so status becomes partly-reproduced.
- Per-instance tolerance for T1: fails (fewer bins on 42 %, equal on 15 %).

### Sum-of-Squares on the same rubric (post hoc)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | Squared level counts are a proxy, linked to waste by an asymptotic theorem. |
| THEORY | 2 | Csirik et al., Theorem 2.4; excess falls to 0.03 and 0.05 % at 100,000 items. |
| PARAMS | 2 | None fitted. |
| READ | 2 | Placement avoids piling bins at one level. |
| BASE | 0 | Against Weighted SS on Weibull -0.100 [-0.105, -0.096]; against two thresholds on uniform -3.76 [-3.81, -3.70] (my paired bootstrap on `bins_*.csv`). |
| COST | 2 | Same scripts. |
| UNC | 0 | No forecast recorded for it. |

9/14 (64 %), simplification.

## Fix before publishing

1. `README.md:4,28`: disclose that the frozen status rule covers no label here (T1 inconclusive, zero matches).
2. `README.md:39-43,66`: "The stronger rival was older" and "The rule that wins here" overstate. Weighted SS beats SS on Weibull (0.44 against 0.54); SS trails Best Fit on uniform 500. Label the c14 comparison post hoc.
3. `README.md:103-106`: quote page 14's fixed pairs, give both meanings of "problem instance", add the median matches and the Weibull baseline offset. Retitle as a likely explanation.
4. `README.md:158-160`: say that T3 matches under rounding and that the per-instance T1 criterion fails.
5. `README.md:188-189`: tie "a number chosen after seeing the instance" to this case's hindsight reading; the authors' procedure is unconfirmed (their repository returned "busy server").
6. `README.md:139-143`: correct the "more bins" percentages or say "share saved".
7. `README.md:151-153`: the reselected setting is (1, 39, first fit); the order changed from worst fit.
8. `README.md:108`: add WorstFit and SS' or drop "Every rule"; report the mean-ratio and median gaps the sheet promised.

Verdict: simplification (11/14, BASE gate).
Weakest evidence: the explanation of the missed gaps, especially on Weibull.
Settling check: rerun hindsight selection with sizes rounded to nearest, labelled post hoc, or read the authors' code.