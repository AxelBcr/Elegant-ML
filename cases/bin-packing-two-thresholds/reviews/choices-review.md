# Choices review

Findings, ranked from the side of the strongest rival. "Paper" is arXiv:2510.27353v2; "SS paper" is arXiv:cs/0210013v2.

1. **Baseline family.** "Strongest, per distribution" has no rule for scoring BASE across two distributions or against Sum-of-Squares (SS) and the added baseline. **Fix:** take the best rival by mean bins on each distribution and bootstrap the paired gap. BASE 2 if the interval is above 0 on both; 0 if it is wholly below 0 on either; otherwise 1.

2. **Ablation 3, search range.** Algorithms 4 and 5 forbid `a < g < b`; Algorithm 6 forbids `a < g <= b` (paper p.13). The same `(a, b)` therefore gives different bands, and `b = a+1` leaves first and best fit with no band. "Order matters little" also has no threshold, while Fig. 10d (p.15, read by eye) puts ab-BestFit about 0.3 points behind ab-WorstFit, above the 0.12 key effect. **Fix:** compare orders on one identical integer band, set the threshold now, and define the `b` range per order.

3. **Claim and Baseline tuning budget.** The source's selection of `(a, b)` is unclear: "over 1000 runs" (p.14) and "separately for each problem instance" (p.15). This can mean in-sample or per-instance hindsight selection. **Fix:** name both readings. Report a per-instance oracle, labelled as such, only to explain a missed target.

4. **SS in Baseline family.** The theorem is asymptotic. Its bound `sqrt(2nB)` (SS paper p.11) is 1,000 bins at n=5,000, B=100, too loose to predict anything here. An arc-flow LP on the two size laws (no rule simulated) gave zero optimal waste for both, so the asymptotic result does apply. For Uniform, levels 131 to 149 can never be completed, and the SS paper's SS' (pp.16-17) forbids creating them. **Fix:** say "asymptotic", add SS' on Uniform, and extend the item-count flip test to 100,000 items on a few instances.

5. **SS implementation.** The description is correct: the sum excludes levels 0 and C, an empty bin is a legal choice, and ties go to the highest level (SS paper p.2). The simulator's "first highest priority in opening order" would break ties wrongly. **Fix:** rank by `(-change in sum, level)` and test the change against Lemma 1.2.

6. **Items larger than capacity - b.** The boundary is off for worst fit: it affects `s >= 79` on Weibull (about 0.45 % of items), and `s > 126` for first fit, so no Uniform item. The prose (p.13) also differs from the code at both thresholds ("less than s+a", "greater than s+b"). README step 4 says "open a new one", against the literal code. **Fix:** follow Algorithms 4 to 6 and correct both texts. My reading of the listings otherwise matches the sheet.

7. **Scorer, key statistic.** The source reports mean and median relative to BestFit (pp.14-15), so "the source's" is inaccurate for mean bins. On Uniform, the rounded figures give 0.72 % as a ratio to c12 and 0.71 as a difference of BestFit ratios. **Fix:** keep the frozen gap and also report the difference of mean BestFit ratios and the median.

8. **Ablations.** The source's small-items explanation (H2, p.13) has no ablation. "Without any tight fit" is undefined (`a = -1` would also ban exact fits). **Fix:** add Uniform{1..100}, C=150, with published and reselected integers. State where exact fits go when step 1 is removed.

9. **Tolerances.** They are defensible but unexplained. Fig. 10d boxes suggest a per-instance spread near 0.3 %, about 0.01 points of standard error over 1,000 instances (my rough reading), so 0.05 leaves room for two independent samples. The "per instance" alternative has no pass threshold. **Fix:** write that reason and give the alternative a threshold.

10. **Missing row: UNC.** Whether uncertainty applies changes the maximum from 14 to 12. **Fix:** freeze 0, 1, 2 or N/A conditions before the run.

**Added baseline: hard-to-fill Sum-of-Squares.**
- State: `N(h)`, the number of bins at level `h`, for `0 < h < C`.
- `F(g) = P(size <= g)` under the known truncated law.
- `w(h) = max(F(C-h), 1e-4)^(-gamma)`.
- Potential: `Phi = sum w(h) * (N(h)^2 + lambda*N(h))`.
- For item `s`, choose among an empty bin (`h=0`) and occupied levels `h <= C-s` the move from `h` to `h+s` with the smallest change in `Phi`. Levels 0 and C contribute nothing. Ties go to the highest level.
- `gamma=0, lambda=0` is SS, which serves as the code check.
- Budget: `gamma` in {0, 0.5, 1, 2, 4}, `lambda` in {0, 1, 4, 16, 64}; 25 pairs on 100 separately seeded development instances per distribution, lowest mean bins, then one scoring on the 1,000.
- Size: under 60 lines; minutes if vectorised across instances.

changes needed

# Claimed pass

### Scorecard: two-threshold rule (pass: claimed; rubric: 0.2.0)

Optimised: `(a, b)` chosen to minimise bins relative to BestFit (Fig. 9, p.14). Judged: number of bins (p.4).

| Code | Score | Evidence |
|---|---|---|
| GOAL | 2 | Direct search on the judged count (Fig. 9, p.14). |
| THEORY | 1 | Explained in words by many items and few small ones (p.13); no derivation of the thresholds. |
| PARAMS | 2 → 1 | Two integers in size units; "several combinations" perform alike (p.14), with no spread of the chosen values reported. |
| READ | 2 | Tight fit, forbidden band, fallback order (pp.12-13); an expert can trace each decision. |
| BASE | 0 | Gains over c14 0.12 %, EoH 0.15 %, BestFit 3.39 %; over c12 0.71 % (p.14); 1,000 instances (Fig. 10, p.15). No interval, no SS, and held-out selection is not shown (pp.14-15). |
| COST | 1 | "A few minutes" on a laptop (p.15) and a code link (p.4); pinned dependencies and one command are not stated. |
| UNC | 0 | Means, medians and boxplots (pp.14-15); no calibrated statement. |

Score: 6 / 14 would follow from PARAMS 1; the table's final values are GOAL 2, THEORY 1, PARAMS 1, READ 2, BASE 0, COST 1, UNC 0, which total **7 / 14 (50 %)**. Verdict: **unverified** (BASE gate). Flags: possible in-sample selection.

Red flags: selection wording on pp.14-15; SS is absent from the comparison. Poor behaviour with few items is disclosed (p.15).

Weakest evidence: BASE.

Open checks:
- Fresh test instances with frozen integers, paired intervals, SS and the added baseline would settle BASE.
- Bootstrap reselection of `(a, b)` could raise PARAMS to 2.
- Access to the authors' code and a one-command run could raise COST (my fetch returned a "busy server" page).

Alternative readings (the table's lower scores govern):
- BASE 1, if the 1,000 instances were held out: 8 / 14 (57 %), partly elegant.
- UNC N/A, as packing decisions carry no forecast: 7 / 12 (58 %), still unverified with BASE 0.
- Both: 8 / 12 (67 %), elegant.
