---
title: "In-season batting averages: James-Stein shrinkage against the per-player MLE, nonparametric empirical Bayes and boosted trees"
slug: james-stein-batting-averages
status: partly-reproduced
domain: sports analytics (empirical Bayes estimation of many binomial rates)
problem: "predict each 2005 major-league batter's second-half batting ability from his first-half hits and at-bats, judged on Brown's noise-corrected total squared prediction error on the arcsine scale (TSE*)"
sources:
  - arXiv:0803.3697 (Brown 2008, Annals of Applied Statistics 2(1), doi:10.1214/07-AOAS138), Tables 1 to 6
  - doi:10.1080/01621459.1975.10479864 (Efron and Morris 1975), Table 1
  - doi:10.1080/01621459.2012.728154 (Xie, Kou, Brown 2012), Table 2
  - arXiv:1503.08503 (Weinstein, Ma, Brown, Zhang 2018, doi:10.1080/01621459.2017.1280406), Table 2
data:
  name: Retrosheet game-level batting lines, seasons 1996 to 2019 (batting.zip; companion file allplayers.zip, see Reproduction > Data)
  url: https://retrosheet.org/downloads/batting.zip
  licence: Retrosheet notice (free use, redistribution included, provided the attribution statement appears; https://www.retrosheet.org/notice.txt)
  sha256: c503fc782cb79817b4609aa6c9d14fba2a3cb3ef4bec0510f955a893c2b35431
  # allplayers.zip sha256: 623863b59089eb66d41f165fc8eaf8730512e58dc10904a9248d85d06c4dfa71
  # derived monthly_1996_2019.csv sha256: d1342013316c9ad68c791c9498489f9f538686c60319e583e90f4a277c0a2448
  # derived allstar_2005.csv sha256: b7e9211492754855040d21a035354fbcae260f37a614539eec4d37b68530c7e5
score_claimed: 7/14
score_verified: 9/14
rubric: 0.1.1
updated: 2026-12-17
---

# In-season batting averages: James-Stein shrinkage against the per-player MLE, nonparametric empirical Bayes and boosted trees

> The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may
> contact Retrosheet at "www.retrosheet.org".

## At a glance

- **Verdict**: partly-reproduced (simplification by the BASE gate)
- **Score**: verified 9/14; claimed 7/14; rubric 0.1.1
- **Deciding choice**: the C8 baseline is a boosted model trained on the nine previous seasons, fixed on 1996 to 2004 scores; flips if that model saw 2005 alone (tested by rerun), where it scores 0.494 against JS-G's 0.271.
- **Regime**: 567 batters of the 2005 season for the headline and 24 seasons from 1996 to 2019 for the replication; the run took 2 min 11 s on 6 processes.
- **Main failure**: C8: boosted minus JS-G is -0.0666 in mean TSE* [-0.0789, -0.0543] over 2005 to 2019, JS-G loses in all 15 seasons, and 14 of 73 entries of C1 to C6 miss.
- **Checks**: script lint 0 errors (2026-12-20); judge 2026-12-17

## In one paragraph

Brown (2008) predicted the second-half batting ability of the 2005 major-league batters from their first-half hits and
at-bats, and judged each rule by a noise-corrected total squared prediction error on an arcsine scale, normalised so
that the per-player average (the MLE) scores 1. The reproduction rebuilds his data from Retrosheet and reruns his
rules: positive-part James-Stein scores 0.535 against his 0.525 (Weinstein et al. recomputed 0.535), the overall mean
0.853 and NPEB 0.509, and the paired batter bootstrap puts James-Stein's gain over the MLE (0.47) and over the overall
mean (0.34) above 0. All ten C1 entries match and 59 of the 73 entries of C1 to C6 match: the case is partly
reproduced. Over the 24 seasons 1996 to 2019, James-Stein, NPEB and EB(MM) beat the MLE in every season, while the
overall mean loses to it in 10 seasons, and James-Stein within the pitcher and nonpitcher groups (JS-G) gains 0.23
over pooled James-Stein in all 24. The pre-registered comparison with the strongest baseline goes against JS-G: a
boosted-tree model trained on the nine previous seasons scores 0.067 lower on average over 2005 to 2019 (90 % interval
0.054 to 0.079) and wins all 15 test seasons. A ridge regression on the same features comes within 0.01 of it in 2005,
and the same boosted model trained within 2005 alone scores 0.494 against JS-G's 0.271: the edge comes from seasons of
history. JS-G stays a four-number rule with calibrated intervals; history-trained regression predicts better.

## The problem

Page numbers for Brown (2008) refer to the arXiv reprint (pages 1 to 42; journal pages 113 to 152).

- **Prediction**: for each batter $i$ with at least 11 at-bats in the first half of the regular season (games through
  30 June: Brown's "first three months, April through June", p. 5), predict his latent ability on the arcsine scale,
  $\theta_i = \arcsin\sqrt{p_i}$, from his first-half record. The prediction is scored on the batters who also have at
  least 11 at-bats in the second half (1 July to the last regular-season game; playoffs excluded). Season 2005 for the
  published targets; seasons 1996 to 2019 for the replication.
- **Judged metric**: Brown's normalised total squared error $\mathrm{TSE}^*$ (eqs. 3.1 to 3.5, pp. 13 to 15). With
  $H_{ji}$ hits and $N_{ji}$ at-bats of batter $i$ in half $j \in \{1, 2\}$,

  $$X_{ji} = \arcsin\sqrt{\frac{H_{ji} + 1/4}{N_{ji} + 1/2}}, \qquad X_{ji} \approx \mathcal{N}\big(\theta_i,\ \sigma^2_{ji}\big), \qquad \sigma^2_{ji} = \frac{1}{4N_{ji}},$$

  with $X$ and $\theta$ in radians ($\sin^2\theta$ is a batting average) and $\sigma^2$ in squared radians. Let
  $S_j = \{i : N_{ji} \ge 11\}$, $P_1 = |S_1|$, and $V = S_1 \cap S_2$ the validation set. A predictor
  $\delta = (\delta_i)_{i \in S_1}$ built from first-half data only is scored by

  $$\mathrm{SSPE}[\delta] = \sum_{i \in V} (X_{2i} - \delta_i)^2, \qquad \widehat{\mathrm{TSE}}[\delta] = \mathrm{SSPE}[\delta] - \sum_{i \in V} \frac{1}{4N_{2i}}, \qquad \mathrm{TSE}^*[\delta] = \frac{\widehat{\mathrm{TSE}}[\delta]}{\widehat{\mathrm{TSE}}[\delta_0]},$$

  where $\delta_0 = X_1$ is the per-player MLE (Brown's "naive" rule). Since
  $E[\mathrm{SSPE}[\delta] \mid X_1] = \sum_{i \in V} (\delta_i - \theta_i)^2 + \sum_{i \in V} 1/(4N_{2i})$,
  $\widehat{\mathrm{TSE}}$ estimates the total squared estimation error of $\theta$ over $V$. Every batter weighs 1;
  lower is better; $\mathrm{TSE}^* < 1$ beats the MLE.
- **Side metrics** (Brown's other columns): on the batting-average scale,
  $\widehat{\mathrm{TSE}}_R[\tilde R] = \sum_{V} (R_{2i} - \tilde R_i)^2 - \sum_{V} R_{2i}(1 - R_{2i})/N_{2i}$ with
  $R = H/N$, $\tilde R_i = \sin^2 \delta_i$ (the naive rule uses $R_{1i}$, the overall mean the mean of the $R_{1i}$),
  normalised by the naive rule ($\mathrm{TSE}^*_R$, eq. 3.6); and the at-bats-weighted
  $\widehat{\mathrm{TWSE}}[\delta] = \sum_V N_{1i}(X_{2i} - \delta_i)^2 - \sum_V N_{1i}/(4N_{2i})$, normalised the same
  way ($\mathrm{TWSE}^*$, eq. 5.1).
- **Data**: real. Per-game batting lines from Retrosheet, aggregated per batter, season and month; 567 batters in
  $S_1$ and 499 in $V$ for 2005; about 480 to 515 validation batters per season for 1996 to 2019 (Screen). The
  comparison uses real data only; simulations appear in the tests alone, and the permutation replicates reshuffle real
  hits between the two halves.
- **Constraints**: the information available on 30 June: each batter's first-half hits and at-bats (also per month)
  and his pitcher status, Brown's ground rules (p. 4). The boosted-tree baseline also learns from the first-half and
  second-half pairs of the nine previous seasons, information Brown's rules leave out; every comparison that turns on
  it says so.

## The elegant solution

**Model.** Hits are binomial with a constant ability over the season, independent across batters and halves:
$H_{ji} \sim \mathrm{Bin}(N_{ji}, p_i)$ (eqs. 2.1 and 3.3). The transformation with the constant $1/4$ in
$(H + c)/(N + 2c)$ removes the $O(1/N)$ bias of the arcsine transform: $\sin^2 E[X] = p + O(1/N^2)$ only for
$c = 1/4$ (eqs. 2.3 to 2.6), so $X_{1i}$ is close to normal with known variance $\sigma^2_{1i} = 1/(4N_{1i})$ for
$N \ge 11$ (Figs. 1 and 2).

**James-Stein (the key method).** The positive-part estimator shrinking toward a precision-weighted mean (eq. 4.17):

$$\delta^{JS}_i = \hat\mu_1 + \left(1 - \hat B\right)_+ (X_{1i} - \hat\mu_1), \qquad \hat B = \frac{P_1 - 3}{\sum_{k \in S_1} (X_{1k} - \hat\mu_1)^2/\sigma^2_{1k}}, \qquad \hat\mu_1 = \frac{\sum_{k \in S_1} X_{1k}/\sigma^2_{1k}}{\sum_{k \in S_1} 1/\sigma^2_{1k}}.$$

Two estimated quantities: $\hat\mu_1$, the league's ability in radians ($\sin^2 \hat\mu_1$ is a batting average), and
$\hat B$, the share of every batter's deviation attributed to noise. The rule is one straight line in $X_{1i}$ (Fig. 5),
with the same factor for every batter.

**Grouped James-Stein (JS-G).** The same formula applied separately to the pitchers and to the nonpitchers of $S_1$
(Brown's Table 3): four estimated quantities. It uses the pitcher flag that the boosted-tree baseline also receives,
so it is the arm compared with that baseline (claim C8).

**EB(MM), the parametric empirical Bayes sibling.** Under the prior $\theta_i \sim \mathcal{N}(\mu, \tau^2)$ the Bayes
rule is $\mu + \tau^2/(\tau^2 + \sigma^2_{1i})\,(X_{1i} - \mu)$ (eq. 4.4); EB(MM) plugs in the method-of-moments
solution of eq. 4.6, found by fixed-point iteration from $\tilde\mu = \bar X_1$:

$$\tilde\mu = \frac{\sum_k X_{1k}/(\tilde\tau^2 + \sigma^2_{1k})}{\sum_k 1/(\tilde\tau^2 + \sigma^2_{1k})}, \qquad \tilde\tau^2 = \frac{\Big(\sum_k (X_{1k} - \tilde\mu)^2 - \frac{P_1 - 1}{P_1}\sum_k \sigma^2_{1k}\Big)_+}{P_1 - 1}, \qquad \delta^{MM}_i = \tilde\mu + \frac{\tilde\tau^2}{\tilde\tau^2 + \sigma^2_{1i}}(X_{1i} - \tilde\mu).$$

Its shrinkage grows as at-bats fall; $\tilde\tau^2$ is the variance of true abilities in squared radians. Brown's
simulation uses $\tau^2 = 0.0011$ for the nonpitchers (p. 29).

**Theory it rests on.**

- James and Stein (1961): for $k \ge 3$ normal means with a common known variance, the shrinkage rule has lower total
  squared-error risk than the MLE for every $\theta$; shrinking toward the estimated mean costs one dimension, hence the
  constant $k - 3$ (Lindley 1962; Stein 1962; Efron and Morris 1975, eq. 2.3), and the positive part lowers the risk
  further.
- Empirical Bayes reading (Efron and Morris 1973): under $\theta_i \sim \mathcal{N}(\mu, \tau^2)$ with unit variances
  and $V = \sum_k (X_k - \bar X)^2$, $(k - 3)/V$ is unbiased for the Bayes shrinkage factor $1/(1 + \tau^2)$, so
  James-Stein estimates the Bayes rule with $\mu$ and $\tau^2$ unknown; its advantage over the MLE holds for any fixed
  $\theta$.
- Unequal variances: (4.17) is minimax for the $\sigma^{-2}$-weighted loss that $\mathrm{TWSE}^*$ scores. For the
  unweighted loss Brown states that minimaxity holds for the 2005 arrays of $N_{1i}$ (pp. 20 to 21, citing Brown 1975,
  Theorem 3; Berger 1985, Theorem 5.20; Lehmann and Casella 1998, Theorem 5.7) and shows no computation. The usual
  sufficient condition (Bock 1975) fails on these arrays, 564 against 216 (Checks for the verified scorecard), so the
  statement stays unverified.
- Assumptions and their status in the source: binomial counts with constant ability within the season, checked (§7:
  the two-halves $Z$ statistics give a Kolmogorov-Smirnov $p = 0.046$ and no Benjamini-Hochberg discoveries at
  $q^* = 0.05$; the monthly test gives a family-wise $P^* = 0.055$, p. 36); the normal approximation with known
  variance, checked for $N \ge 11$ (Figs. 1 and 2); independence across batters, assumed. The empirical Bayes
  optimality of EB(MM) further assumes a normal prior independent of $N$; both fail in 2005 (Fig. 3: the histogram of
  $X_1$ is "better modeled as a mixture of two distinct normal distributions", p. 22; Fig. 4: $R^2 = 0.18$ between $X_1$
  and $N_1$ for nonpitchers, 0.247 for all, p. 23).

## Baselines

Every rule predicts from the season's first-half data (the boosted model also learns from the nine previous seasons);
the pooled rules ignore the pitcher flag, the grouped rules and the boosted model use it.

| Arm | What it is | Tuning | Why it is here |
|---|---|---|---|
| Naive (MLE) | $\delta_i = X_{1i}$ | none | the per-player estimate; the denominator of $\mathrm{TSE}^*$ |
| Overall mean | $\bar X_1$, the unweighted mean over $S_1$ (eq. 4.2) | none | Brown's "group's mean" in Table 2; ignores individual records |
| Weighted mean | $\sum_{S_1} N_{1i}X_{1i}/\sum_{S_1} N_{1i}$ (within the group for Table 3), equal to $\hat\mu_1$ of eq. 4.17 | none | the second mean entry of the $\mathrm{TWSE}^*$ columns, Brown's generalised least squares mean for the weighted loss (pp. 25 to 26) |
| Group mean | the unweighted mean of $X_1$ over the batter's group (pitchers or nonpitchers) in $S_1$ | none | Brown's Table 3 rule applied to all batters; two numbers, zero shrinkage parameters |
| EB(ML) | eq. 4.8 to 4.9: $(\hat\mu, \hat\tau^2)$ by maximum likelihood under eq. 4.5 | none | Efron and Morris's heteroscedastic proposal, as Brown runs it |
| Harmonic-prior Bayes (HB) | formal Bayes with flat priors on $\mu$ and $\gamma = \tau^2$ (eq. 4.16); for fixed $\gamma$ the posterior of $\mu$ is normal, so $\delta_i$ is a one-dimensional integral over $\omega = \sigma^2_{\min}/(\gamma + \sigma^2_{\min}) \in (0, 1)$ (Brown's change of variables, p. 20; $d\gamma = \sigma^2_{\min}\omega^{-2}d\omega$), midpoint rule on $M$ equal cells, $M$ doubled from 512 until every $\delta_i$ moves by less than $10^{-6}$ | grid size set by that convergence test | the hierarchical-Bayes member of Brown's set |
| NPEB | Brown and Greenshtein's kernel rule, eqs. 4.13 and 4.14, $h = 0.25$ for $P > 200$, $h = 0.30$ otherwise (Brown's settings, $h \approx 1/\log P$, p. 19) | none | the best rule in Brown's Table 2; allows a prior of any shape |
| Grouped rules (EB(MM)-G, EB(ML)-G, HB-G, NPEB-G) | each rule fitted within pitchers and within nonpitchers (Table 3) | none | the pitcher flag given to every family |
| Boosted trees (GBM) | scikit-learn `HistGradientBoostingRegressor`, squared-error loss on $X_2$ with equal weights over $V$ (the judged loss up to a constant), trained on the validation batters of the nine previous seasons (1996 to 2004 for 2005: 4,455 rows), 13 first-half features (Protocol) | 40 random-search configurations scored by leave-one-season-out $\mathrm{TSE}^*$; refit with 5 seeds, predictions averaged | the tuned, supervised, high-capacity alternative Brown's ground rules exclude (p. 4); it learns the shrinkage function from history and optimises the judged loss directly |
| Published references (fixed) | later shrinkage rules on the same 2005 data, all batters, some with at-bats as a covariate, some with a nonparametric prior: binomial mixture 0.588, weighted least squares with at-bats 0.537, weighted GMLE 0.306 (null) and 0.301 (at-bats), SURE $\hat\theta^G$ 0.505, $\hat\theta^M$ 0.422, SPSURE $\hat\theta^{SG}$ 0.409, $\hat\theta^{SM}$ 0.419 (Xie, Kou, Brown 2012, Table 2); group-linear 0.302, dynamic 0.288 (Weinstein et al. 2018, Table 2) | as published | the level the shrinkage family reaches with at-bats or a nonparametric prior; reported beside the results without tolerances |

**Budget.** The shrinkage rules have no tuned constants (NPEB's bandwidth follows Brown's rule; the HB grid follows a
convergence test), so the boosted model's 40-configuration search is more tuning than the method gets. This favours
the baseline and is stated as such.

## Why it is elegant

Scorecard of James-Stein shrinkage from the sources alone. It was scored by an independent judge (claimed-pass report
of batch C, candidate C6: 9/14, "elegant") and re-checked here against the rubric's current anchors and gates. Three
changes: GOAL from 2 to 1, because eq. 4.17 is built for the weighted loss (p. 21); PARAMS from 2 to 1, because the
source reports neither the estimates nor their stability and the rubric's anchor 1 covers "each parameter has a
meaning while the stability of the estimates is unreported"; and the READ evidence, corrected (the judge's "players
with fewer at-bats shrink more" describes EB(MM), EB(ML) and NPEB, while eq. 4.17 shrinks every batter by one common
factor, p. 20). BASE stays at 1, with the later literature on the same data added to its evidence.

Scored form: James-Stein within Brown's pitcher groups (JS-G: eq. 4.17 applied to each group, four estimated
quantities), the form C8 tests. Pooled James-Stein (claim C1) trails every grouped rule by about 0.24 on all batters
and would score BASE 0.

### Scorecard: James-Stein shrinkage for batting averages (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | Judged: $\mathrm{TSE}^*$, unweighted squared error (Brown §3, pp. 14 to 15). Eq. 4.17 shrinks every batter by one common factor (p. 20): the empirical Bayes rule for a prior whose variance is proportional to $\sigma^2_{1i}$, with its constant set for the $\sigma^{-2}$-weighted loss, where it is minimax (p. 21). The two losses rank the rules differently on these data (Table 2: James-Stein lowest on $\mathrm{TWSE}^*$, 0.502; NPEB lowest on $\mathrm{TSE}^*$, 0.508 against 0.525). Evaluated on the judged metric |
| THEORY | 1 | Named results: James-Stein (1961) with Lindley's shift, the Efron-Morris empirical Bayes reading. Checked on the data: the binomial model (§7, KS $p = 0.046$, no BH discoveries at $q^* = 0.05$) and the transformation (Figs. 1 and 2). Failing: the normal prior (Fig. 3, p. 22) and independence of ability and at-bats (Fig. 4, $R^2 = 0.18$, remark 3b). Unweighted-loss minimaxity asserted without the computation (p. 21) |
| PARAMS | 1 | Four estimated quantities for JS-G, $\hat\mu_g$ and $\hat B_g$ in each pitcher group $g$, for 567 batters (81 pitchers, 486 nonpitchers), each with a meaning (the group's ability; the group's noise share). The source reports neither value nor any interval (adjusted from the judge's 2) |
| READ | 2 | Within each group, $\delta_i = \hat\mu_g + (1 - \hat B_g)(X_{1i} - \hat\mu_g)$: one straight line per group (Fig. 5 draws the pooled line). An expert predicts the move: a change in a batter's first-half value moves his prediction by $(1 - \hat B_g)$ times as much, toward his group's centre, whose $\sin^2$ is a batting average |
| BASE | 1 | JS-G on all batters, derived from Tables 3 and 6: 0.289, level with the group mean (0.288), the other grouped rules (0.294 to 0.315), dynamic group-linear (0.288, Weinstein et al. 2018, Table 2) and weighted GMLE with at-bats (0.301, Xie, Kou, Brown 2012, Table 2). Within the groups, SURE and at-bats rules sit lower (nonpitchers 0.261 to 0.290 against 0.359; pitchers 0.077 to 0.123 against 0.164; Xie, Kou, Brown 2012, Table 2), 0.06 to 0.09 on all batters with Table 6's weights, inside Brown's simulated SDs of pairwise differences (0.05 to 0.20, p. 29, Table 3's nonpitcher column). No interval anywhere; no tuned boosted model (ground rules, p. 4) |
| COST | 1 | Public data: the supplement sits behind a bot check, and a Retrosheet rebuild reproduces it (Screen). Formulas complete (Section 4); no code from the source; seconds of compute once the game logs are aggregated |
| UNC | 0 | Point predictions only; no intervals and no coverage |

Score: 7 / 14 (50 %). Verdict: partly elegant. Flags: none.
Red flags: single season and single split (Brown, p. 29: the standard deviations "cast doubt on whether the relations
among the entries ... would be stable across different baseball seasons"); a weak baseline set in the pooled
comparison (Table 2 holds untuned closed-form rules only, and the pitcher split, which Brown's own Tables 3 and 6 show
to carry most of the gain, appears in the separate Table 3 alone); validation set selected on second-half playing time
($N_2 \ge 11$ drops 68 of the 567, Screen).
Open checks: claim C8 decides BASE; the bootstrap spread of the four JS-G quantities decides PARAMS; the SURE check of
unweighted risk and the §7 checks over 24 seasons decide THEORY; the predictive-interval coverage of JS-G decides UNC;
the one-command run time decides COST.

For contrast, the boosted model on the same rubric: GOAL 2 (trained on the judged squared error), PARAMS 0 (hundreds
of leaves for 4,455 training rows), READ 0 (1 with post-hoc explanations), UNC 0 until the conformal intervals of the
UNC check are added.

### Verified pass (independent judge, 2026-12-17)

The judge's report, verbatim from the scorecard to its three closing lines (its 14 spot-checks, all matching, are
left out). The checks it left open are run under Results > Checks after the verified pass.

#### Scorecard: JS-G, James-Stein within pitcher groups (Brown eq. 4.17 per group)  (pass: verified, beside claimed)

I read the README, the code in `src/` and the files in `results/`. I ran no code. The numbers below were checked against `results/seasons.csv`, `metrics.json` and `targets.csv`. Where I recomputed a figure by hand from `seasons.csv`, it is marked "by hand".

**Objective lines.**
- JS-G minimises an unbiased risk for the σ⁻²-weighted squared loss, and Brown built eq. 4.17 for that loss.
- The judged metric is TSE\*, which is unweighted and noise-corrected on the arcsine scale, with the naive MLE scoring 1.

| Code | Claimed | Verified | Evidence for the verified row |
|---|---|---|---|
| GOAL | 1 | 1 | The rule is a proxy for the weighted loss and is evaluated on TSE\* (`metrics.py`, `run.py`). SURE of the unweighted risk (`estimators.sure_js`) lies below the MLE's risk in all 24 seasons (ratio 0.19 to 0.43). The rule never optimises the judged metric itself. |
| THEORY | 1 | 2 | Named results: James-Stein 1961, Lindley's shift, Efron-Morris. The plan's pre-set rule is met (`metrics.json` `seasons.theory`, `theory_2 = true`). 22 of 24 seasons show no Benjamini-Hochberg discovery in either binomial test (91.7 % against the 90 % bar). SURE for JS-G is below the MLE's risk in all 24 seasons. Bock's sufficient condition fails for nonpitchers in all 24 seasons and holds for pitchers in 5, so the theorem is not what is checked. In-sample SURE is the substitute check. |
| PARAMS | 1 | 1 | There are four quantities for 567 batters, each with a meaning (`js_g` in `base_2005.params`). Stability fails the pre-set bar for 3 of 4 (`params_check`, U1 90 % widths). Nonpitchers: μ̂ 0.0066 rad, B̂ 0.181. Pitchers: μ̂ 0.046 rad, B̂ 0.310. Season SD of B̂ is 0.052 (nonpitchers) and 0.120 (pitchers). Anchor 1 applies: meaningful parameters, stability reported and poor. |
| READ | 2 | 2 | The rule is one line per group, δ = μ̂\_g + (1 − B̂\_g)(X₁ − μ̂\_g). sin²μ̂ is a batting average and B̂ is the noise share (nonpitchers 0.78, pitchers 0.61 in 2005). An expert can say in advance how a prediction moves. The common factor ignores at-bats, which is a real limit: EB(MM)-G, EB(ML)-G and HB-G beat JS-G in 13 to 14 of 15 seasons. |
| BASE | 1 | **0** | Pre-set rule (C8): the baseline B is fixed on 1996 to 2004, and B is the boosted model (LOSO mean 0.241; Fay-Herriot 0.304, EB(MM)-G 0.312). Mean of TSE\*[GBM] − TSE\*[JS-G] over 2005 to 2019 is −0.0666, 90 % t-interval [−0.0789, −0.0543]. JS-G loses in all 15 seasons (by hand from `seasons.csv`). In 2005 the figures are 0.174 against 0.271 (difference −0.097), and the U1 interval is [−0.190, −0.030]. The gate applies: BASE = 0 gives "simplification". |
| COST | 1 | 1 | Public Retrosheet data with pinned hashes, `uv.lock`, and a 2 min 11 s run on 6 processes. The README lists three separate commands (`uv sync`, `fetch`, `run`), and `run` was timed after `fetch` with data present (`fetch` 7.4 s "files present"), so no clean-clone run was timed. Retrosheet republished its zips on 2026-12-11, and a hash mismatch makes `fetch` stop. Lower score taken on hesitation (see Open checks). |
| UNC | 0 | 2 | The pre-set UNC-2 rule is met (`seasons.unc`). 2005 coverage is 0.818 (80 %) and 0.906 (90 %), inside the ±0.035 and ±0.026 bands. The 2005 to 2019 mean is 0.785 and 0.886, within ±0.02 (seasons 0.747 to 0.819 and 0.854 to 0.909). The intervals are δ ± z√((1 − B̂)s² + 1/(4N₂)) from `checks.rule_intervals`. The mean sits 0.015 below nominal, so it is slightly narrow. |

Score: claimed 7 / 14 (50 %), verified 9 / 14 (64 %). The total would sit in the "elegant" band, but the BASE gate fires.
**Verdict: simplification.** Flags: none (GOAL is 1, so no proxy-optimised flag).

**Contrast rows (same rubric, same pass).**

| Code | Pooled James-Stein | Boosted model (strongest baseline) |
|---|---|---|
| GOAL | 1 | 2 (squared error on X₂ with equal weights, the judged loss up to a constant) |
| THEORY | 2, same pre-set rule. Bock fails in all 24 seasons, SURE ratio 0.44 to 0.69. | 0 (generic capacity; the features are hand-made) |
| PARAMS | 1 (μ̂ width 0.007, B̂ width 0.136) | 0 (100 trees of 8 leaves on 4,455 rows; no effective degrees of freedom reported) |
| READ | 2 | 0 (no explanation in the case) |
| BASE | 0 | 1 (see below) |
| COST | 1 | 1 |
| UNC | 2 (2005 coverage 0.822 and 0.918, mean 0.789 and 0.891) | 2 (split conformal; mean coverage 0.802 and 0.902). 2005 over-covers at 0.858 and 0.932, outside the 2005 bands, so the mean over seasons carries the score. |
| Score | 9 / 14 (64 %), simplification | 6 / 14 (43 %), partly elegant |

- **Pooled JS on BASE:** it trails JS-G by 0.231 on average over 24 seasons (24 of 24; by hand 0.2313). It trails the boosted model by 0.30 (0.578 against 0.281). It also trails pooled NPEB: NPEB minus JS is −0.019 [−0.036, −0.003] over 2005 to 2019.
- **Boosted model on BASE:** it beats every closed-form arm. Against EB(MM)-G, the best of those, it wins 14 of 15 seasons with a mean gap of 0.043 (by hand from `seasons.csv`). It scores 1 because ridge regression on the same history scores 0.183 against its 0.174 in 2005. Ridge was run in 2005 only, and its leave-one-season-out score (0.251) is near the boosted model's (0.241). Taking the lower score on hesitation, as the rubric requires.

**Red flags in the code.**
1. **Pitcher flag uses full-season games by position.** `data._pitcher_flag` sums `allplayers` over the whole season, so second-half roles leak into the grouping. Brown's own flag works the same way. JS-G and the boosted model both receive it, so the comparison is unaffected. The 2005 flag was checked only against Brown's file (it agrees on 823 matched batters).
2. **Validation set picked on second-half playing time.** `Split.V = N2 >= 11` drops 68 of 567 batters. The README flags this itself. Ablation 6 shows the sensitivity: JS-G scores 0.313 at N2 ≥ 30, against 0.271 at N2 ≥ 11.
3. **Seasons are not independent.** The 15-season t-interval ignores shared batters. The result survives: the boosted model wins 15 of 15 seasons and the 2005 bootstrap interval lies below 0.
4. **Boosted-model tuning is not leaky.** The 40 configurations were scored by leave-one-season-out on 1996 to 2004 only (`run.gbm_search`, `TRAIN`). Each test season trains on the nine seasons before it (`_gbm_season_task`), and all features are first-half or pitcher-flag information. The tuned score is optimistic, which the README says, and it can only favour the baseline.
5. **The UNC target is dominated by noise.** Coverage is measured on the observed X₂. The second-half noise 1/(4N₂) is about 80 % of the interval variance, and the shrinkage uncertainty (1 − B̂)s² is the rest. The test is only moderately sensitive to the part that matters.
6. **TSE-hat carries a small upward bias that differs by rule.** The gaps are about 0.012 (naive), 0.022 (JS) and 0.030 (overall mean), recorded as strict xfail tests. The pooled rules are therefore scored slightly low. The sizes are well under the 0.067 gap against the boosted model.
7. **Minor.** `targets.csv` stores bootstrap means (0.4672 and 0.3355) for D\_naive and D\_mean, while the README table shows point values (0.465 and 0.318). The two pitchers' parameter values coincide to six digits: the pooled B̂ is 0.6127708 and the pitchers' B̂ is 0.6127714. They come from different inputs, so I take it as chance, but I did not verify it.

**Open checks.**
- **COST 1 to 2:** run `uv sync`, `fetch` and `run` in a fresh clone on a laptop CPU, with a cold `data/cache`, and log the wall time.
- **THEORY, JS-G on unweighted loss:** simulate the unweighted risk of JS-G against the MLE at the realised N₁ arrays, with θ drawn from a two-group mixture and 1,000+ draws.
- **THEORY, independence:** check residual correlation by team.
- **UNC:** rescore coverage with the shrinkage term set to 0 and to 2×, to show the test can tell them apart.
- **BASE for the boosted contrast:** run ridge in all 15 test seasons against the boosted model.

**Three lines.**
- **Verdict:** simplification. JS-G scores 9/14 (64 %) verified against 7/14 claimed, but it loses to the boosted model in all 15 test seasons, so the BASE gate fires. Claimed BASE was 1 and verified BASE is 0.
- **Weakest evidence:** THEORY. The score of 2 rests on in-sample SURE and binomial checks. Bock's sufficient condition fails here, so unweighted minimaxity stays unproven, and independence across batters is assumed.
- **Check that would settle it:** the Monte Carlo risk of JS-G against the MLE under unweighted loss at the realised N₁ arrays, plus a team-clustered residual test.

## Results

Targets and tolerances were fixed before any run (the plan of 2026-12-16 and the review changes listed under
Reproduction). Reproduced values come from `uv run python -m james_stein_batting_averages.run --part all`
(2026-12-17): `results/targets.csv` holds every entry, `results/metrics.json` every number quoted below,
`results/seasons.csv` the per-season scores.

**Claims.**

- **C1** (Table 2, $\mathrm{TSE}^*$, all batters, pooled rules, $P_1 = 567$, $|V| = 499$): the seven published values
  and the ranking: the naive rule is the worst; NPEB, James-Stein and EB(MM) are the three best (remarks 1 and 2,
  pp. 21 to 22).
- **C2** (Table 2, $\mathrm{TSE}^*_R$ and $\mathrm{TWSE}^*$): the two other columns; James-Stein has the lowest
  $\mathrm{TWSE}^*$ (p. 26).
- **C3** (Table 3, subgroups; nonpitchers 486/435, pitchers 81/64): the four columns, plus the all-batters scores of
  the grouped rules, derived from Table 3's ratios.
- **C4** (Tables 4 and 5): first month predicting the rest (all batters), and five months predicting the last
  (nonpitchers with $N_1 > 25$).
- **C5** (Efron and Morris 1975, Table 1 and p. 313): the 18 batters of 1970 after 45 at-bats.
- **C6** (Weinstein et al. 2018, Table 2): James-Stein under within-batter hypergeometric reshuffles of hits between
  the halves.
- **C7** (stability, extension): Brown's "inferiority of the naive estimator" (p. 29) and his prediction
  $\mathrm{TSE}^*[\text{mean}] < 1$ (eq. 6.2) in every season 1996 to 2019.
- **C8** (BASE, extension; no source number): JS-G against the baseline $B$ chosen before the test seasons are scored:
  the candidate with the lowest mean $\mathrm{TSE}^*$ over 1996 to 2004 among the group mean, EB(MM)-G, EB(ML)-G,
  HB-G, NPEB-G, the Fay-Herriot rule of ablation 2 and the boosted model (its leave-one-season-out score from step 3).

**Key claim: C1, the James-Stein row.** Positive-part James-Stein roughly halves the MLE's error and beats the overall
mean on all batters of 2005: $\mathrm{TSE}^*[\mathrm{JS}] = 0.525$ against 1 and 0.852. Statistic:
$\mathrm{TSE}^*[\mathrm{JS}]$ with two paired differences, $D_{\mathrm{naive}} = 1 - \mathrm{TSE}^*[\mathrm{JS}]$ and
$D_{\mathrm{mean}} = \mathrm{TSE}^*[\mathrm{mean}] - \mathrm{TSE}^*[\mathrm{JS}]$, each with a 90 % interval from the
paired batter bootstrap (U1). Match: $|\mathrm{TSE}^*[\mathrm{JS}] - 0.525| \le 0.015$ and both intervals above 0.
Direction only (partial): both intervals above 0 with the value outside the tolerance. Contradicted: either interval
below 0. Any other outcome leaves the key claim open.

**How per-batter results are combined.** Within a season, sums over the batters of $V$ with equal weights, then the
ratio to the naive rule's $\widehat{\mathrm{TSE}}$ (so $\mathrm{TSE}^*$ is a ratio of sums). Across seasons, the
equal-weight mean of per-season $\mathrm{TSE}^*$ values and of per-season paired differences.

**Uncertainty.**

- **U1, paired batter bootstrap (2005)**: resample the 567 batters of $S_1$ with replacement, 2,000 times (seed 0);
  refit every first-half rule on each resample; score on the resampled batters that belong to $V$; the boosted model's
  predictions stay fixed per batter (it is trained on other seasons). Percentile 90 % intervals for each
  $\mathrm{TSE}^*$ and each paired difference.
- **U2, hypergeometric reshuffles (Weinstein et al. 2018, §5)**: for each batter draw
  $H^*_{1i} \sim \mathrm{Hypergeometric}(N_{1i} + N_{2i},\ H_{1i} + H_{2i},\ N_{1i})$ and set
  $H^*_{2i} = H_{1i} + H_{2i} - H^*_{1i}$; 1,000 rounds (seed 0); mean and standard deviation of every
  $\mathrm{TSE}^*$ and paired difference. The reshuffle keeps each batter's season and at-bats and removes any drift
  within the season. It applies to the rules that use half-season totals; the boosted model, which uses monthly
  features, enters U1 and U3 only.
- **U3, seasons**: the full analysis on every season 1996 to 2019; the mean and a 90 % $t$-interval of per-season
  paired differences, and the count of seasons each rule wins.

**Tolerance classes** (for every published entry):

- **D, fully determined** (overall mean, group mean, weighted mean): $\pm 0.002$. The values follow from the data
  alone; the slack covers rounding to three decimals and the one at-bat that separates the Retrosheet rebuild from
  Brown's file (Screen).
- **C, closed form with documented variants** (James-Stein, EB(MM), EB(ML)): $\pm 0.015$. Two published computations
  of James-Stein on the same data differ by 0.010 (0.525 in Brown and in Xie, Kou, Brown; 0.535 in Weinstein et al.);
  EB(MM) has a one-step and a converged version (p. 17); EB(ML) can sit on the boundary $\hat\tau^2 = 0$.
- **N, numerical integration** (HB): $\pm 0.015$.
- **K, kernel with a tuning constant** (NPEB): $\pm 0.030$. Brown reports results "moderately robust" to $h$ within
  $\pm 0.05$ (p. 19), and eq. 4.13 leaves room in the neighbour set and the kernel variance (Risks).

A multi-entry row matches when every entry lies within its class tolerance; `results/targets.csv` keeps the
per-entry results.

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1 | $\mathrm{TSE}^*$, overall mean | 0.852 (Table 2, p. 22) | 0.853 | $\pm 0.002$ | yes |
| C1 | $\mathrm{TSE}^*$, EB(MM) | 0.593 (Table 2) | 0.585 (one-step version: 0.593, ablation 10) | $\pm 0.015$ | yes |
| C1 | $\mathrm{TSE}^*$, EB(ML) | 0.902 (Table 2) | 0.888 | $\pm 0.015$ | yes |
| C1 | $\mathrm{TSE}^*$, NPEB | 0.508 (Table 2) | 0.509 | $\pm 0.030$ | yes |
| C1 | $\mathrm{TSE}^*$, harmonic prior | 0.884 (Table 2) | 0.881 | $\pm 0.015$ | yes |
| C1 key | $\mathrm{TSE}^*$, James-Stein | 0.525 (Table 2; recomputed as 0.535 in Weinstein et al., Table 2) | 0.535 | $\pm 0.015$ | yes |
| C1 key | $D_{\mathrm{naive}}$ and $D_{\mathrm{mean}}$ | 0.475 and 0.327 (implied by Table 2) | 0.465 and 0.318; U1 90 % intervals [0.236, 0.694] and [0.135, 0.617] | both U1 90 % intervals above 0 | yes |
| C1 | ranking | naive worst; best three are NPEB, James-Stein, EB(MM) (pp. 21 to 22) | NPEB 0.509, JS 0.535, EB(MM) 0.585, mean 0.853, HB 0.881, EB(ML) 0.888, naive 1 | holds as a set | yes |
| C2 | $\mathrm{TSE}^*_R$: mean, EB(MM), EB(ML), NPEB, HB, JS | 0.887, 0.606, 0.925, 0.509, 0.905, 0.540 (Table 2) | 0.887, 0.599, 0.910, 0.510, 0.902, 0.540 | class tolerances | no (EB(ML) 0.0004 outside) |
| C2 | $\mathrm{TWSE}^*$: mean, weighted mean, EB(MM), EB(ML), NPEB, HB, JS | 1.120, 0.741, 0.626, 0.607, 0.560, 0.600, 0.502 (Table 2) | 1.116, 0.742, 0.632, 0.601, 0.553, 0.599, 0.502; James-Stein lowest | class tolerances, and James-Stein lowest | no (overall mean 0.002 outside) |
| C3 | nonpitchers $\mathrm{TSE}^*$: mean, EB(MM), EB(ML), NPEB, HB, JS | 0.378, 0.387, 0.398, 0.372, 0.391, 0.359 (Table 3, p. 28) | 0.378, 0.357, 0.398, 0.373, 0.395, 0.348 | class tolerances | no (EB(MM) off by 0.030) |
| C3 | nonpitchers $\mathrm{TWSE}^*$: mean, weighted mean, EB(MM), EB(ML), NPEB, HB, JS | 0.607, 0.561, 0.494, 0.477, 0.527, 0.473, 0.469 (Table 3) | 0.606, 0.561, 0.479, 0.477, 0.528, 0.475, 0.469 | class tolerances | no (EB(MM) off by 0.0154) |
| C3 | pitchers $\mathrm{TSE}^*$ ($h = 0.30$): mean, EB(MM), EB(ML), NPEB, HB, JS | 0.127, 0.129, 0.117, 0.212, 0.128, 0.164 (Table 3) | 0.127, 0.129, 0.118, 0.212, 0.132, 0.165 | class tolerances | yes |
| C3 | pitchers $\mathrm{TWSE}^*$: mean, weighted mean, EB(MM), EB(ML), NPEB, HB, JS | 0.262, 0.262, 0.191, 0.180, 0.266, 0.190, 0.226 (Table 3; the naive entry is printed 0.982) | 0.235, 0.234, 0.171, 0.161, 0.238, 0.174, 0.202; naive 1 | class tolerances; the naive entry is 1 by definition | no (only NPEB within) |
| C3 | all batters, grouped rules: group mean, EB(MM)-G, EB(ML)-G, NPEB-G, HB-G, JS-G | derived: each rule's Table 3 ratios weighted by the realised naive $\widehat{\mathrm{TSE}}$ of each group (about 0.288, 0.294, 0.297, 0.315, 0.297, 0.289 with Table 6's expected weights 1.154 and 0.646) | realised weights 1.015 and 0.743 give targets 0.272, 0.278, 0.279, 0.304, 0.280, 0.277; reproduced 0.272, 0.260, 0.280, 0.305, 0.284, 0.271 | class tolerances around the derived value | no (EB(MM)-G off by 0.018) |
| C4 | first month, all batters: mean, EB(MM), NPEB, JS | 0.250, 0.240, 0.169, 0.218 (Table 4, p. 30) | 0.250, 0.241, 0.169, 0.218 | class tolerances | yes |
| C4 | five months, nonpitchers with $N_1 > 25$: mean, EB(MM), NPEB, JS | 0.955, 0.904, 0.944, 0.808 (Table 5, p. 31) | 0.954, 0.880, 0.941, 0.919 | class tolerances | no (EB(MM) off by 0.024, JS by 0.111) |
| C5 | 18 batters, total squared prediction error on Efron and Morris's scale: MLE, James-Stein | 17.56, 5.01 (p. 313) | 17.57, 5.00 | $\pm 0.05$ each | yes |
| C5 | efficiency; batters closer under James-Stein | 3.50; 15 of 18, worse for Clemente, Swoboda, E. Rodriguez (p. 313) | 3.51; 15 of 18, worse for Clemente, Swoboda, E. Rodriguez | $\pm 0.05$; exact | yes |
| C5 | grand mean and shrinkage factor | $\bar X = -3.275$, $(k - 3)/V = 0.791$ (eq. 2.5, p. 312) | $-3.317$, 0.791 | $\pm 0.005$, $\pm 0.003$ | no (grand mean off by 0.042) |
| C6 | James-Stein, mean $\mathrm{TSE}^*$ over 1,000 reshuffles: all, pitchers, nonpitchers | 0.543, 0.239, 0.234 (Weinstein et al., Table 2) | 0.547, 0.255, 0.234 | $\pm 0.020$ each | yes |
| C7 | the naive rule has the highest $\mathrm{TSE}^*$ of Brown's seven pooled rules | every season 1996 to 2019 ("absolutely confirmed" for 2005, p. 29) | 14 of 24 seasons | holds in all 24 seasons | no |
| C7 | $\mathrm{TSE}^*[\text{overall mean}] < 1$ | every season 1996 to 2019 (eq. 6.2, from Table 6 for 2005) | 14 of 24 seasons | holds in all 24 seasons | no |
| C8 | mean over 2005 to 2019 of $\mathrm{TSE}^*[B] - \mathrm{TSE}^*[\text{JS-G}]$, $B$ chosen on 1996 to 2004 (C8) | no source claim | $B$ = boosted trees; $-0.067$, 90 % $t$-interval $[-0.079, -0.054]$ | 90 % $t$-interval (14 df): above 0, JS-G beats; contains 0, tie; below 0, JS-G loses | JS-G loses |
| C8 | the same difference in 2005 alone | no source claim | $-0.097$ (0.174 against 0.271); U1 interval $[-0.190, -0.030]$ | U1 90 % interval, read the same way | JS-G loses |

C1 to C6 decide the reproduction status: `reproduced` when every row matches; `partly-reproduced` when the key claim
holds in direction and some rows miss; `not-reproduced` when the key claim is contradicted or most C1 rows miss. C7 and
C8 are extensions: they feed the verified scorecard and the lessons. In C8 the baseline $B$ is fixed on 1996 to 2004,
so the test seasons carry no selection; the boosted model's leave-one-season-out score is optimistic after its
40-configuration search, which can only favour its choice. Every candidate's difference with JS-G is reported beside
the decision row. The verified BASE score follows C8: 2 when the interval lies above 0, 1 when it contains 0, 0 when
it lies below 0 (gate: simplification). The pooled James-Stein against pooled NPEB is reported with the same statistic
as a secondary row.

### Verdict: partly reproduced

The key claim matches: $\mathrm{TSE}^*[\mathrm{JS}] = 0.535$ lies within 0.015 of 0.525 (it equals Weinstein et al.'s
recomputation), and both paired bootstrap intervals lie above 0. All ten C1 entries match, and 59 of the 73 entries of
C1 to C6 match. The 14 misses, by cause:

- **EB(MM), 4 misses** (C3 nonpitchers twice, C3 derived, C4 Table 5). The plan fixed the converged solution of
  eq. 4.6. Brown's Table 2 entries equal the one-step version to three decimals in all three columns (0.593, 0.606,
  0.626; ablation 10) and his Table 5 entry lies 0.006 from it (0.898). His nonpitcher entries (0.387, 0.494) equal,
  to three decimals, the one-step $\tilde\tau^2$ combined with the precision-weighted centre $\hat\mu_1$, a variant
  found after the run and reported as a diagnostic only.
- **Pitchers' $\mathrm{TWSE}^*$, 6 misses.** Brown's seven non-naive entries are 1.09 to 1.12 times ours (NPEB stays
  within its $\pm 0.030$) and his naive entry is printed 0.982; the pitchers' $\mathrm{TSE}^*$ column, computed from the
  same fits, matches in all six entries. Cause unidentified.
- **Table 5 James-Stein, 1 miss**: 0.919 against 0.808. Our $\hat B = 0.744$; on our data a common factor near
  $B = 0.26$ would give 0.808. Cause unidentified (the estimation set, 498 nonpitchers with $N_1 \ge 26$, reproduces
  Brown's counts).
- **Two near misses**: EB(ML)'s $\mathrm{TSE}^*_R$ (0.910, 0.0004 outside the tolerance) and the overall mean's
  $\mathrm{TWSE}^*$ (1.116, 0.002 outside). Giving Sal Fasano Brown's July at-bat count moves them by at most 0.0003
  (1.116 and 0.910).
- **Efron and Morris's grand mean**: the printed $\bar X = -3.275$ equals their transform of the pooled average,
  $f_{45}(215/810) = -3.276$; eq. 2.3 uses the mean of the $X_i$, which is $-3.317$ from their own column 4. The losses
  17.57 and 5.00 and the factor 0.791 match.

### C7 and C8 (extensions)

**C7 fails as stated.** The naive rule is the worst of Brown's seven in 14 of 24 seasons. In the other 10 (1999,
2003, 2004, 2007, 2008, 2010, 2012, 2013, 2014, 2018) the overall mean scores above 1 (up to 1.27 in 2003), and EB(ML)
and HB also exceed 1 in 5 seasons (up to 1.20). James-Stein, NPEB and EB(MM) beat the naive rule in all 24 seasons
(worst seasons 0.846, 0.785 and 0.945). By the reasoning of Brown's Table 6, the mean beats the MLE when
$\sum 1/(4N_{1i})$ exceeds $\mathrm{SSE}(X_2) - \sum 1/(4N_{2i})$, and the spread of abilities that sets
$\mathrm{SSE}(X_2)$ moves from season to season.

**C8: JS-G loses to the boosted model.** Mean $\mathrm{TSE}^*$ over 1996 to 2004 fixed $B$ before any test season was
scored (the boosted model enters with its leave-one-season-out score):

| Candidate | Mean $\mathrm{TSE}^*$ 1996 to 2004 | Mean of $\mathrm{TSE}^*[\cdot] - \mathrm{TSE}^*[\text{JS-G}]$, 2005 to 2019 | 90 % $t$-interval | Seasons JS-G better (of 15) | 2005, U1 interval |
|---|---|---|---|---|---|
| boosted trees ($B$) | 0.241 | $-0.067$ | $[-0.079, -0.054]$ | 0 | $[-0.190, -0.030]$ |
| Fay-Herriot | 0.304 | $-0.015$ | $[-0.042, 0.013]$ | 5 | $[-0.159, 0.063]$ |
| EB(MM)-G | 0.312 | $-0.023$ | $[-0.032, -0.015]$ | 1 | $[-0.048, 0.031]$ |
| HB-G | 0.315 | $-0.024$ | $[-0.034, -0.013]$ | 2 | $[-0.019, 0.056]$ |
| EB(ML)-G | 0.319 | $-0.021$ | $[-0.029, -0.013]$ | 1 | $[-0.023, 0.056]$ |
| NPEB-G | 0.364 | $+0.026$ | $[0.006, 0.045]$ | 10 | $[-0.012, 0.142]$ |
| group mean | 0.383 | $+0.044$ | $[0.027, 0.062]$ | 14 | $[-0.090, 0.118]$ |

The pre-set rule gives a verified BASE of 0, and the gate gives the verdict "simplification". The secondary row,
pooled NPEB minus pooled James-Stein over 2005 to 2019, is $-0.019$ $[-0.036, -0.003]$: NPEB beats pooled James-Stein
(James-Stein better in 5 of 15 seasons). Mean $\mathrm{TSE}^*$ over 2005 to 2019: boosted trees 0.281, EB(MM)-G and
HB-G 0.324, EB(ML)-G 0.327, Fay-Herriot 0.333, JS-G 0.348, NPEB-G 0.374, group mean 0.392, NPEB 0.558, James-Stein
0.578, EB(MM) 0.634, HB 0.814, EB(ML) 0.819, overall mean 0.942 (`results/fig_seasons.png`). The boosted model's
search chose a strongly regularised configuration (learning rate 0.032, 100 trees of 8 leaves, at least 200 rows per
leaf, all features); its five seeds give identical predictions.

### Uncertainty

- **U1 (2005, 2,000 resamples)**: single-season intervals are wide: James-Stein $[0.306, 0.764]$, JS-G
  $[0.045, 0.460]$, NPEB $[0.321, 0.719]$. NPEB minus James-Stein $[-0.132, 0.108]$ (a tie); James-Stein minus JS-G
  $[0.097, 0.472]$; EB(MM) minus James-Stein $[-0.007, 0.119]$. The half-sampling run (283 batters without
  replacement) gives NPEB $[0.316, 0.708]$ and NPEB minus James-Stein $[-0.129, 0.093]$, close to the bootstrap:
  duplicated batters do not distort NPEB's interval.
- **U2 (1,000 reshuffles)**, mean (SD): overall mean 0.919 (0.162), EB(MM) 0.630 (0.124), EB(ML) 0.863 (0.172), NPEB
  0.500 (0.103), HB 0.857 (0.171), James-Stein 0.547 (0.119), group mean 0.305 (0.085), JS-G 0.251 (0.093),
  Fay-Herriot 0.196 (0.086). Paired: James-Stein minus JS-G 0.296 (0.099), Fay-Herriot minus JS-G $-0.055$ (0.045),
  NPEB minus James-Stein $-0.047$ (0.055).
- **U3 (24 seasons)**, mean and 90 % $t$-interval of per-season differences: naive minus James-Stein 0.428
  $[0.384, 0.471]$ (24 of 24 seasons); overall mean minus James-Stein 0.374 $[0.330, 0.418]$ (24 of 24); James-Stein
  minus JS-G 0.231 $[0.196, 0.266]$ (24 of 24); NPEB minus James-Stein $-0.024$ $[-0.037, -0.010]$ (James-Stein
  better in 7); EB(MM) minus James-Stein 0.056 $[0.043, 0.069]$; EB(MM)-G minus JS-G $-0.021$ $[-0.027, -0.015]$
  (JS-G better in 2). Wins among Brown's seven: NPEB 17 seasons, James-Stein 6, EB(MM) 1. Wins among all arms over
  2005 to 2019: boosted trees 9, Fay-Herriot 3, EB(MM)-G, EB(ML)-G and HB-G 1 each.

### Checks for the verified scorecard (outcomes)

These are the outcomes of the checks fixed in the plan; the verified scorecard that reads them is under Why it is
elegant > Verified pass.

- **BASE**: C8 reads "JS-G loses": 0 under the pre-set rule (gate: simplification).
- **PARAMS**: U1 90 % interval widths of the JS-G quantities: nonpitchers $\hat\mu$ 0.007 rad and $\hat B$ 0.181
  (2005 values 0.546 and 0.782); pitchers $\hat\mu$ 0.046 rad and $\hat B$ 0.310 (0.397 and 0.613). The stability
  criterion ($\hat B$ narrower than 0.10, $\hat\mu$ narrower than 0.02 rad) fails for three of the four. Standard
  deviations across the 24 seasons: nonpitchers 0.009 and 0.052, pitchers 0.016 and 0.120. Pooled $\hat\mu_1$ and
  $\hat B$: widths 0.007 and 0.136.
- **THEORY**: in 2005 the two-halves test gives 496 batters, $Z$ mean 0.090 and SD 0.997, Kolmogorov-Smirnov
  $p = 0.044$ (paper 0.046) and no BH discovery; the monthly test 516 batters (38 pitchers; paper 514 and 36), no BH
  discovery and $P^* = 0.056$ (paper 0.055). Over 24 seasons, 22 have no BH discovery in either test (2003: one in the
  two-halves test; 2007: one in the monthly test), and the Kolmogorov-Smirnov $p$ falls below 0.05 in 2005 alone.
  Bock's condition fails in every season for the pooled rule and for nonpitchers and holds for pitchers in 5 seasons.
  SURE lies below the MLE's risk in all 24 seasons for both forms (ratio 0.19 to 0.43 for JS-G, 0.44 to 0.69 pooled).
  The pre-set THEORY-2 criterion is met.
- **UNC**: JS-G's intervals cover 0.818 (80 %) and 0.906 (90 %) of the 2005 validation batters, inside the binomial
  bands, and 0.785 and 0.886 on average over 2005 to 2019 (seasons 0.747 to 0.819 and 0.854 to 0.909), within
  $\pm 0.02$: the pre-set UNC-2 criterion is met. Pooled James-Stein: 0.789 and 0.891; EB(MM): 0.797 and 0.893; the
  boosted model's conformal intervals: 0.802 and 0.902 (2005: 0.858 and 0.932).
- **COST**: one command after `fetch`, 2 min 11 s with 6 processes on a desktop CPU (Commands run).

### Checks after the verified pass

Three of the judge's open checks, run on 2026-12-17 after the verified pass. They leave the verdict as the judge set
it. Checks 2 and 3 come from `uv run python -m james_stein_batting_averages.run --part judge_checks`
(`results/metrics.json`, key `judge_checks`).

1. **COST, fresh copy.** The case's tracked files (code, tests, `pyproject.toml`, `uv.lock`, this README and
   `results/derived_sha256.json`, every other result left out) copied to a folder in the system temp folder, with no
   `data/` and an empty uv cache (`UV_CACHE_DIR` inside the copy). `uv sync` 89.8 s (wheels downloaded), `fetch`
   261 s (71 MB from Retrosheet; zip and derived-table hashes match), `run --part all --jobs 6` 652 s (base 500 s,
   seasons 36 s, ablations 11 s, judge checks 8 s, loading the data and writing the targets the rest): 16 min 43 s
   in all, timed on a loaded machine (other cases' runs active, processor load 100 %), so an upper bound on the clean
   time. The main run under the CPU lock took 2 min 11 s (Commands run). The copy's `targets.csv` and `seasons.csv`
   are byte-identical to `results/`, and all 2,689 values of its `metrics.json` outside timings and environment are
   equal. A clean clone stays well under one hour.
2. **Ridge against the boosted model, 15 test seasons.** The ridge of ablation 9 ($\alpha = 6.16$, chosen once by
   leave-one-season-out on 1996 to 2004, score 0.251) is refit for each test season on its nine previous seasons, as
   the boosted model is. Mean $\mathrm{TSE}^*$ over 2005 to 2019: ridge 0.2812, boosted model 0.2813; ridge minus
   boosted model $-0.0001$, 90 % $t$-interval $[-0.0063, 0.0061]$, ridge lower in 7 of 15 seasons. Ridge minus JS-G
   $-0.067$ $[-0.075, -0.058]$ (ridge lower in 15 of 15); ridge minus EB(MM)-G $-0.043$ $[-0.056, -0.031]$ (14 of 15).
   Ridge per season: 0.183 (2005) to 0.431 (2013). A linear model on the same history and features ties the boosted
   model, so the trees add nothing measurable over supervision on earlier seasons, and JS-G loses to either.
3. **Monte Carlo unweighted risk of JS-G against the MLE.** In each of the 24 seasons, at the realised $N_1$ of the
   batters of $S_1$: 1,000 draws of $\theta_i$ from the two-group prior $N(\hat\mu_g, \hat\tau^2_g)$ fitted by EB(MM)
   within each pitcher group, then $X_1$ from binomial hits through the transformation (and, as a second model, from
   $N(\theta_i, 1/(4N_{1i}))$), loss $\sum_i (\delta_i - \theta_i)^2$ over $S_1$. Risk of JS-G over risk of the MLE:
   0.197 to 0.427 across seasons (normal noise: 0.198 to 0.428); in every season the gain over the MLE is at least
   255 Monte Carlo standard errors, and JS-G's loss tops the MLE's in none of the 24,000 draws. Pooled James-Stein:
   0.416 to 0.618 (0.419 to 0.620), none of the draws lost. The JS-G range matches the in-sample SURE ratios (0.192 to
   0.431). This is the risk at the fitted prior; Bock's sufficient condition still fails, so minimaxity of JS-G under
   unweighted loss over every $\theta$ stays unproven.

### Ablations (2005, all 499 validation batters, $\mathrm{TSE}^*$, unless stated)

| # | Explanation | Result |
|---|---|---|
| 0 | Noise | U1 to U3 above: one season cannot separate the grouped rules; 15 to 24 seasons can |
| 1 | The pitcher split | pooled to grouped: mean 0.853 to 0.272, EB(MM) 0.585 to 0.260, EB(ML) 0.888 to 0.280, NPEB 0.509 to 0.305, HB 0.881 to 0.284, James-Stein 0.535 to 0.271; James-Stein toward the two group means in one fit (constant $P_1 - 4$) 0.243; boosted model 0.174, without the pitcher flag and the two features built from it 0.258 |
| 2 | At-bats signal ability | Fay-Herriot on (1, pitcher, $\log N_1$) 0.213; James-Stein toward the same regression (constant $P_1 - 5$) 0.203; boosted model without features 1 and 5 to 7, 0.194; over 2005 to 2019, Fay-Herriot minus JS-G $-0.015$ $[-0.042, 0.013]$, a tie |
| 3 | A two-group mixture prior | NPEB with $h$ = 0.20, 0.25, 0.30: 0.543, 0.509, 0.500 pooled and 0.333, 0.305, 0.299 grouped; Kiefer-Wolfowitz NPMLE 0.687 pooled (its mass sits at 0.546 with small atoms near 0.26 and 0.47, so the pitchers' mode near 0.40 is missed; 10,000 EM steps) and 0.302 grouped; EB(MM) 0.585 and 0.260 |
| 4 | The transformation | raw averages with plug-in binomial variances: James-Stein 0.578 and EB(MM) 0.670 on $\mathrm{TSE}^*_R$ (arcsine versions 0.540 and 0.599); James-Stein with $c$ = 0, 1/4, 3/8: 0.477, 0.535, 0.562 ($\mathrm{TSE}^*$) and 0.484, 0.540, 0.566 ($\mathrm{TSE}^*_R$); EB(MM): 0.527, 0.585, 0.610 |
| 5 | The split | first month (421 and 409 batters): James-Stein 0.218, NPEB 0.169, JS-G 0.107, Fay-Herriot 0.088; five months, nonpitchers: C4; All-Star split (579 and 495): mean 0.819, EB(MM) 0.597, NPEB 0.565, James-Stein 0.589, group mean 0.302, JS-G 0.351, Fay-Herriot 0.280 |
| 6 | Selection on second-half playing time | $N_2 \ge 30$ (442 batters): James-Stein 0.447, NPEB 0.446, JS-G 0.313, Fay-Herriot 0.329; $N_2 \ge 60$ (371): James-Stein 0.218, NPEB 0.238, JS-G 0.176, EB(ML)-G 0.159, Fay-Herriot 0.235; the 21 excluded batters with 2 to 10 second-half at-bats, batting-average scale with the unbiased correction: James-Stein 1.315, NPEB 1.234, JS-G 0.661, Fay-Herriot 0.210 |
| 7 | Loss weighting | $\mathrm{TWSE}^*$ (C2, C3): James-Stein 0.502 is the best pooled rule; grouped: JS-G 0.435, HB-G 0.436, EB(ML)-G 0.437; Fay-Herriot 0.403; boosted model 0.345 |
| 8 | History | boosted model with the previous season's at-bats, hits and $X$: 0.164; trained on 3 seasons: 0.202 (9 seasons: 0.174); EB(MM)-G with $(\mu, \tau^2)$ averaged over its 1996 to 2004 fits: 0.246 (2005 fit: 0.260) |
| 9 | Trees against supervision | ridge on the 13 features plus $1/N_1$ and $X_1/N_1$ ($\alpha = 6.16$ chosen by leave-one-season-out, score 0.251): 0.183; boosted model cross-fitted within 2005 over 10 folds: 0.494 |
| 10 | EB(MM) iteration | converged against one-step: all batters 0.585 and 0.593; nonpitchers 0.357 and 0.355; pitchers 0.129 and 0.129; Table 4 0.241 and 0.241; Table 5 0.880 and 0.898 |

Reading, as set in the plan: the boosted model keeps most of its edge without the at-bats features (0.194) and loses
much of it without the pitcher flag (0.258), and the ridge regression trained on the same history nearly matches it
(0.183) while the boosted model trained within 2005 falls to 0.494. The lesson is the grouping plus the history: a
supervised rule fitted on 4,455 earlier batter-halves estimates the shrinkage function better than any rule fitted on
one season's 567 first halves.

## Reproduction

Status: partly-reproduced (2026-12-17). The plan below ran as written apart from the choices listed under "Limits and
open checks". Code in `src/james_stein_batting_averages/`: `fetch`, `data` (cleaning, the derived tables and the
splits), `transform`, `estimators`, `arms` (every closed-form arm on one split), `metrics`, `gbm` (boosted model and
ridge), `uncertainty` (U1, U2, half-sampling), `checks` (Section 7 tests, Bock's condition, SURE, interval coverage),
`efron_morris` and `run`.

### Commands run

Hardware and software: AMD Ryzen 7 7700 (8 cores, 8 logical processors), 31 GB of RAM visible to Windows, Windows 11
Pro 10.0.26200, CPU only; Python 3.12.4, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0 (pinned in
`uv.lock`; `results/metrics.json`, key `environment`).

| Command (from this folder) | Wall time | Result |
|---|---|---|
| `uv sync` | under 1 s (warm uv cache) | environment from `uv.lock` |
| `uv run python -m james_stein_batting_averages.fetch` | 7.4 s (files present: CRC and sha256 checks, derived tables) | both zips and both derived tables match their hashes |
| range download of `allplayers.zip` into a temporary folder (the `fetch.download` path) | 4.6 s | 2,857,968 bytes, sha256 equal to the front matter |
| `uv run pytest` | 33 s | 16 passed, 3 expected failures (Tests) |
| `flock "$TEMP/elegant-ml-cpu.lock" uv run python -m james_stein_batting_averages.run --part all --jobs 6` | 2 min 11 s (after the lock) | every part; `results/` |
| `uv run python -m james_stein_batting_averages.run --part judge_checks` | 37 s (loaded machine, upper bound) | Checks after the verified pass; `results/metrics.json`, key `judge_checks` |
| fresh copy in the system temp folder, empty uv cache, no `data/`: `uv sync`, `fetch`, `run --part all --jobs 6` | 89.8 s, 261 s, 652 s; 16 min 43 s in all (loaded machine, upper bound) | every value equal to `results/` (Checks after the verified pass) |

Per part (`results/metrics.json`, key `timing_s`): base 119 s (the boosted model's 360 leave-one-season-out fits
28 s, U1 45 s, half-sampling 21 s, U2 25 s), seasons 6 s, the ten ablations 3 s together; `--part judge_checks`,
added after the verified pass, 12 s. `--part base`, `--part seasons`, `--part ablation3` (and so on),
`--part ablations` or `--part judge_checks` run one piece; the boosted model's search is
cached in `data/cache/`, and `--smoke` runs a short version into `data/smoke/` (4 min with 3 processes while the
machine was busy).

### Data

Brown's supplement (doi:10.1214/07-AOAS138SUPP) resolves to
`https://projecteuclid.org/journals/supplementalcontent/10.1214/07-AOAS138/supzip_1.zip`, which answers scripted
requests with a 1,166-byte Incapsula bot-check page (checked 2026-12-16). The data are rebuilt from Retrosheet, whose
notice allows any use provided this statement appears prominently:

> The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may
> contact Retrosheet at "www.retrosheet.org".

| File | URL | Bytes | sha256 (downloaded 2026-12-16) | Licence | Role |
|---|---|---|---|---|---|
| `batting.zip` (`batting.csv`, 696,970,500 bytes) | https://retrosheet.org/downloads/batting.zip | 67,886,338 | `c503fc782cb79817b4609aa6c9d14fba2a3cb3ef4bec0510f955a893c2b35431` | Retrosheet notice | one row per batter and game, all seasons |
| `allplayers.zip` (`allplayers.csv`, 11,726,988 bytes) | https://retrosheet.org/downloads/allplayers.zip | 2,857,968 | `623863b59089eb66d41f165fc8eaf8730512e58dc10904a9248d85d06c4dfa71` | Retrosheet notice | games by position per batter, team and season (pitcher flag) |
| `2005csvs.zip` (optional) | https://www.retrosheet.org/downloads/2005/2005csvs.zip | 9,993,514 | `37008aaf6a7ede712b8bbf80e146583b671094e3c4334c2ac52cba29c4882b1f` | Retrosheet notice | the 2005 files alone (`2005batting.csv`, `2005allplayers.csv`); enough for C1 to C4 and C6 |
| `Brown_batting_data.txt` (optional) | https://raw.githubusercontent.com/MaZhuang/grouplinear/ac21179b2bc6e797d76b5d8d6a11dab685f5fe24/Brown_batting_data.txt | 44,671 | `74d3fe43d342d30e04a60927fa88b1dae9e67e84631ae51790bc4db653d35a89` | none stated; a copy of Brown's supplement in the code repository of Weinstein et al. (2018) | read only by the identity test, which is skipped when the file is absent; `fetch.py` leaves it out (placed in `data/` by hand) |

- **Download**: Retrosheet served about 21.6 KB/s per connection on 2026-12-16 and answers HTTP range requests
  (status 206). `fetch.py` downloads each Retrosheet file in 4 parallel ranges with retries, checks the zip CRCs
  (`zipfile.ZipFile.testzip`) and the sha256, and refuses a mismatch.
- **Republication**: Retrosheet republishes its files (both zips: Last-Modified 2026-12-11; members dated
  2026-12-09). On a zip hash mismatch, `fetch.py` stops and prints both hashes; the hash of the derived table (step 6
  below) then shows whether the case's inputs changed.
- **Efron and Morris data**: the 18 rows of their Table 1 (hits in the first 45 at-bats: 18, 17, 16, 15, 14, 14, 13,
  12, 11, 11, 10, 10, 10, 10, 10, 9, 8, 7; remainder averages and at-bats, columns 2 and 3) are transcribed as
  constants in `efron_morris.py` with the page reference; remainder hits are the rounded products of average and
  at-bats. The copy in the Stan example models (`efron-morris-75-data.tsv`) carries a wrong row 12: Billy Williams of
  the Cubs (591 remaining at-bats, 0.330), where the paper lists Williams of the White Sox (270 at-bats, 0.256).

**Cleaning** (in code; every drop logged with counts):

1. `batting.csv`: keep `gametype == "regular"` and `stattype == "value"`; season = `date // 10000`; keep the seasons
   1996 to 2019. Dropped seasons: 1994 (ended 11 August) and 1995 (began 25 April), shortened by the strike; 2020
   (began 23 July: no first half); 2021 (no 2020 season before it); 2022 to 2025 (universal designated hitter: no
   pitcher in $S_1$, Screen). The gametype `playoff` (tiebreaker games, 262 batter-game rows in 1996 to 2019) is
   dropped and logged.
2. Halves: games dated up to 30 June form the first half, later games the second. Month bins: through 30 April
   (March openers included), May, June, July, August, September with October.
3. Sum `b_ab` (at-bats) and `b_h` (hits) per season, batter `id` and month bin.
4. Pitcher flag per season and batter, from `allplayers.csv`: sum `g_p` and each of `g_c`, `g_1b`, `g_2b`, `g_3b`,
   `g_ss`, `g_lf`, `g_cf`, `g_rf`, `g_dh` over the batter's team rows; pitcher when `g_p` exceeds every other sum.
5. Sets: $S_1$ = first-half at-bats $\ge 11$; $V = S_1 \cap \{$second-half at-bats $\ge 11\}$; the same within each
   group for Table 3. Table 4: $N_1$ = the April bin, $N_2$ = May to October. Table 5: $N_1$ = April to August,
   $N_2$ = September with October, nonpitchers with $N_1 \ge 26$ ("$N_{1i} > 25$", p. 30).
6. Write `data/derived/monthly_1996_2019.csv` (columns `season,id,pitcher,AB4,AB5,AB6,AB7,AB8,AB9,H4,H5,H6,H7,H8,H9`,
   sorted by season and id, Unix newlines, no index); print its sha256 on the first run and store it in `results/`.

### Screen

Run on 2026-12-16 with a throwaway script. The statistics below are counts, means, sums and the binomial-model check
that Brown reports in §7, all computed before any model fit.

- **Brown's file (mirror)**: 929 batters, 16 columns (first and last name, pitcher flag, season at-bats, at-bats and
  hits for months 4, 5, 6, 7, 8 and 9 to 10); no missing value; season at-bats equal the monthly sum in every row; no
  hits above at-bats; 628 nonpitchers and 301 pitchers; two repeated names (Alex Gonzalez, Luis Gonzalez), two
  batters each.
- **It reproduces every data statistic the paper prints**: $P_1 = 567$ and $|V| = 499$; nonpitchers 486 and 435;
  pitchers 81 and 64; Table 1 means 0.255 and 0.252 (nonpitchers), 0.153 and 0.145 (pitchers), 0.240 and 0.237
  (all); Table 6 sums 1.800, 1.766, 3.255 (all), 1.154, 1.189, 1.569 (nonpitchers), 0.646, 0.577, 0.672 (pitchers);
  $\bar X_1 = 0.509$ (Fig. 5); pitchers $\bar X_1 = 0.396$ and $\bar N_1 = 25.1$, nonpitchers 0.528 and 157.9 (paper
  157.8); $R^2$ of $X_1$ on $N_1$: 0.247 for all (paper 0.247), 0.189 for nonpitchers (paper 0.18 and 0.19), 0.0006
  for pitchers (paper 0.0001).
- **Inclusion rule**: p. 14 prints $S_j = \{i : H_{ji} \ge 11\}$; the at-bats rule gives 567 batters and the hits rule
  402, so the paper's counts and its text ("more than 10 first stage at-bats", p. 3) fix the at-bats rule.
- **Sizes**: first-half at-bats in $S_1$: minimum 11, 10th percentile 22, quartiles 38 and 232, median 128, 90th
  percentile 279, maximum 338; pitchers 11 to 44 (paper: "from 11 to 44", p. 27). Second-half at-bats in $V$: 11 to
  362, median 154. 68 batters of $S_1$ miss $V$, 17 of them pitchers.
- **Binomial check (§7)**: 496 batters with at least 12 at-bats in both halves (paper 496); their $Z_i$ have mean
  0.090 and standard deviation 0.997; Kolmogorov-Smirnov $p = 0.044$ with scipy's default (paper 0.046). Monthly test:
  516 batters with at least two months of 12 or more at-bats, 38 of them pitchers (paper 514 and 36).
- **Other splits**: first month: 421 batters in $S_1$ (23 pitchers), 409 in $V$. Five months: 102 pitchers and 532
  nonpitchers in $S_1$, 39 and 409 in $V$ (paper: the same four counts, p. 30); with $N_1 \ge 26$, 498 nonpitchers and
  401 in $V$. All-Star break split (games through 10 July against games from 14 July): 579 and 495.
- **Retrosheet rebuild of 2005**: 935 batters with at least one at-bat (Brown: 929); totals 166,335 at-bats and
  43,991 hits (Brown's file: 166,300 and 43,986). 823 batters match by unique name; 822 of them are equal in all
  twelve monthly cells, and Sal Fasano differs by one July at-bat (52 against 51). The other names differ in spelling
  (legal first names such as Christopher or Bradley); of Brown's 929 rows, 928 have their twelve-cell vector in the
  rebuild. The rebuild's extra batters (Paul Maholm, Scott McClain) have no first-half at-bats. The pitcher rule agrees
  with Brown's flag for all 823 matched batters.
- **The rebuild reproduces the paper's statistics**: $S_1$ 567, $V$ 499, nonpitchers 486 and 435, pitchers 81 and 64;
  Table 1 and Table 6 to the third decimal ($\mathrm{SSE}(X_2) = 3.256$ against 3.255, from Fasano's at-bat). The
  targets stay comparable within about $10^{-4}$ in $\mathrm{TSE}^*$.
- **Seasons** (master file, regular season): 1996 to 2019 hold 1,655,270 batter-game rows, all with
  `stattype == "value"`, no missing at-bats or hits, no hits above at-bats, no tie in the pitcher rule. Per season:
  $S_1$ from 538 (1997) to 588 (2018), $V$ from 482 (1996) to 515 (2004), pitchers in $S_1$ from 73 to 87 and in $V$
  from 54 to 68; at-bats from 155,438 (1997) to 167,683 (2007); share of at-bats in the first half 0.472 to 0.515.
  The master file gives the same 2005 counts as the per-season file. 2020 has no first half; 2022 to 2025 have no
  pitcher in $S_1$.
- **Efron and Morris transcription**: $\sqrt{45}\,\arcsin(2y - 1)$ with $y$ = hits / 45 gives their Table 1 column 4
  for all 18 batters to two decimals.
- **Download**: 21.6 KB/s per connection; `batting.zip` took 233 s with 16 range connections, `allplayers.zip` 21 s
  with 8; all zip CRCs pass. Reading the 697 MB `batting.csv` in chunks of 2 million rows (7 columns) took 12 s.

### Protocol

**Main comparison (2005).**

1. Build $S_1$, $V$ and the groups from the derived table.
2. Fit every pooled rule on the first-half data of $S_1$ (naive, overall mean, weighted mean, EB(MM) converged,
   EB(ML), HB, NPEB with $h = 0.25$, James-Stein), every grouped rule within pitchers ($P = 81$, NPEB $h = 0.30$) and
   nonpitchers ($P = 486$), and the Fay-Herriot rule of ablation 2 (a C8 candidate). Score on $V$: $\mathrm{TSE}^*$,
   $\mathrm{TSE}^*_R$, $\mathrm{TWSE}^*$; per group for Table 3, and over all 499 batters for the grouped rules (C3
   derived row, C8).
3. Boosted model. Features of batter $i$ in season $s$, all known on 30 June: (1) $N_{1i}$; (2) $X_{1i}$; (3)
   $R_{1i} = H_{1i}/N_{1i}$; (4) pitcher flag; (5 to 7) at-bats in the April, May and June bins; (8 to 10) $X$ per bin
   (missing when the bin has no at-bat); (11) the season's mean of $X_1$ over $S_1$; (12) the season's mean of $X_1$
   over the batter's group in $S_1$; (13) $X_{1i}$ minus feature 12. Target $X_{2i}$; rows: the $V$ batters of the
   training seasons (4,455 for 1996 to 2004). Search space: `learning_rate` log-uniform on [0.01, 0.3];
   `max_iter` in {100, 200, 400, 800}; `max_leaf_nodes` in {4, 8, 16, 31}; `min_samples_leaf` in {20, 50, 100, 200};
   `l2_regularization` log-uniform on [0.001, 10]; `max_features` in {0.5, 0.8, 1.0}; `early_stopping=False` (the
   default 'auto' turns it on above 10,000 rows; set explicitly so that no fit depends on its row count). 40
   configurations (seed 0), each scored by the mean of per-season $\mathrm{TSE}^*$ over the nine leave-one-season-out
   folds; refit the best on all nine seasons with seeds 0 to 4 and average the predictions; report the seed spread.
4. Uncertainty U1 and U2 for 2005.

**Across seasons (C7, C8).** Repeat steps 1 and 2 for every season 1996 to 2019. Before any test season is scored, fix
the C8 baseline $B$: the candidate with the lowest mean $\mathrm{TSE}^*$ over 1996 to 2004 (the boosted model enters
with its leave-one-season-out score from step 3). For each test season $s$ from 2005 to 2019 the boosted model is
refit on the nine previous seasons, $s - 9$ to $s - 1$ (about 4,300 to 4,650 rows), with the hyperparameters chosen
in step 3 (5 seeds). Uncertainty U3.

**Proxy and diagnostic outputs.** Raw $\mathrm{SSPE}$; the count of batters each rule predicts closer than the naive
rule; per-season estimates of $\hat\mu_1$, $\hat B$, $\tilde\mu$, $\tilde\tau^2$.

**Checks for the verified scorecard** (set now, run with the main comparison):

- **PARAMS**: U1 90 % intervals of the four JS-G quantities (the scored form), with $\hat\mu_1$ and $\hat B$ (pooled)
  reported beside; stable when, in each group $g$, the interval of $\hat B_g$ is narrower than 0.10 and that of
  $\hat\mu_g$ narrower than 0.02 rad (about 0.017 in batting average); the spread across seasons reported beside.
- **THEORY**: the §7 two-halves test (KS and Benjamini-Hochberg at $q^* = 0.05$) and the monthly test in every
  season; the sufficient condition $P_1 - 3 \le 2\big(\sum_{S_1}\sigma^2_{1i}/\max_{S_1}\sigma^2_{1i} - 2\big)$
  (Stein's identity; Bock 1975), evaluated on each season's $N_{1i}$; on the 2005 at-bats it gives 564 against 216
  (computed from $N_{1i}$ alone, before any fit), so Brown's statement stays unverified and THEORY 2 needs another
  check of unweighted risk, such as SURE of James-Stein against the MLE in every season. Within the JS-G groups the
  same condition gives 78 against 75 (pitchers) and 483 against 137 (nonpitchers) in 2005. The check used here:
  Stein's unbiased risk estimate under the unweighted loss,
  $\mathrm{SURE}[\delta] = \sum_{S_1}\big[\sigma^2_{1i} + (\delta_i - X_{1i})^2 + 2\sigma^2_{1i}(\partial\delta_i/\partial X_{1i} - 1)\big]$,
  with the derivatives of $\hat\mu$ and $\hat B$ included, against the MLE's risk $\sum_{S_1}\sigma^2_{1i}$, for JS-G
  and for pooled James-Stein. Score 2 when the binomial checks show no BH discovery at $q^* = 0.05$ in at least 90 %
  of the seasons and SURE lies below the MLE's risk for both forms in every one of the 24 seasons.
- **UNC**: 80 % and 90 % predictive intervals for $X_{2i}$:
  $\delta_i \pm z\sqrt{v_i + 1/(4N_{2i})}$ with $v_i = \tilde\tau^2\sigma^2_{1i}/(\tilde\tau^2 + \sigma^2_{1i})$ for
  EB(MM) and $v_i = (1 - \hat B)\,\sigma^2_{1i}$ for James-Stein (pooled and grouped); for the boosted model, split
  conformal intervals from a fit on seasons $s - 9$ to $s - 2$, calibrated on the absolute residuals of season $s - 1$
  held out of that fit (the point predictions scored in C8 keep the full $s - 9$ to $s - 1$ fit). Coverage on $V$ in
  2005 and in each season 2005 to 2019. Score 2 when the 2005 coverage of JS-G (the scored form) lies inside the
  binomial 95 % band around the nominal level (about $\pm 0.026$ at 90 % and $\pm 0.035$ at 80 % for 499 batters) and
  its mean coverage over seasons lies within $\pm 0.02$ of nominal.
- **COST**: one command from a clean clone, wall time and hardware logged.

### Ablations: one per explanation of why shrinkage wins or loses

| # | Explanation | Arm |
|---|---|---|
| 0 | Noise: one season, one split | U1, U2 and U3 themselves; they decide whether there is an effect to explain |
| 1 | The pitcher split carries the all-batters gain (Brown's answer A3, p. 7; the C3 derived row) | every rule pooled and grouped; James-Stein toward the two group means in one fit (constant $P_1 - 4$); the boosted model without the pitcher flag |
| 2 | At-bats signal ability (remark 3b, Fig. 4) | Fay-Herriot shrinkage toward a regression on (1, pitcher, $\log N_{1i}$), and James-Stein toward the same regression (constant $P_1 - 5$); the boosted model without features 1 and 5 to 7; the published rules with at-bats (weighted GMLE 0.301, group-linear 0.288 and 0.302) as fixed references |
| 3 | The ability distribution is a two-group mixture (remark 3a, Fig. 3) | NPEB with $h \in \{0.20, 0.25, 0.30\}$; the Kiefer-Wolfowitz NPMLE of the prior on a 300-point grid on $[\min X_1, \max X_1]$, EM from uniform weights until the log-likelihood gains less than $10^{-10}$ per step or 10,000 steps, posterior means; both against EB(MM) |
| 4 | The arcsine transformation does the work | James-Stein and EB(MM) on raw averages with plug-in binomial variances $\bar R(1 - \bar R)/N_{1i}$, scored by $\mathrm{TSE}^*_R$; transforms with $c = 0$ and $c = 3/8$ (§2) |
| 5 | The split | first month (Table 4), five months (Table 5), the All-Star break split (Brown checked that it leaves the conclusions unchanged, p. 5) |
| 6 | Selection of the validation set on second-half playing time | thresholds $N_2 \ge 11$, $\ge 30$, $\ge 60$; the excluded batters enter on the batting-average scale with the unbiased correction $R_{2i}(1 - R_{2i})/(N_{2i} - 1)$ for $N_{2i} \ge 2$ |
| 7 | Loss weighting (eq. 4.17 is built for the weighted loss) | the $\mathrm{TWSE}^*$ columns of Tables 2 and 3 |
| 8 | History: the boosted model learns from earlier seasons | boosted model with the previous season's at-bats, hits and $X$ (by Retrosheet id; missing for newcomers); EB(MM)-G with $(\mu, \tau^2)$ per group pooled from the training seasons; boosted model trained on 3 seasons against 9 |
| 9 | Trees against supervision | ridge regression on the same 13 features plus $1/N_{1i}$ and $X_{1i}/N_{1i}$ (penalty from 20 values, same folds); the boosted model cross-fitted within 2005 over 10 folds of batters, which uses other batters' 2005 second-half results (information unavailable on 30 June; flagged) |
| 10 | EB(MM) iteration (p. 17) | one-step against converged |

The pooled-versus-grouped contrast (ablation 1) is expected to dominate: Tables 3 and 6 put every grouped rule between
0.29 and 0.32 on all batters against 0.51 to 0.90 for the pooled rules. If JS-G ties the boosted model while the
boosted model without the pitcher flag loses, the lesson is the grouping; if the boosted model beats JS-G and loses
its edge without the at-bats features, the lesson is the at-bats covariate (ablation 2), which the covariate-aware
shrinkage rules capture with a few more parameters.

### Tests (pytest, before the full run; 16 passed and 3 expected failures in 33 s)

Outcomes: every planned test passes except three assertions, kept as strict expected failures because they record a
measured property of the transformation. The arcsine variable's variance exceeds $1/(4N)$ by a few percent at low $p$
and small $N$, so $\widehat{\mathrm{TSE}}$ sits above the squared estimation error by 0.030 for the overall mean and
0.022 for James-Stein (4.7 and 4.1 Monte Carlo SE; the naive rule's gap, 0.012, is within 2 SE), and the moment
estimate of $\tau^2$ averages 0.001146 against 0.0011 (3.6 SE); EB(ML) recovers both parameters and EB(MM) recovers
$\mu$. A sanity test bounds the three gaps below 0.05, against $\widehat{\mathrm{TSE}}$ values of 0.9 to 1.8. The
identity test passes with a changed join threshold (Limits). Added: SURE of James-Stein and of JS-G is unbiased for
the unweighted loss (2,000 draws each, within 3 SE), and HB matches direct quadrature over $\gamma$ to $10^{-6}$.

- **Transformation** (exact sums over the binomial distribution): for $c = 1/4$,
  $|\sin^2 E[X] - p| \le 0.0025$ for $N \ge 11$ and $0.10 \le p \le 0.35$, and $4N\,\mathrm{Var}(X) \in [0.95, 1.05]$
  for $N \ge 12$ and $0.15 \le p \le 0.35$; for $c = 0$ the bias exceeds 0.015 in absolute value at $N = 11$,
  $p = 0.25$. Expected values (exact sums over $N \le 600$, rechecked after the plan review): largest bias 0.0020 for
  $c = 1/4$, variance ratios 0.998 to 1.036 (maximum at $N = 21$, $p = 0.15$), bias $-0.0175$ for $c = 0$.
- **$\widehat{\mathrm{TSE}}$ is unbiased** for the squared estimation error. Simulator (known truth): the real 2005
  $N_{1i}$ and $N_{2i}$ of $S_1$; $\theta_i \sim \mathcal{N}(0.53, 0.0011)$ for nonpitchers (Brown's $\tau^2$) and
  $\mathcal{N}(0.40, 0.0040)$ for pitchers (set by hand, wider as Brown reports); $H_{ji} \sim
  \mathrm{Bin}(N_{ji}, \sin^2\theta_i)$. Over 2,000 draws, the mean of
  $\widehat{\mathrm{TSE}}[\delta] - \sum_V (\delta_i - \theta_i)^2$ lies within 3 Monte Carlo standard errors of 0 for
  the naive rule, the overall mean and James-Stein.
- **James-Stein risk**: with $X \sim \mathcal{N}(\theta, I_{18})$, the non-truncated rule toward the mean has risk 3 at
  $\theta = c\mathbf{1}$ (within 5 % over 20,000 draws); at Efron and Morris's $\theta_i$ (Table 1, column 5) its risk
  is below 18 by more than 3 Monte Carlo standard errors.
- **EB(MM) and EB(ML)** recover $\mu = 0.53$ and $\tau^2 = 0.0011$ from the simulator (nonpitchers only, real $N_{1i}$)
  within 3 Monte Carlo standard errors over 1,000 draws; their solutions satisfy eqs. 4.6 and 4.8 to $10^{-10}$.
- **NPEB**: equal variances and a two-point prior; its total squared error is within 10 % of the oracle Bayes risk
  (computed with the true prior) at $P = 5000$, and closer at $P = 5000$ than at $P = 500$.
- **HB**: the $\omega$ grid with $M$ and with $2M$ cells, at the converged $M$, gives every $\delta_i$ within $10^{-6}$.
- **Boosted pipeline**: ten seasons from the simulator; trained on nine, scored on the tenth, its $\mathrm{TSE}^*$ lies
  below the overall mean's and within 0.10 of the oracle posterior mean's. The simulator comes from the
  normal-mixture family that favours the empirical Bayes rules, so this test checks the code alone; every method
  comparison runs on the real seasons.
- **Reshuffles** keep each batter's season hits and at-bats, and the mean of $H^*_{1i}$ over draws matches
  $N_{1i}(H_{1i} + H_{2i})/(N_{1i} + N_{2i})$.
- **Data identity** (skipped when the mirror is absent): the 2005 derived table equals Brown's file for at least 822
  batters on the unique-name join; the counts 567, 499, 486, 435, 81, 64; Table 1 and Table 6 to the third decimal
  ($\pm 0.002$).
- **Efron and Morris transcription**: column 4 of their Table 1 reproduced within 0.005.

### Project and commands

A uv project in this folder (Python 3.12), package `james_stein_batting_averages`. Dependencies (latest on PyPI,
checked 2026-12-16): numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0; dev: pytest 9.2.0. Modules:
`fetch` (download, CRC and sha256 checks), `data` (cleaning and the derived table), `transform`, `estimators` (naive,
means, James-Stein and its grouped and regression forms, EB(MM), EB(ML), HB, NPEB, NPMLE, Fay-Herriot), `metrics`
($\mathrm{TSE}^*$, $\mathrm{TSE}^*_R$, $\mathrm{TWSE}^*$), `gbm`, `uncertainty` (U1, U2, U3), `efron_morris`, `run`.

```bash
uv sync
uv run python -m james_stein_batting_averages.fetch   # downloads data/, checks CRCs and sha256
uv run python -m james_stein_batting_averages.run     # all claims and ablations, writes results/ (--part, --jobs)
uv run pytest
```

### Compute budget

CPU only. Planned: about 50 minutes for the run. Measured: 2 min 11 s for every part with 6 processes, the fetch checks
and derived tables 7 s, the test suite 33 s. The download speed varies: 21.6 KB/s per connection on 2026-12-16
(`batting.zip` 233 s with 16 connections), 2.9 MB in 4.6 s on 2026-12-17.

### Risks

- **NPEB definition**: eq. 4.13 is hard to read in the published layout. The plan implements it as follows: batter $k$
  enters the sum for $i$ when $\sigma^2_{1k} < (1 + h)\,\sigma^2_{1i}$, with kernel variance
  $v_{ik} = (1 + h)\max(\sigma^2_{1k}, \sigma^2_{1i}) - \sigma^2_{1k}$ and the derivative taken analytically. The
  $\pm 0.030$ tolerance and ablation 3 cover the remaining room.
- **Two published James-Stein values** (0.525 and 0.535) on the same data; the C1 tolerance covers both, and the run
  records which one it meets.
- **Source anomalies**: the inclusion rule printed with $H$ (resolved in the Screen); the naive pitchers' $\mathrm{TWSE}^*$
  printed 0.982 where the definition gives 1; Fig. 6 prints $\bar X_1 = 0.544$ for nonpitchers against 0.528 in remark
  3b (the screen gives 0.528); small count differences in §7 (516 against 514).
- **Bootstrap duplicates** enter NPEB's kernel sum as near neighbours and can shift its interval; a half-sampling run
  without replacement (283 of 567) checks it.
- **Republished data**: Retrosheet corrections could move a few cells (the rebuild already differs from Brown's file by
  one at-bat); the derived-table hash tracks it.
- **The pitcher rule** matches Brown's flag in 2005 only; other seasons rely on the same games-by-position rule.
- **Season-level shifts**: the league's hitting level can move from season to season, which changes what earlier
  seasons teach the boosted model; features 11 and 12 give it each season's first-half level.
- **Seasons share batters**: the C8 $t$-interval treats 15 seasons as independent although abilities persist across
  years; U1 for 2005 is reported beside it.
- **Many arms**: the key claim and C8 are the pre-specified decisions; every other comparison is descriptive.

### Plan changes after independent review (before any run)

The independent plan review listed 13 findings (3 major, 6 minor, 4 nit; no blocker), and the Lead set three
decisions. One line per change; no tolerance changed.

- Finding 1 (major): GOAL from 2 to 1 with the review's evidence text (eq. 4.17 is built for the weighted loss, p. 21);
  claimed score 8/14 to 7/14 in the scorecard and the front matter; the scorecard introduction lists three changes.
- Finding 2 (major): the scorecard names its scored form, JS-G, and its BASE evidence is the review's JS-G text; the
  PARAMS and READ evidence and the PARAMS, THEORY and UNC checks follow the same form (pooled values reported beside).
- Finding 3 (major): the C8 baseline $B$ is fixed on 1996 to 2004 among seven candidates (group mean, EB(MM)-G,
  EB(ML)-G, HB-G, NPEB-G, Fay-Herriot, boosted model), every candidate's difference is reported, and the Fay-Herriot
  rule is fitted in every season (Protocol step 2).
- Finding 4 (minor): the THEORY check names Bock's sufficient condition and records that it fails on the 2005 at-bats
  (564 against 216; within the groups 78 against 75 and 483 against 137, computed from $N_{1i}$ alone); THEORY 2 now
  requires SURE below the MLE's risk for JS-G and pooled James-Stein in all 24 seasons, the stricter reading of the
  review's "such as SURE of James-Stein against the MLE in every season"; Bock (1975) added to the theory section and
  to source 8.
- Finding 5 (minor): `early_stopping=False` set explicitly; the review's clause "which the later refits exceed" is
  left out, since the nine-season training window (Lead decision below) keeps every fit near 4,500 rows.
- Finding 6 (minor): HB integrates over $\omega = \sigma^2_{\min}/(\gamma + \sigma^2_{\min})$ with the midpoint rule,
  $M$ doubled from 512 until every $\delta_i$ moves by less than $10^{-6}$; the HB test follows.
- Finding 7 (minor): ablation 6 uses $N_2 \ge 11$, 30 and 60 and scores the excluded batters on the batting-average
  scale with the unbiased correction $R_{2i}(1 - R_{2i})/(N_{2i} - 1)$.
- Finding 8 (minor): the weighted mean has its own Baselines row and enters Protocol step 2.
- Finding 9 (minor): the row in the cases index (`cases/README.md`) is applied by the Lead.
- Finding 10 (nit): expected variance ratios 0.998 to 1.036 (rechecked by exact binomial sums over $12 \le N \le 600$);
  the test bounds stay.
- Finding 11 (nit): tiebreaker games (gametype `playoff`) are dropped with a log line.
- Finding 12 (nit): NPEB uses $h = 0.30$ for every group of 200 batters or fewer (pitcher groups hold 73 to 87).
- Finding 13 (nit): the NPMLE grid spans $[\min X_1, \max X_1]$; EM starts from uniform weights and its stopping rule
  is stated.
- Lead decision: the boosted model learns from the nine previous seasons in every test season (the Protocol had all
  seasons since 1996 for 2006 onward), bracketed by the cross-fitted 2005 model of ablation 9, as planned.
- Lead decision: Brown's file, with no stated licence, is read only by the identity test, which is skipped when the
  file is absent; `fetch.py` leaves it out.
- Lead decision: the later papers' rules stay fixed published numbers, as planned.
- Found after the review, fixed by Lead decision: the boosted model's conformal intervals were calibrated on residuals
  of a season inside its own fit; they now come from a fit on $s - 9$ to $s - 2$ calibrated on season $s - 1$ held out.

## Lessons

From the runs (`results/metrics.json`), then the facts derived in the plan:

- Shrinking toward an estimated centre beats the per-unit estimate in every season: James-Stein, NPEB and EB(MM) beat
  the MLE in all 24 seasons, by 0.43 on average for James-Stein. The grand mean alone is a fragile reference: it beats
  the MLE in 14 of 24 seasons only, depending on the season's spread of abilities against the first-half noise.
- The grouping matters more than the rule: splitting by pitcher status gains 0.23 for James-Stein in all 24 seasons,
  while the six grouped rules lie within 0.07 of each other (mean over 2005 to 2019: 0.324 to 0.392).
- Within a homogeneous group, the common shrinkage factor of James-Stein costs about 0.02 against rules whose
  shrinkage grows as at-bats fall (EB(MM)-G, EB(ML)-G, HB-G beat JS-G in 13 to 14 of 15 seasons); its intervals are
  well calibrated (0.785 and 0.886 for nominal 0.80 and 0.90).
- History beats within-season estimation: a regression trained on the nine previous seasons (boosted trees 0.281 on
  average, ridge 0.183 in 2005) beats every rule fitted on the current season, while the same boosted model fitted
  within 2005 scores 0.494. When earlier seasons are available, learn the shrinkage function from them.
- One season's $\mathrm{TSE}^*$ is a noisy judge: single-season 90 % intervals span 0.4 to 0.6, and the same rule
  ranges from 0.06 (1997) to 0.58 (2004) across seasons; differences among close rules need the 24-season view.
- Brown's Table 2 EB(MM) entries match the one-step version of eq. 4.6 to three decimals, and his nonpitcher entries a
  one-step variant with another centre; a reproduction of an iterative estimator should report both the converged and
  the one-step solution.
- When a unit's sampling noise exceeds the spread of true values, the unit's own estimate loses even to the grand
  mean: Brown's Table 6 gives an expected squared prediction error of 3.566 for the MLE against about 3.255 for the
  overall mean (all batters, 2005), and 2.343 against 1.569 for nonpitchers.
- With Brown's $\tau^2 = 0.0011$ for nonpitchers and $\sigma^2 = 1/(4N_1)$, a nonpitcher with the group's mean of 158
  first-half at-bats has $\sigma^2 \approx 0.0016$, so the normal-normal Bayes rule keeps about 41 % of his deviation
  from the group mean. On the batting-average scale ($\sin 2\theta \approx 0.87$ at $\theta = 0.53$) the spread of
  abilities is about 0.029 and the half-season noise about 0.035.
- The data needed for the MLE to catch up with the group mean (Brown §6): about 3.6 months for all batters, 1.5
  seasons for nonpitchers and 3.4 seasons for pitchers.
- The grouping can matter more than the rule: Tables 3 and 6 imply all-batters scores of 0.29 to 0.32 for every rule
  applied within pitcher groups, against 0.51 to 0.90 for the pooled rules of Table 2.
- Problem features that call for this pattern: many parallel units; a count outcome with a known sampling variance per
  unit; small samples per unit against the spread of true rates; a loss summed over units with equal weights; a known
  grouping variable.
- Where the pooled rule falls short: a multimodal population and a unit size linked to the true rate (Fig. 4). The
  shrinkage target then needs the grouping or the covariate; the later published rules that use at-bats or a
  nonparametric prior reach 0.29 to 0.42 on all batters, and shrinkage toward a regression on the group and
  $\log N_1$ reaches 0.20 to 0.21 in 2005 (ablation 2).
- Problem features that call for a history-trained regression on top: the same units or the same population observed
  over many earlier periods, a stable link between the early record and the later outcome, and a judged loss the
  regression can be trained on directly.

## Limits and open checks

- The published targets come from one season and one split; the replication over 1996 to 2019 applies the same rules
  to 23 more seasons.
- The data are a Retrosheet rebuild; one batter differs from Brown's file by one at-bat.
- The boosted model learns from the nine previous seasons, more information than Brown's ground rules allow; the
  cross-fitted 2005 model (ablation 9) and the history-informed EB (ablation 8) bracket the effect.
- The covariate-aware rules of the later literature (SURE, group-linear, GMLEB, binomial mixture) enter as fixed
  published numbers; rerunning them is open.
- The verified scorecard (independent judge, 2026-12-17) reads 9/14 with the verdict "simplification" (Why it is
  elegant > Verified pass). Two of its open checks stay open: residual correlation by team (independence) and
  rescoring coverage with the shrinkage term at 0 and 2× (UNC sensitivity). The Monte Carlo risk covers the fitted
  two-group prior only; unweighted minimaxity of JS-G over all $\theta$ stays unproven.
- The C8 $t$-interval treats the 15 test seasons as independent; abilities and rosters persist across seasons, so it
  may be too narrow. The boosted model wins all 15 seasons and the 2005 bootstrap interval lies below 0 as well.
- $\widehat{\mathrm{TSE}}$ carries a small upward bias from the transformation (Tests): about 0.02 to 0.03 on values
  of 0.9 to 1.8. It enters every rule's numerator and the naive denominator alike.
- Lahman's database holds season totals only, too coarse for in-season splits; its licence stays unchecked here.

### Choices made where the plan left room, and deviations

- **EB(MM)** is the converged solution in every claim, as planned; the one-step version and the post-hoc variant are
  reported in ablation 10 and the Verdict.
- **Identity test**: the unique-name join of the 2005 rebuild with Brown's file matches 821 batters (the screen's join
  matched 823), 820 of them equal in all twelve cells and Sal Fasano one July at-bat apart; the test asserts at least
  821 matched and all but one equal, in place of the plan's 822, and adds the screen's name-free check: 928 of Brown's
  929 twelve-cell rows appear in the rebuild. Brown's file is read by this test alone and is left out of `fetch.py`.
- **The optional `2005csvs.zip`** is unused: the master file covers 2005 with the same counts.
- **Tiebreaker games**: 262 rows of gametype `playoff` dropped and logged, with the postseason and All-Star rows.
- **The boosted model**: random search with `numpy.random.default_rng(0)`; one seed per leave-one-season-out fit; the
  chosen configuration uses all features, so its five seeds coincide. Ablation 1 drops the pitcher flag together with
  features 12 and 13, which are built from it; ablation 2 drops features 1 and 5 to 7.
- **Conformal intervals** of the boosted model: fit on $s - 9$ to $s - 2$, calibrated on season $s - 1$ (Lead decision,
  plan changes).
- **Ridge (ablation 9)**: a bin with no at-bat takes the batter's $X_1$ for features 8 to 10; features standardised;
  20 penalties on a log grid from $10^{-3}$ to $10^3$.
- **Ablation 8**: previous-season features are missing for 1996 (the 1995 season is outside the derived table) and for
  newcomers; the history-informed EB(MM)-G averages the nine per-season $(\tilde\mu, \tilde\tau^2)$ of each group.
- **Ablation 4**: the transform with $c = 3/8$ uses Anscombe's variance $1/(4N_1 + 2)$; $c = 0$ and $c = 1/4$ use
  $1/(4N_1)$. Scores use the standard $X_2$ ($c = 1/4$) for $\mathrm{TSE}^*$.
- **Ablation 6**: the excluded batters are scored with the unbiased correction $R_{2i}(1 - R_{2i})/(N_{2i} - 1)$ and
  normalised by the naive rule on the same 21 batters.
- **NPMLE**: the EM ran into its 10,000-step limit (the log-likelihood still gained more than $10^{-10}$ per step); a
  50,000-step check moved the log-likelihood by 0.02, kept the atoms near 0.26, 0.47 and 0.546 and gave the same
  $\mathrm{TSE}^*$ (0.687).
- **Table 3 and C6 per-group scores** come from the grouped rules scored within each group, which is the same
  computation as fitting each rule on the subgroup alone.

## Sources

1. Brown, In-season prediction of batting averages: a field test of empirical Bayes and Bayes methodologies, Annals of
   Applied Statistics 2(1), 113 to 152, 2008, [arXiv:0803.3697](https://arxiv.org/abs/0803.3697),
   doi:10.1214/07-AOAS138: model and transformation (eqs. 2.1 to 3.6), estimators (eqs. 4.1 to 4.17, bandwidths p. 19),
   Tables 1 to 6, remarks 1 to 3c, the simulation standard deviations (pp. 28 to 29), the §7 binomial checks, the
   ground rules (p. 4).
2. Brown, Supplement: major league batting records for 2005,
   [doi:10.1214/07-AOAS138SUPP](https://doi.org/10.1214/07-AOAS138SUPP): the original data; out of reach of a script
   (bot check, 2026-12-16).
3. Efron, Morris, Data analysis using Stein's estimator and its generalizations, JASA 70, 311 to 319, 1975,
   [doi:10.1080/01621459.1975.10479864](https://doi.org/10.1080/01621459.1975.10479864),
   [PDF copy](https://faculty.ucmerced.edu/jvevea/classes/290_21/readings/week%204/Efron%20and%20Morris.pdf): Table 1,
   eqs. 2.3 and 2.5, the errors 17.56 and 5.01 and the efficiency 3.50 (p. 313).
4. Efron, Morris, Stein's estimation rule and its competitors: an empirical Bayes approach, JASA 68, 117 to 130, 1973,
   [doi:10.1080/01621459.1973.10481350](https://doi.org/10.1080/01621459.1973.10481350): the empirical Bayes reading.
5. James, Stein, Estimation with quadratic loss, Proceedings of the Fourth Berkeley Symposium on Mathematical
   Statistics and Probability, volume 1, 1961: dominance of the MLE for $k \ge 3$.
6. Stein, Confidence sets for the mean of a multivariate normal distribution (with discussion, including Lindley),
   JRSS B 24, 265 to 296, 1962: shrinkage toward the mean, constant $k - 3$.
7. Stein, Estimation of the mean of a multivariate normal distribution, Annals of Statistics 9, 1135 to 1151, 1981,
   [doi:10.1214/aos/1176345632](https://doi.org/10.1214/aos/1176345632): unbiased risk estimation behind the James-Stein
   constant.
8. Brown, Estimation with incompletely specified loss functions, JASA 70, 417 to 427, 1975 (Theorem 3); Berger,
   Statistical Decision Theory and Bayesian Analysis, 2nd ed., Springer 1985 (Theorem 5.20); Lehmann, Casella, Theory
   of Point Estimation, 2nd ed., Springer 1998 (Theorem 5.7): the minimaxity results Brown cites for unequal variances.
   Bock, Minimax estimators of the mean of a multivariate normal distribution, Annals of Statistics 3, 209 to 218,
   1975, [doi:10.1214/aos/1176343009](https://doi.org/10.1214/aos/1176343009): the sufficient condition evaluated in
   the THEORY check.
9. Brown, Greenshtein, Nonparametric empirical Bayes and compound decision approaches to estimation of a
   high-dimensional vector of normal means, Annals of Statistics 37, 1685 to 1704, 2009,
   [doi:10.1214/08-AOS630](https://doi.org/10.1214/08-AOS630): the NPEB rule.
10. Xie, Kou, Brown, SURE estimates for a heteroscedastic hierarchical model, JASA 107, 1465 to 1479, 2012,
    [doi:10.1080/01621459.2012.728154](https://doi.org/10.1080/01621459.2012.728154): Table 2 (§8.1), Brown's values
    for the six of his rules it repeats, and the later shrinkage references.
11. Weinstein, Ma, Brown, Zhang, Group-linear empirical Bayes estimates for a heteroscedastic normal mean, JASA 113,
    698 to 710, 2018, [arXiv:1503.08503](https://arxiv.org/abs/1503.08503): Table 2 (§5), James-Stein recomputed
    (0.535, 0.165, 0.348) and under reshuffles (0.543, 0.239, 0.234), the reshuffle design, group-linear references;
    code repository [MaZhuang/grouplinear](https://github.com/MaZhuang/grouplinear), commit `ac21179`, holding the copy
    of Brown's data used in the identity test.
12. Jiang, Zhang, Empirical Bayes in-season prediction of baseball batting averages, IMS Collections 6, 263 to 273,
    2010, [doi:10.1214/10-IMSCOLL618](https://doi.org/10.1214/10-IMSCOLL618): the GMLEB references (via source 10).
13. Fay, Herriot, Estimates of income for small places: an application of James-Stein procedures to census data, JASA
    74, 269 to 277, 1979, [doi:10.1080/01621459.1979.10482505](https://doi.org/10.1080/01621459.1979.10482505): shrinkage
    toward a regression with unequal variances (ablation 2).
14. Koenker, Mizera, Convex optimization, shape constraints, compound decisions, and empirical Bayes rules, JASA 109,
    674 to 685, 2014, [doi:10.1080/01621459.2013.869224](https://doi.org/10.1080/01621459.2013.869224): the
    Kiefer-Wolfowitz NPMLE (ablation 3).
15. Retrosheet, [CSV downloads](https://www.retrosheet.org/downloads/csvdownloads.html) and
    [notice](https://www.retrosheet.org/notice.txt): the data, the file layout and the licence terms.
16. Gu, Koenker, Empirical Bayesball remixed: empirical Bayes methods for longitudinal data, Journal of Applied
    Econometrics 32, 575 to 599, 2017, [doi:10.1002/jae.2530](https://doi.org/10.1002/jae.2530); data `bball` in the
    [REBayes](https://cran.r-project.org/package=REBayes) package (2002 to 2012 half seasons from ESPN, batters with more
    than three half seasons): a multi-season alternative, left aside because its selection differs from Brown's.
17. scikit-learn, [HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html);
    versions from [PyPI](https://pypi.org): numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, pytest 9.2.0.
18. Stan example models, [efron-morris-75-data.tsv](https://raw.githubusercontent.com/stan-dev/example-models/master/knitr/pool-binary-trials/efron-morris-75-data.tsv):
    the copy with the wrong row 12, left aside.
