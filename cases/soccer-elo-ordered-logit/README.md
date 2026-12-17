---
title: "Elo ratings and an ordered logit fitted on the ranked probability score, against the boosted-tree winner of the 2017 Soccer Prediction Challenge"
slug: soccer-elo-ordered-logit
status: planned
domain: sports forecasting
problem: "home win, draw and away win probabilities for league soccer matches, judged on the mean ranked probability score (RPS)"
sources:
  - https://dtai.cs.kuleuven.be/events/MLSA18/papers/robberechts_mlsa18.pdf (Robberechts and Davis, MLSA 2018)
  - doi:10.1007/s10994-018-5726-0 (Dubitzky et al., the database and the 2017 challenge)
  - doi:10.1007/s10994-018-5704-6 (Hubáček et al., the challenge winner)
  - https://osf.io/kqcye/ (Open International Soccer Database)
  - https://osf.io/ftuva/ (2017 Soccer Prediction Challenge materials)
  - arXiv:2403.07669 (Bunker, Yeung, Fujii, survey chapter)
  - doi:10.54941/ahfe1002524 (Razali et al., CatBoost on pi-ratings)
data:
  name: "Open International Soccer Database v2.0 (four further files are listed under Reproduction, Data)"
  url: https://osf.io/download/239jv/
  licence: CC0 1.0 Universal
  sha256: 57d5d92b3cfdfdffaec8d9b53e6f349907cad580390140d3a246090fe1662eae
score_claimed: 9/14
score_verified: n/a
updated: 2026-12-17
---

# Elo ratings and an ordered logit fitted on the ranked probability score, against the boosted-tree winner of the 2017 Soccer Prediction Challenge

## In one paragraph

The 2017 Soccer Prediction Challenge asked for home win, draw and away win probabilities for 206 future league
matches, given only the scores of 216,743 past matches, and judged them on the mean ranked probability score (RPS).
Robberechts and Davis report that one Elo rating per team plus an ordered logit on the rating difference, five
parameters fitted together by minimising the RPS itself, scores 0.2035 on those matches, below the winner's gradient
boosted trees on pi-ratings, PageRank and hand-made features (0.2063). On 206 matches that gap is 1.1 standard errors, so
the reproduction scores the published test set and adds a rolling test of 45,129 matches that can resolve
differences of 0.001. The screen also found that the database's version 2, the learning set of a later claim of
0.1925 for CatBoost on pi-ratings, holds 145 of the 206 test matches. The lesson to be confirmed: when the data are
a stream of paired results and the judged metric is a proper scoring rule, a small rating filter fitted on that rule
is the baseline every larger model has to beat on a test set long enough to tell them apart.

## The problem

- **Decision or prediction**: for each league match, before kick-off, the probabilities $p = (p_W, p_D, p_L)$ of a
  home win, a draw and an away win, from the results of earlier matches only (league, season, date, teams, goals).
- **Judged metric**: the ranked probability score (Epstein 1969), with the outcomes ordered home win, draw, away win
  and $a$ the indicator vector of the observed outcome:
  $$\mathrm{RPS}(p, a) = \frac{1}{r-1}\sum_{i=1}^{r-1}\Big(\sum_{j=1}^{i}(p_j - a_j)\Big)^2 = \tfrac12\Big[(p_W - a_W)^2 + (p_L - a_L)^2\Big], \qquad r = 3,$$
  averaged over the scored matches, $\mathrm{RPS}_{\mathrm{avg}} = \frac1n \sum_{m=1}^{n}\mathrm{RPS}(p_m, a_m)$
  (Dubitzky et al. 2019, Eq. 1 and 2). It lies in $[0, 1]$, lower is better, and it is dimensionless. The second form
  holds for three outcomes because $p_W + p_D = 1 - p_L$: the RPS is the mean of the Brier scores of the two
  cumulative events "home win" and "home side loses". Accuracy of the arg-max outcome is a proxy reported beside it.
- **Data**: the Open International Soccer Database (ISDB), all real. Version 1.0 is the challenge learning set
  (216,743 matches, 52 leagues in 35 countries, 2000-03-19 to 2017-03-21); version 2.0 is a corrected and extended
  release (218,916 matches to 2017-06-28). The 206 challenge matches, played 2017-03-31 to 2017-04-11 in 26 leagues,
  and their outcomes are a separate file. Nothing is simulated outside the tests.
- **Constraints**: goals are the only match information (no odds, line-ups or shots). The challenge forecasts were
  made once, on 2017-03-30, for matches up to 12 days later, with no rating updates in between; in the learning set a
  test team's last match was a median 14 days (at most 31) before its challenge match. Leagues differ in draw share
  (0.15 to 0.36) and home-win share (0.39 to 0.55).

## The elegant solution

The method of Robberechts and Davis (R&D, Sections 3.1, 3.3 and 6), for league matches, with the details they leave
open fixed below.

**Rating filter.** Each team carries one Elo rating $R$ (rating points), 1500 at its first appearance in the data.
Before a match between home team $h$ and away team $a$ the expected score of the home side and, after it, the update
are
$$E_h = \frac{1}{1 + 10^{-(R_h - R_a)/400}}, \qquad S_h = \mathbb 1\{W\} + \tfrac12\,\mathbb 1\{D\},$$
$$R_h \leftarrow R_h + k\,(S_h - E_h), \qquad R_a \leftarrow R_a - k\,(S_h - E_h), \qquad k = k_0\,\big(1 + \lvert G_h - G_a\rvert\big)^{\gamma},$$
with $G_h, G_a$ the goals scored, $k_0 > 0$ the update size in rating points per unit of surprise and $\gamma \ge 0$
the goal-margin exponent (R&D Eq. 1, after Hvattum and Arntzen 2010). The scale constants $c = 10$ and $d = 400$ are
fixed as in R&D. R&D also weight competitions by importance $w_i$; league matches form one class, so $w = 1$.

**Outcome model.** An ordered logit (McCullagh 1980) on the rating difference before the match,
$\Delta = (R_h - R_a)/100$ (hundreds of rating points), with $\sigma(z) = 1/(1 + e^{-z})$:
$$p_L = \sigma(\theta_1 - \beta\Delta), \qquad p_D = \sigma(\theta_2 - \beta\Delta) - \sigma(\theta_1 - \beta\Delta), \qquad p_W = 1 - \sigma(\theta_2 - \beta\Delta),$$
with slope $\beta > 0$ (log-odds per 100 rating points) and cut points $\theta_1 < \theta_2$. R&D's home-advantage
covariate is constant in league play (every match has a home side), so the cut points absorb it. The home advantage
in rating points is $-100\,(\theta_1 + \theta_2)/(2\beta)$, the rating gap at which $p_W = p_L$; the draw share of two
equal teams is $\sigma(\theta_2) - \sigma(\theta_1)$.

**Estimation on the judged metric.** The five parameters $\vartheta = (k_0, \gamma, \beta, \theta_1, \theta_2)$ are
fitted together by minimising the mean RPS over a tuning window $T$ of past matches,
$$\hat\vartheta = \arg\min_{\vartheta}\ \frac{1}{\lvert T\rvert}\sum_{m \in T}\mathrm{RPS}\big(p_m(\vartheta), a_m\big),$$
with L-BFGS-B (Byrd et al. 1995), as R&D do ("This approach allows us to jointly optimize the parameters for both the
rating systems and regression models", Section 3.3). The ratings entering $p_m$ come from a pass over every match
before $m$, so each evaluation of the objective reruns the filter from the year 2000. All matches on one date are
predicted from the ratings at the end of the previous date; updates are then applied in file order. Starts:
$(k_0, \gamma) \in \{(10, 0.5), (10, 1.5), (20, 0), (20, 1), (40, 0.5), (40, 1.5)\}$ with
$(\beta, \theta_1, \theta_2) = (0.5, -1.0, 0.25)$; bounds $k_0 \in [1, 200]$, $\gamma \in [0, 3]$,
$\beta \in [0.01, 5]$; $\theta_2 = \theta_1 + \exp(\eta)$ with $\theta_1$ and $\eta$ free; the lowest objective wins.

**Theory it rests on.**
- Paired comparisons: Elo's expected score is the Bradley-Terry win probability on a logistic scale (Bradley and
  Terry 1952; Bunker et al. Section 1.4.1.1), and the update moves each rating in proportion to the surprise
  $S - E$, which tracks strengths that drift over time (Aldous 2017). With draws scored one half, Elo is a particular
  instance of an Elo-Davidson algorithm built on Davidson's (1970) draw model, and it "silently assumes games with
  50% of draws" (Szczecinski and Djebbi 2020, abstract). Elo-OL keeps Elo's update for tracking and lets the ordered
  logit carry the draw rate (27 % in ISDB).
- Ordinal outcomes: the ordered logit treats home win, draw and away win as cuts of one latent margin
  (McCullagh 1980).
- Scoring: the RPS is strictly proper and is the discrete counterpart of the continuous ranked probability score
  (Gneiting and Raftery 2007). Minimising the mean score is optimum score estimation in their sense: consistent when
  the model is right, and, when it is wrong, it selects the member of the family that is best on the judged metric.

**Assumptions** (checked by the diagnostics under Protocol):
1. One scalar strength per team; the home advantage and the draw propensity are common to all teams and leagues.
2. Strengths drift slowly with a constant volatility, which a fixed $k$ tracks; the filter's surprises $S - E$ are
   then serially uncorrelated within a team.
3. Proportional odds: one slope $\beta$ serves both cut points.
4. A logistic link in the rating difference.
5. Ratings carry over when a team changes league (promotion, relegation).

**Parameters**: five, each with units: $k_0$ in rating points, $\gamma$ dimensionless, $\beta$ in log-odds per 100
points, $\theta_1, \theta_2$ in log-odds; about $10^5$ tuning matches pin them down.

## Baselines

Every arm predicts a match on date $t$ from matches dated before $t$ only, and every tuned arm is selected on the
judged metric (validation or tuning-window RPS).

| Arm | What it is | Fitted quantities and tuning | Why it is here |
|---|---|---|---|
| League priors | each league's W/D/L shares in its previous season (first season: all earlier matches) | none | the null forecast; Hubáček et al. (Section 3.1) use it as the upper bound on error |
| Pi-OL | pi-ratings (Constantinou and Fenton 2013) with an ordered logit on the expected goal difference $\hat g_D$ | 5 ($\lambda_\pi, \gamma_\pi, \beta, \theta_1, \theta_2$), fitted on RPS exactly as Elo-OL | the same structure with goal-based home and away ratings; Bunker et al. report pi-ratings ahead of Elo |
| GBT-pi | XGBoost multi-class on the 5 pi-rating features of Hubáček et al. Table 2 | random search below | Hubáček et al. Table 5, first row; the family Bunker et al. call best |
| GBT-all (strong baseline) | the challenge winner rebuilt: XGBoost multi-class on the 75 features of Hubáček et al. Table 2 | random search below | the winning entry of the 2017 challenge |
| CatBoost-pi | CatBoost `MultiClass` on the same 5 pi-rating features | random search of the same size | the counter-claim of Razali et al. (0.1925) |
| Fixed references, 206 matches only | Hubáček's submitted forecasts (0.2063), Constantinou's (0.2083), bookmakers' odds (0.2020), global priors (0.2261), league priors over the learning set (0.2255) | taken as published | the challenge table; the two submitted files are rescored from OSF |

**GBT-all features** (Hubáček et al. Table 2; per team unless marked per match; history means matches dated before the
match):
- Historical strength, 12 per team: over the team's matches in the current and two preceding season labels, split by
  venue (H = its home matches, A = its away matches): win share, draw share, mean and SD of goals scored, mean and SD
  of goals conceded.
- Current form, 7 per team: over its last five matches of the current season at any venue, win share, draw share,
  mean and SD of goals scored and conceded (missing when fewer than five); rest days since its previous match.
- Pi-ratings, 2 per team plus 1 per match: the home rating and the away rating of each team, and the match's expected
  goal difference $\hat g_D$.
- PageRank, 1 per team: per league, on the matches of the current and two preceding seasons, the weighted graph with
  $M_{ij} = (3 w_{ij} + d_{ij})/g_{ij}$ (Hubáček et al. Eq. 5: wins and draws of $i$ against $j$ over games played),
  edges pointing to the team that earned the points, damping 0.85 (the paper gives no value), recomputed once per
  league and date.
- Match importance, 10 per team plus 1 per match: $T_i(k) = (\pi_{\mathrm{rank}(k)} - \pi_i)/g_i$, with $\pi$ the
  points in the current table and $g_i$ the number of games team $i$ has played this season (Hubáček et al. Eq. 6;
  missing when 0), for the first five and last five ranks of the current table (3, 1, 0 points; ties by goal
  difference, then goals scored), and the round number (matches played by the home team this season plus one).
- League, 9 per match: over the league's two preceding completed seasons, mean and SD of home goals, mean and SD of
  away goals, home-win share, draw share and SD of goal difference; team count and round count of the last season.

That is $2 \times 32 + 11 = 75$ values; the caption of Table 2 says 66, and the gap is recorded under Limits. Missing
values stay missing (XGBoost routes them).

**Pi-ratings** (Constantinou and Fenton 2013, Section 2): home and away ratings start at 0; for a home team with home
rating $R$ the expected goal difference against an average side is
$\hat g = \operatorname{sign}(R)\,(10^{\lvert R\rvert/3} - 1)$, and the match's $\hat g_D$ is the home team's value at
home minus the away team's value away. With the error $e = \lvert g_D - \hat g_D\rvert$ and
$\psi(e) = 3\log_{10}(1 + e)$, the home team's home rating moves by $\pm\lambda_\pi\psi(e)$ (sign of
$g_D - \hat g_D$), its away rating by $\gamma_\pi$ times that move, and the away team mirrors both with the opposite
sign. Published learning rates: $(\lambda_\pi, \gamma_\pi) = (0.035, 0.7)$ (Constantinou and Fenton, Table B.1) and
$(0.06, 0.5)$ (Hubáček et al. Section 5.1).

**Tuning budget.** Elo-OL and Pi-OL: L-BFGS-B on the tuning-window RPS from the six starting points and within the
bounds given under Estimation on the judged metric, refit before each test year. For Pi-OL, $(\lambda_\pi, \gamma_\pi)$
take the place of $(k_0, \gamma)$, with starts $\{(0.02, 0.5), (0.035, 0.7), (0.06, 0.5), (0.06, 0.9), (0.1, 0.3),
(0.1, 0.7)\}$, bounds $\lambda_\pi \in [0.001, 0.5]$ and $\gamma_\pi \in [0, 1]$, and $\beta$ (log-odds per goal of
$\hat g_D$) starting at 1.0 within the same bounds. GBT arms: one random search of 30 configurations per arm (GBT-all,
GBT-pi, CatBoost-pi), scored on validation RPS, then the chosen configuration refit before each test year. The XGBoost
searches include Hubáček's published configuration as configuration 1, so they cannot end below the source's setting:
- `max_depth` 3 to 8, `min_child_weight` 3 to 8, `subsample` 0.5 to 1.0 by 0.1, `colsample_bytree` 0.20 to 0.50 by
  0.05 (Hubáček's grid, Section 5.1);
- `learning_rate` in {0.02, 0.05, 0.1}, `reg_lambda` in {1, 5, 20};
- pi learning rates in {(0.035, 0.7), (0.06, 0.5), (0.1, 0.3)}; pi history over the current and two preceding seasons
  (Table 2) or over all history;
- `objective` `multi:softprob`, `tree_method` `hist`, early stopping after 100 rounds without a gain in validation
  RPS (custom metric), at most 3,000 rounds, seed 2017.
- Configuration 1: depth 4, `min_child_weight` 5, `subsample` 0.8, `colsample_bytree` 0.25, pi rates (0.06, 0.5) over
  three seasons; the paper leaves the learning rate unstated, set to 0.05.
- CatBoost-pi: 30 configurations of `depth` 4 to 8, `learning_rate` {0.03, 0.06, 0.1}, `l2_leaf_reg` {1, 3, 10}, the
  same pi options, early stopping on validation RPS.

The GBT arms get more tuning effort in wall-clock time than the five-parameter fits. That is deliberate: the claim
under test is that the small model holds its own against a well-tuned large one.

## Why it is elegant

Claimed-pass scorecard, scored by the independent judge (batch C, candidate C1) from the sources alone, re-checked
here against the rubric's anchors and gates. Changes: COST lowered from 2 to 1; the PARAMS count and the BASE noise
estimate made exact; one red flag resolved.

### Scorecard: Elo ratings + ordered logit fitted on RPS  (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 2 | The loss is the judged metric: "We use the L-BFGS-B algorithm [5] with the Ranked Probability Score (RPS) [11] as a loss function to determine the optimal set of parameters" (R&D Section 3.3, p. 6); the challenge ranks entries by mean RPS (Dubitzky et al. Eq. 2) |
| THEORY | 1 | Elo rests on Bradley-Terry paired comparisons (Bunker et al. Section 1.4.1.1) and the outcome model is McCullagh's ordered logit (R&D ref. 35); R&D check none of its assumptions (proportional odds, common home advantage, fixed $k$) on ISDB |
| PARAMS | 1 | Five fitted parameters in league play ($k_0$, $\gamma$, slope, two cut points): $c$ and $d$ are fixed ("We set them respectively to 10 and 400", Section 3.1), $w$ is constant for league matches and the home-advantage covariate is constant; about $10^5$ tuning matches (Section 6: "about half of the training data"). Each has a meaning; the fitted values and their stability are unreported for ISDB |
| READ | 2 | Rating points, a goal-margin exponent, a slope per 100 points and two cut points; the home advantage reads in rating points; an expert can say in advance how $p_W$ moves with the rating gap |
| BASE | 1 | Table 5 of R&D: 0.2035 against 0.2063 for the challenge winner (Hubáček), 0.2054 (Berrar), 0.2083 (Constantinou) and 0.2020 for bookmakers' odds, all on the 206 challenge matches; bookmakers use odds, outside the goals-only inputs, so they serve as a reference. The screen measured the SD of per-match RPS differences between the two best submitted forecasts at 0.036, so a paired mean difference over 206 matches has a standard error near 0.0025: the 0.0028 gap is a tie within noise. Razali et al. report 0.1925 for CatBoost on pi-ratings on the same 206 matches (Table 2), with a learning set of 218,916 matches (v2.0), which holds 145 of the 206 test matches (screen); unverifiable, so scored as absent and tested as C4 |
| COST | 1 | Data public under CC0 with a scripted download; no code released by R&D (none found); the method is specified well enough to rebuild in a few hundred lines and runs in minutes on a CPU. The one command with pinned dependencies comes from this case's project, a matter for the verified pass |
| UNC | 1 | Outputs are W/D/L probabilities scored by a proper rule against baselines (Table 5); no reliability diagram, calibration check or interval on the RPS difference. Kept at 1 under the stricter of the two readings offered by the plan review (finding 9): the RPS, the discrete counterpart of the CRPS, already counts under BASE as the comparison with the challenge entries; it blends calibration with sharpness; and 206 matches resolve RPS differences of about 0.005 at best, so the calibration of the stated probabilities stays unchecked in the source. The calibration diagnostics under Protocol decide the verified UNC |

Score: 9 / 14 (64 %). Verdict: elegant. Flags: none.
Red flags: (1) a 206-match test: about 20 % power to detect the claimed 0.0028 gap (screen); (2) the evaluation came
after the challenge, by authors including a challenge organiser, with outcomes public; the choice between the two
reported variants rests on World Cup data (Section 5), which limits selection on the 206; (3) unstated details:
initial ratings, league weights, order within a day. Resolved: Section 6 calls the tuning seasons "our test set";
those seasons (2010-11 to 2017-18) lie inside v1.0, which ends on 2017-03-21, ten days before the first challenge
match, so 0.2035 is an out-of-sample score.
Open checks: C1 to C3 below (BASE), the assumption diagnostics (THEORY), the stability of the yearly fits (PARAMS),
calibration on held-out matches (UNC), the project's one command (COST).

For contrast, GBT-all on the same rubric: GOAL 1 (multi-class log loss, scored and early-stopped on RPS), PARAMS 0
(hundreds of trees times three classes, plus 75 hand-made features with their own constants), READ 1 at best
(Hubáček et al. report feature-use counts, Fig. 4).

## Results

All cells are pending; the tolerances were fixed before any model was run.

**Claims.**
- **C1, level on the challenge test.** Elo-OL learned on v1.0 scores a mean RPS of 0.2035 on the 206 challenge
  matches, accuracy 0.5146 (R&D Table 5).
- **C2, the strong baseline reaches its published level.** The rebuilt XGBoost classifier of Hubáček et al., trained on
  seasons up to 2009-10 and scored on seasons from 2010-11 in the 28 leagues of the original prediction set, scores
  0.2055 with all feature categories (C2a) and 0.2067 with pi-ratings only (C2b) (Hubáček et al. Table 5 and
  Section 5.1). If it falls short, C3 compares Elo-OL with a weaker model than the winner, and the write-up says so.
- **C3, key claim.** Elo-OL is at least as good as the rebuilt winner on RPS: "our relatively simple model
  outperforms all other, more complex models in terms of RPS" (R&D Section 6), tested on a rolling test long enough
  to resolve it.
- **C4, third-party counter-claim.** CatBoost on pi-ratings scores 0.1925 on the 206 matches (Razali et al. Table 2,
  repeated in Bunker et al. Table 1.2), below the bookmakers' 0.2020. C4 changes the BASE evidence and the Lessons;
  the case verdict rests on C1 to C3.

**Statistics and how matches are combined.**
- C1 and C4: mean RPS over the 206 matches (challenge Eq. 2). Uncertainty: 95 % paired bootstrap interval (2,000
  resamples of the 206 matches, seed 2017) of the difference to Hubáček's submitted forecasts.
- C2: match-weighted mean RPS over the scored matches (55,163 after cleaning); the mean of per-season means as a
  sensitivity, since Hubáček et al. call their numbers "averages over seasons".
- C3: $\Delta = \frac1N\sum_{m=1}^{N}\big[\mathrm{RPS}_m(\text{Elo-OL}) - \mathrm{RPS}_m(\text{GBT-all})\big]$ over the
  $N = 45{,}129$ test matches, each match weighted 1 as in the challenge. Uncertainty: cluster bootstrap over the 154
  league-by-test-year blocks, 2,000 resamples, seed 2017, percentile 95 % interval (Davison and Hinkley 1997,
  Section 3.8); sensitivities: a Diebold-Mariano statistic (1995) with cluster-robust variance, and the equal-weight
  mean of the per-league $\Delta$.
- Reading of C3, with the margin $m = 0.0010$ set now. C3 matches when the interval contains 0 or lies below it, and
  its upper end lies below $+m$. The verified BASE follows the rubric: interval below 0 gives 2; interval containing 0
  gives 1; interval above 0 gives 0 and the gate, whatever $m$. Labels used below: **superior** (interval below 0),
  **tie** (interval contains 0, upper end below $+m$), **inconclusive** (interval contains 0, upper end at or above
  $+m$), **contradicted** (interval above 0). The margin is smaller than the 0.0012 that all of Hubáček's engineered
  features added to pi-ratings alone on their validation set (Table 5), and about 0.5 % of the RPS level.
- Power, from the screen's paired SD of 0.036: over 206 matches the standard error of $\Delta$ is 0.0025 and the
  power to detect 0.0028 is 0.20. Over 45,129 matches it is 0.00017 for independent matches and 0.00029 with a design
  effect of 3 for clustering; then a true $\Delta = 0$ matches (tie or superior) with probability 0.93 or more, and a
  superiority of 0.0005 to 0.0008 is detected with 80 % power.
- Secondary comparisons (Elo-OL against League priors, Pi-OL, GBT-pi, CatBoost-pi; and C3's statistic on the C2
  protocol) use the same statistic and are reported without bearing on the verdict.

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1 | mean RPS, 206 challenge matches, Elo-OL learned on v1.0 | 0.2035 (R&D Table 5) | pending | 0.2010 to 0.2060 | pending |
| C1, proxy | accuracy, same matches | 0.5146 (R&D Table 5) | pending | reported only | pending |
| C2a | mean RPS, GBT-all rebuilt, Hubáček validation protocol | 0.2055 (Hubáček et al. Table 5) | pending | 0.2035 to 0.2075 | pending |
| C2b | mean RPS, GBT-pi, same protocol | 0.2067 (Hubáček et al. Table 5) | pending | 0.2047 to 0.2087 | pending |
| C3 (key) | $\Delta$ = RPS(Elo-OL) minus RPS(GBT-all), v2.0 rolling test, 45,129 matches | $\Delta < 0$ (R&D Section 6) | pending | 95 % interval contains 0 or lies below it, and its upper end lies below +0.0010 | pending |
| C4 | mean RPS, 206 matches, CatBoost-pi learned on v1.0 | 0.1925 (Razali et al. Table 2) | pending | 0.1900 to 0.1950 | pending |

Verdict rule: `reproduced` when C1, C2a, C2b and C3 match; `not-reproduced` when the C3 interval lies above 0;
`partly-reproduced` otherwise.

## Reproduction

Status: planned. The code is the next pass (skill `reproduce-case`, agent `case-reproducer`).

### Data

Five files from two public OSF projects, all under CC0 1.0 Universal (licence record `563c1cf88c5e4a3877f9e96c` on
nodes `kqcye`, `ftuva` and its components `4dpfw` and `yn4fk`, read through the OSF API on 2026-12-16). The fetch
script downloads them into `data/` and checks each hash; the hashes below equal the ones the OSF API publishes.

| File | URL | Bytes | sha256 | Use |
|---|---|---|---|---|
| `ISDBv2.0.txt` | https://osf.io/download/239jv/ | 12,332,161 | `57d5d92b3cfdfdffaec8d9b53e6f349907cad580390140d3a246090fe1662eae` | rolling test (E3) |
| `ISDBv1.0.txt` | https://osf.io/download/9ckzn/ | 12,210,979 | `d036ac816ed48c2a1c7105e0f4c75fca391b99ea277b5f48fa0170e3208d2b37` | challenge learning set (E1, E2) |
| `Prediction_set_real_outcomes.xlsx` | https://osf.io/download/pefa8/ | 21,900 | `9a6916025ec5e7228b806ad79fc7986b71ff9c4d42d2590f24db6dc7f17e11d3` | the 206 test matches and outcomes |
| `Hubacek_predictions_20170330.xlsx` | https://osf.io/download/bh587/ | 39,137 | `55a46667ecef6ff44ae7ecda759bd2b8528d86952ac58f7205014a76c1993cc2` | the winner's submitted forecasts |
| `Constantinou_predictions_(Team_ACC).xlsx` | https://osf.io/download/rm4h5/ | 30,588 | `b64c1f162207db7a71139fe73c2cf5e580adf23958961512ca0b56bff4adeba2` | the second-placed submitted forecasts |

Cleaning, in code, each step logged with counts:
- **Both versions**: tab-separated, nine fields (`Sea Lge Date HT AT HS AS GD WDL`), all read as text; dates
  `dd/mm/yyyy`; rows sorted by date, file order kept within a date.
- **v1.0**: drop the 384 rows duplicated on (`Lge`, `Date`, `HT`, `AT`) under two season labels (VEN1: 380 rows of the
  2016 season under 15-16 and 16-17; NOR1: 4 rows under 13-14 and 14-15), keeping the later label, the one v2.0
  assigns.
- **Name collisions** (both versions; v2.0 keeps the RUS2 15-16 pair and the ENG3 16-17 Chester rows): a team name in
  two leagues in one season. In RUS2, seasons 15-16 and 16-17, "Spartak Moscow" becomes "Spartak Moscow 2" and
  "Zenit St Petersburg" becomes "Zenit St Petersburg 2" (the reserve sides, named so in
  v2.0's 16-17); in ENG3 16-17, "Chester" becomes "Chesterfield" (Chester played in ENG5 that season; Chesterfield was
  in ENG3 the season before). The cleaning step lists every team-season found in two leagues and stops if one is
  absent from this table.
- **Same-day pairs**: 73 team-dates in v2.0 (852 in v1.0, before deduplication) have two matches, from date errors
  such as RUS2 on 2011-10-17. Both matches are kept and predicted from the same pre-date ratings.
- **Prediction set**: rows 1 to 206 of `Sheet1` (the three trailing rows are two blanks and a note); strip the `*` that
  marks the 12 rescheduled dates; `WDL` is the truth. Team names follow v1.0 (for example "Barcelona", "Gazovik
  Orenburg").
- **Submitted forecasts**: join on (`Lge`, `HT`, `AT`); Hubáček's file has the 223 matches of the original set, of
  which the 206 are used; probabilities renormalised to sum to 1.

### Screen (run before any model, 2026-12-16)

A throwaway session (deleted afterwards) downloaded the files, checked them against the OSF hashes and looked at
them. No model was fitted.
- **v1.0**: 216,743 rows, no empty cells, 2000-03-19 to 2017-03-21, 52 leagues, season labels 00-01 to 17-18, 1,470
  team names; `GD = HS - AS` and `WDL` agree in every row; outcome shares W 0.4542, D 0.2711, L 0.2747 (the challenge's
  Global Priors).
- **v2.0**: 218,916 rows, no empty cells, 2000-03-19 to 2017-06-28, 52 leagues, labels 00-01 to 16-17, 1,468 names,
  730 league-season blocks (median 306 matches), consistent fields, no duplicates. Missing seasons inside a league's
  span: AUS1 04-05, ENG5 13-14, GRE1 15-16, SCO4 11-12, TUR1 07-08 and 13-14. Shares W 0.4543, D 0.2707, L 0.2749;
  mean goals 1.48 home, 1.11 away; draw share by league 0.15 (NZL1) to 0.36 (MAR1), home-win share 0.39 (JPN2) to 0.55
  (DZA1).
- **v1.0 to v2.0** (keys `Lge`, `Date`, `HT`, `AT`, after the v1.0 deduplication): 214,932 keys shared, 1,427 only in
  v1.0, 3,984 only in v2.0. The v1.0-only keys are three renamed clubs (Barcelona to FC Barcelona, Barcelona B to
  FC Barcelona B, Gazovik Orenburg to FC Orenburg; 1,012 rows), the 251 rows of the 2017 seasons of CHN1, ECU1, JPN1,
  JPN2, KOR1, USA1 and VEN1 (labelled 17-18 in v1.0 and removed from v2.0), 160 rows of FRA3, ISR1, NOR1, RUS2 and
  TUN1 re-keyed or removed, and 4 re-dated matches. The v2.0-only keys are 2,618 matches after 2017-03-21 and 1,366
  earlier keys, most of them the renamed clubs' rows. Among shared keys, 384 season labels changed (VEN1, NOR1) and
  one score was corrected (GER3, Zwickau against Hansa Rostock, 2017-03-20: 0-0 to 2-2).
- **The 206 challenge matches**: 26 leagues, 2017-03-31 to 2017-04-11, W 93, D 54, L 59, 412 distinct teams (each
  once), all present in v1.0. v1.0 holds none of them. **v2.0 holds 145 of them** (141 on the same date, 4 shifted by
  one to three days; one score differs: FRA2 ESTAC Troyes against Orleans, 4-0 in the challenge file, 4-2 in v2.0).
  The other 61 are absent from v2.0: the 48 matches of the six 2017-start leagues among them and 13 play-off-phase
  matches of BEL1, ISR1 and TUN1. So the challenge test can only be replicated from v1.0 plus the outcome file, and
  any model learned on v2.0 has seen most of the test outcomes.
- **Scoring check against published numbers**: rescoring the submitted files with the RPS above gives Hubáček 0.2063,
  accuracy 0.5243, and Constantinou 0.2083, accuracy 0.5146, as in Dubitzky et al. Table 8; the global priors give
  0.2261, as in Table 8. The per-match RPS has an SD of 0.12 (Hubáček); the per-match difference Hubáček minus
  Constantinou has a mean of -0.0019 and an SD of 0.036 (correlation of the two RPS series 0.96). This SD sets the
  power figures in Results.
- **Original prediction set**: Hubáček's file lists 223 matches in 28 leagues; CHL1 and MAR1 (8 matches each) and one
  USA1 match were dropped by the organisers. The 28 leagues define the C2 protocol.
- **Sizes for the protocol**: v1.0 after cleaning 216,359 rows; seasons 10-11 onward 104,401 (R&D's tuning window),
  of which 55,163 in the 28 leagues (C2 scoring set); seasons 02-03 to 09-10 94,780 (C2 training set). v2.0 July-to-June
  years 2014, 2015, 2016: 15,685, 15,628 and 13,816 matches (52, 51 and 51 leagues), 45,129 in all, in 154
  league-by-year blocks (56 to 552 matches, median 262). In that window 1,077 matches (2.4 %) involve a team with fewer
  than 10 earlier matches in the database, and 397 matches are a team's first after a change of league.

### Protocol

Three experiments. In each, a match on date $t$ is predicted from matches dated before $t$; parameters, trees and
hyperparameters stay fixed through a test period while ratings and features update after every date.

**E1, the challenge test (C1, C4, fidelity of GBT-all).**
- Learning data: cleaned v1.0. Predictions for the 206 from the state after the last v1.0 match, with no updates in
  between, as in the challenge.
- Elo-OL: ratings run over all of v1.0; parameters fitted on the RPS of the matches labelled 10-11 or later (104,401
  matches; R&D Section 6).
- GBT-all and GBT-pi: Hubáček's configuration (configuration 1); training rows from season 02-03 (the features need
  two seasons of history) up to 2016-03-21; early stopping on 2016-03-22 to 2017-03-21; refit on all rows with the
  stopped tree count. CatBoost-pi (Razali et al. give no settings): the 30-configuration search of the Tuning budget
  on the same split, validated on 2016-03-22 to 2017-03-21, then refit on all rows with the stopped tree count.
- Scores: mean RPS and accuracy on the 206; paired 95 % bootstrap intervals against Hubáček's submitted forecasts;
  for GBT-all also the mean absolute difference of its probabilities from Hubáček's submitted ones, as a fidelity
  measure.

**E2, Hubáček's validation protocol (C2; C3's statistic as a secondary replicate).**
- Cleaned v1.0; GBT-all and GBT-pi with configuration 1, trained on seasons 02-03 to 08-09, early stopping on 09-10,
  refit on 02-03 to 09-10; scored on every match labelled 10-11 or later in the 28 leagues (55,163), features updated
  online. Hubáček et al. evaluate "only the leagues which were known to be included in the challenge test set", which
  at the time were these 28.
- Elo-OL fitted on the RPS of seasons 06-07 to 09-10 and scored on the same 55,163 matches.
- Sensitivity: refits before each season from 10-11 (eight fits, one per season label 10-11 to 17-18; the 207 rows
  labelled 17-18 belong to six calendar-year leagues among the 28). GBT-all and GBT-pi are trained on all preceding
  seasons from 02-03, early-stopped on the last of them and refit on all of them with the stopped tree count; Elo-OL is
  refit on the four preceding season labels. Hubáček chose configuration 1 on these seasons (Section 5.1), so E2's
  $\Delta$ leans towards GBT-all; E3 carries C3.

**E3, the rolling test (C3, key).**
- Cleaned v2.0. Test years TY1 2014-07-01 to 2015-06-30, TY2 2015-07-01 to 2016-06-30, TY3 2016-07-01 to
  2017-06-28; 45,129 matches.
- Elo-OL and Pi-OL: ratings from 2000; parameters refit before each test year on the RPS of the four preceding
  July-to-June years (60,571, 61,180 and 61,514 matches).
- GBT arms: the random search runs once, on the TY1 split (training rows 2002-07-01 to 2013-06-30, 141,639;
  validation 2013-07-01 to 2014-06-30, 14,785). For each test year the chosen configuration is trained on rows from
  2002-07-01 up to one year before the test year, early-stopped on that last year, refit on all rows before the test
  year with the stopped tree count, and used through the test year.
- League priors: previous-season shares.
- Scores: per-match RPS for every arm; $\Delta$ with the cluster bootstrap (Results); proxies: accuracy, log loss,
  multi-class Brier score; breakdowns by test year and by league.

**Diagnostics for the verified scorecard** (thresholds fixed now; computed for Elo-OL on E3, and the calibration ones
for every arm):
- UNC, calibration: for $p_W$ and $p_L$, a logistic recalibration (Cox 1958) of the outcome on the logit of the
  forecast, with slope in [0.9, 1.1] and intercept within $\pm 0.05$; for $p_D$, the observed draw share within
  $\pm 0.01$ of the mean forecast; reliability diagrams in 10 equal-count bins per outcome, saved as figures. All
  three pass: UNC 2.
- THEORY, (i) filter whiteness: the lag-1 autocorrelation of a team's surprises $S - (p_W + p_D/2)$ (home view,
  sign-flipped when the team plays away) across its consecutive matches within a season, pooled over the test window,
  within $\pm 0.02$; (ii) proportional odds: a two-slope ordered logit (one slope per cut point) fitted on the TY1
  tuning window, slopes within 10 % of each other (Brant 1990 gives the formal test); (iii) league homogeneity: the
  share of leagues whose calibration-in-the-large for $p_W$ or $p_D$ in the test window lies more than two binomial
  standard errors from 0, at most 15 % (about 10 % arises by chance with two outcomes per league). (i), (ii) and (iii)
  pass: THEORY 2; a failed (iii) caps THEORY at 1 and A5 measures its cost.
- PARAMS, stability: the three yearly fits of $k_0$, $\gamma$ and $\beta$ within 20 % of their mean, $\theta_1$ and
  $\theta_2$ within 0.10; 90 % intervals from 200 bootstrap refits of the TY1 objective (seed 2017) with league-season
  blocks resampled (the rating pass is kept whole, the RPS terms reweighted). Pass: PARAMS 2.

### Ablations: one per competing explanation of "a five-parameter filter ties or beats boosted trees"

Each ablation reports $\Delta$ against the main Elo-OL (or the named pair) on E3 with the C3 bootstrap, unless it
names E1.

| # | Explanation | Arm | Time |
|---|---|---|---|
| A0 | The 206-match result is noise | C3 itself, against C1's paired interval | none extra |
| A1 | Fitting on the judged metric is what helps | Elo-OL fitted by maximum likelihood (multinomial log loss) on the same window; GBT-all trained with an RPS objective (custom gradient and diagonal Hessian on the softmax logits) with the chosen configuration | 10 min |
| A2 | Tuning the rating dynamics together with the outcome model matters | Elo with textbook constants ($k = 20$, $\gamma = 0$, Hvattum and Arntzen 2010) and only the ordered logit fitted | 1 min |
| A3 | Goal margins carry the information | $\gamma = 0$ (result-only Elo) | 1 min |
| A4 | The home advantage belongs in the rating update | $E_h$ with $R_h - R_a + H$, $H$ fitted | 1 min |
| A5 | The GBT gains from league context (draw shares 0.15 to 0.36) | league-specific cut points $\theta_{1,L}, \theta_{2,L}$ with an L2 pull toward the pooled values, penalty chosen on the year before each test year | 5 min |
| A6 | The GBT gains at season boundaries (promotions, transfers) | (a) season-start pull of every rating toward its league's mean, $R \leftarrow \mu_L + \rho(R - \mu_L)$, $\rho$ fitted; (b) a team entering a league starts at the mean rating of the teams that left it (the promoted and relegated swap used for GAP ratings, Bunker et al. Section 1.4.1.4) | 3 min |
| A7 | The ordinal form costs accuracy (Hubáček et al. Section 6: the draw is the least likely outcome in about 30 % of their forecasts) | a multinomial logit on $(\Delta, \lvert\Delta\rvert)$ and a two-slope ordered logit, both fitted on RPS | 3 min |
| A8 | The engineered features add little beyond one rating | GBT-all plus the Elo difference as a feature; GBT-pi; GBT-all without pi-ratings | 15 min |
| A9 | Leakage explains the 0.1925 claim | E1 repeated with ratings, features and training rows from v2.0 (Razali et al.'s stated learning set) for CatBoost-pi (the configuration chosen in E1, early stopping and refit redone on v2.0) and Elo-OL. Supported when CatBoost-pi on v2.0 scores 0.1975 or less on the 206 and at least 0.005 below CatBoost-pi on v1.0 | 5 min |
| A10 | The tuning window is a hidden choice | Elo-OL tuned on 2, 4 and 8 preceding years | 2 min |
| A11 | The library matters | CatBoost-pi against GBT-pi, same features and search size | none extra (reuses the main run's E3 predictions) |

Reading: the "few parameters suffice" reading of C3 stands if A8 leaves GBT-all with an advantage smaller than
$m$ once it also sees the Elo rating; A1 tells whether the loss matters; A5 and A6 tell whether the remaining gap, if
any, is league context or season boundaries, the two improvements R&D name in Section 6.

### Tests (pytest, before the full run)

Simulated leagues use a dynamic Poisson goals model, a family different from Elo-OL, so the tests do not favour the
method: 20 teams, double round robin, 10 seasons; attack $a_i$ and defence $d_i$ start from $N(0, 0.2^2)$ and follow
Gaussian random walks with per-match SD $\tau$ (log-goal units) plus a season-start shock of SD 0.1; home goals
$\sim$ Poisson$(\exp(\mu + h + a_i - d_j))$ and away goals $\sim$ Poisson$(\exp(\mu + a_j - d_i))$ with $\mu = 0.1$
and $h = 0.29$ (means near ISDB's 1.48 and 1.11); the exact W/D/L probabilities of each match (the oracle) follow from
the two Poisson laws.
- RPS: Dubitzky et al.'s examples give 0.500 for $(0, 1, 0)$, 0.0325 for $(0.75, 0.20, 0.05)$ and 0.410 for
  $(0.10, 0.80, 0.10)$ when the home side wins; the closed form equals the definition on random inputs.
- Ordered logit: from 50,000 outcomes drawn with $\beta = 0.5$, $\theta_1 = -1.0$, $\theta_2 = 0.25$ and
  $\Delta \sim N(0, 1.5^2)$ (shares about W 0.445, D 0.265, L 0.291), both the RPS fit and the maximum-likelihood fit
  recover the three values within three bootstrap standard errors.
- Elo: equal ratings, a one-goal home win, $k_0 = 20$, $\gamma = 1$ give $k = 40$ and a home gain of 20 points; the sum
  of all ratings is conserved.
- Pi-ratings: from all-zero ratings, a 1-0 home win with $(\lambda_\pi, \gamma_\pi) = (0.06, 0.5)$ gives
  $\psi = 3\log_{10} 2 = 0.9031$, home rating of the home team $+0.0542$, its away rating $+0.0271$, and the mirror
  changes for the away team; $\hat g(0.9031) = 1.000$; the sum of all ratings is conserved.
- Simulated leagues: with $\tau = 0$ and no season-start shock, the Elo-OL gap to the oracle RPS is smaller over
  seasons 6 to 10 than over seasons 1 to 5; the fitted $k_0$ rises with $\tau \in \{0, 0.01, 0.03\}$; no arm (Elo-OL,
  Pi-OL, GBT-pi) beats the oracle's mean RPS by more than three standard errors, a leakage detector.
- No look-ahead: changing the score of one match on date $t$ leaves every arm's predictions for dates up to $t$
  unchanged.
- Cluster bootstrap: on synthetic paired differences with mean 0 and intra-cluster correlation 0.05 in 150 clusters,
  the 95 % interval covers 0 in 92 % to 98 % of 500 replications (seed 2017).
- RPS objective for XGBoost: the custom gradient matches central finite differences to $10^{-6}$.
- Data (skipped when `data/` is absent): rescoring the submitted files reproduces Table 8 of Dubitzky et al. (0.2063
  and 0.5243 for Hubáček, 0.2083 and 0.5146 for Constantinou).

### Project and commands

A uv project in this folder (Python 3.12), package `soccer_elo_ordered_logit`. Dependencies, versions checked on PyPI
on 2026-12-16, all with Windows wheels for CPython 3.12: numpy 2.5.5 (numba 0.68.1 requires numpy below 2.6),
pandas 3.1.2, scipy 1.18.1, numba 0.68.1, xgboost 3.4.1, catboost 1.2.10, openpyxl 3.1.5, matplotlib 3.11.2; dev:
pytest 9.2.0. Suggested modules: `fetch`, `clean`, `rps`, `elo`, `pirating`, `ordlogit` (RPS and likelihood fits),
`features` (the 75 GBT features), `gbt`, `bootstrap`, `run` (E1 to E3, main arms), `ablations`.

```bash
uv sync
uv run python -m soccer_elo_ordered_logit.fetch       # five files into data/, sha256 checked
uv run python -m soccer_elo_ordered_logit.run         # E1, E2, E3 main arms, writes results/
uv run python -m soccer_elo_ordered_logit.ablations   # A1 to A11, writes results/ablations/
uv run pytest
```

### Compute budget

CPU only, 8 threads, estimates before any run:

| Step | Estimate |
|---|---|
| Cleaning and the Elo and pi passes (numba, about 219,000 matches) | under 1 min |
| Elo-OL and Pi-OL fits, 3 test years plus E1 and E2, 6 starts each | about 3 min |
| GBT features (75 values, PageRank per league and date, 6 pi variants) | about 5 min |
| GBT-all random search, 30 configurations on about 141,000 rows (E3) | about 25 min |
| GBT-pi random search, 30 configurations, 5 features (E3) | about 5 min |
| CatBoost-pi random searches, 30 configurations each, on E3 and on E1 | about 1 h (30 min each, the former A11 estimate) |
| GBT refits for E1, E2 and E3 | about 10 min |
| E2 sensitivity: eight refits each of GBT-all, GBT-pi and Elo-OL | about 20 min |
| Bootstrap and diagnostics | about 5 min |
| Main comparison in all | about 2 h 15 min |
| Ablations A1 to A11 and the PARAMS bootstrap (200 refits) | about 1 h (A11 reuses the main run) |

### Risks

- **Underspecified winner.** Table 2 of Hubáček et al. lists 75 values against the 66 in its caption; PageRank's
  damping, the "expected points" weighting named in the table and the learning rate are unstated. C2 checks the
  rebuild; a miss there weakens C3, and the write-up must then say that the comparison is with a weaker model.
- **Underspecified method.** R&D give no initial ratings, league weights, order within a day or fitted values; the C1
  tolerance (0.0025) covers implementation variation of that size. If C1 misses, A2 and A10 show how sensitive the
  score is to those choices.
- **Database revisions.** v1.0 and v2.0 differ in names, rows and seasons (screen); E1 and E2 use v1.0 only, E3 uses
  v2.0 only, and no arm mixes them except A9, by design.
- **Name collisions.** Three were found and fixed; a club name reused by a different club in another season or
  league would merge two rating histories without being detected.
- **Tuning effort.** A larger search could make GBT-all stronger; configuration 1 and 30 random draws bound the
  search, and a 60-configuration run is the first sensitivity if C3 is inconclusive.
- **Dependence.** The bootstrap treats leagues within a test year as independent; teams moving between divisions
  link leagues of one country weakly.
- **Test-year length.** TY3 is shorter (13,816) because v2.0 ends on 2017-06-28 and lacks the 2017 seasons of seven
  leagues.
- **Bookmaker benchmark.** The 0.2020 of R&D comes from odds scraped from betexplorer for the 206 matches; it stays a
  fixed reference.

### Plan changes after independent review (before any run)

An independent review of this plan (2026-12-17) gave 15 findings, applied before any model was run. Each line names
its finding. The one tolerance that changed is C3's, as finding 1 requires.

- Finding 1 (major): C3 matches when its interval contains 0 or lies below it and its upper end lies below $+m$; the
  verified BASE follows the rubric (below 0: 2; containing 0: 1; above 0: 0 and the gate, whatever $m$); the C3 row,
  the labels, the power sentence and Limits follow.
- Finding 2: verdict rule covers every C3 outcome: `not-reproduced` when the C3 interval lies above 0,
  `partly-reproduced` otherwise.
- Finding 3: v1.0 cleaning keeps the later season label of the 384 duplicated rows (the label v2.0 assigns), so
  VEN1's 2016 matches enter the 16-17 season tables.
- Finding 4: the name-collision fixes apply to both versions; v2.0 keeps the RUS2 15-16 pair and the ENG3 16-17
  Chester rows.
- Finding 5: L-BFGS-B starts, bounds and the ordered cut points $\theta_2 = \theta_1 + \exp(\eta)$ fixed for Elo-OL;
  the same scheme is written out for Pi-OL, which the plan fits "exactly as Elo-OL".
- Finding 6: CatBoost-pi on E1 (C4) gets the 30-configuration search, validated on 2016-03-22 to 2017-03-21; A9
  reuses the configuration chosen there.
- Finding 7: E2 gains a sensitivity with refits before each season label from 10-11, eight fits where the review
  counted seven, since the 28 leagues hold 207 rows labelled 17-18; the lean of configuration 1 towards GBT-all on
  these seasons is stated.
- Finding 8: THEORY 2 needs diagnostics (i), (ii) and (iii); a failed (iii) caps THEORY at 1.
- Finding 9: UNC stays at 1, the stricter of the two readings the review offered, with the reason in the scorecard;
  the claimed score stays 9 / 14.
- Finding 10: the compute budget lists the GBT-pi search, both CatBoost-pi searches (E3, and E1 from finding 6) and
  the E2 refits (finding 7); the main run grows to about 2 h 15 min. Of the review's two options, listing the
  searches is the stricter: every arm stays in the main run with its full search counted. A11 reuses those runs.
- Finding 11: the cases index row in `cases/README.md` is applied by the Lead.
- Finding 12: $\pi$ and $g_i$ in the match-importance feature are defined (Hubáček et al. Eq. 6).
- Finding 13: the 0.2255 reference is renamed "league priors over the learning set", which sets it apart from the
  previous-season League priors arm.
- Finding 14: the cluster-bootstrap test band is 92 % to 98 % of 500 replications; every bootstrap uses seed 2017.
- Finding 15: the BASE evidence says why the bookmakers (0.2020) stay a reference: they use odds, outside the
  goals-only inputs.

## Lessons

To be confirmed by the reproduction; derived facts so far:
- For three ordered outcomes the RPS is the mean of two Brier scores, on "home win" and on "home side loses"; fitting
  an ordered logit on the RPS fits two linked binary forecasts on the judged metric.
- A test set of 206 matches resolves RPS differences of about 0.005 at best (paired standard error 0.0025 between the
  two best challenge entries); gaps of 0.001 to 0.003 between entries on it are within noise.
- Database versions leak: v2.0 of ISDB holds 145 of the 206 challenge test matches and three more months of results,
  so a model learned on "218,916 matches" and scored on the 206 has seen most of the outcomes. A claimed score below
  the bookmakers' odds on goals-only data is the symptom to check for.
- Problem features that call for this pattern: outcomes of paired contests between entities whose strength drifts,
  little side information, a judged metric that is a proper scoring rule, and a long stream of past results. The
  pattern is expected to lose ground when rich side information exists (odds, line-ups, event data) or when the
  outcome depends on more than one strength per entity.

## Limits and open checks

- The rebuilt winner follows the paper's description, and the paper links no code; C2 measures the distance to the
  published validation score and E1 the distance to the submitted forecasts.
- The OSF submissions folder (`yn4fk`) also holds forecasts of Berrar et al. (two `.xls` files), Birmele (team EB,
  0.2258 when rescored in the screen) and the organisers' null models; this case uses the files of Hubáček and
  Constantinou, and the out-of-competition Berrar score (0.2054) and the bookmakers enter as published numbers.
- The case covers league football from one database; the World Cup results of R&D (Table 1) and the 2023 Soccer
  Prediction Challenge (Bunker et al., appendix) are untested here; the 2023 data access was left unchecked.
- Dixon-Coles and bivariate Poisson models (Hubáček et al. 2022 report them near 0.2103 on ISDB, on a test set the
  survey leaves unstated) are left out of the main comparison; a dynamic Poisson model appears only as the test
  simulator.
- The check that would change the verdict most: C3 with GBT-all at its C2 level. A GBT-all that misses C2 by more
  than the tolerance makes a C3 match weak evidence.

## Sources

1. Robberechts, P., Davis, J. (2018). Forecasting the FIFA World Cup: combining result- and goal-based team ability
   parameters. MLSA workshop at ECML PKDD 2018, [PDF](https://dtai.cs.kuleuven.be/events/MLSA18/papers/robberechts_mlsa18.pdf);
   published in Machine Learning and Data Mining for Sports Analytics, Lecture Notes in Computer Science, Springer
   2019, pp. 16-30, [doi:10.1007/978-3-030-17274-9_2](https://doi.org/10.1007/978-3-030-17274-9_2). Taken: the Elo
   update and Eq. 1 (Section 3.1), the joint L-BFGS-B fit on RPS (Section 3.3), the ISDB application and tuning
   window (Section 6), Table 5 (0.2035, accuracy 0.5146; bookmakers 0.2020).
2. Dubitzky, W., Lopes, P., Davis, J., Berrar, D. (2019). The Open International Soccer Database for machine learning.
   Machine Learning 108, 9-28, [doi:10.1007/s10994-018-5726-0](https://doi.org/10.1007/s10994-018-5726-0). Taken: the
   database fields and v1.0 extent, the challenge timeline and the 206 matches (Section 4), the RPS (Eq. 1 and 2),
   Table 8 (0.2054, 0.2063, 0.2083, 0.2087; League Priors 0.2255; Global Priors 0.2261).
3. Dubitzky, W., Lopes, P., Davis, J., Berrar, D. (2017). The Open International Soccer Database, OSF,
   [osf.io/kqcye](https://osf.io/kqcye/), [doi:10.17605/OSF.IO/KQCYE](https://doi.org/10.17605/OSF.IO/KQCYE). Taken:
   `ISDBv1.0.txt`, `ISDBv2.0.txt`, their sizes and hashes, the CC0 licence.
4. Berrar, D., Lopes, P., Davis, J., Dubitzky, W. (2017). The 2017 Soccer Prediction Challenge, OSF,
   [osf.io/ftuva](https://osf.io/ftuva/), [doi:10.17605/OSF.IO/FTUVA](https://doi.org/10.17605/OSF.IO/FTUVA). Taken:
   `Prediction_set_real_outcomes.xlsx`, the submitted forecasts of Hubáček and Constantinou, the challenge description
   (`ChallengeDescription-v6.pdf`: file formats, the `Run` label, the deadline).
5. Hubáček, O., Šourek, G., Železný, F. (2019). Learning to predict soccer results from relational data with gradient
   boosted trees. Machine Learning 108, 29-47,
   [doi:10.1007/s10994-018-5704-6](https://doi.org/10.1007/s10994-018-5704-6). Taken: the features (Table 2), the
   configuration and grid (Section 5.1), the validation protocol and Table 5 (0.2067, 0.2061, 0.2055), the bookmaker
   comparison (Section 5.3), the non-monotone draw probabilities (Section 6).
6. Bunker, R., Yeung, C., Fujii, K. (2024). Machine learning for soccer match result prediction,
   [arXiv:2403.07669](https://arxiv.org/abs/2403.07669). Taken: Table 1.2, the Elo, pi-rating and GAP-rating
   descriptions (Section 1.4.1), the claim that boosted trees on pi-ratings perform best on goals-only data.
7. Razali, M. N., Mustapha, A., Mostafa, S. A., Gunasekaran, S. S. (2022). Football matches outcomes prediction based
   on gradient boosting algorithms and football rating system. Human Factors in Software and Systems Engineering 61,
   57-66, AHFE Open Access, [doi:10.54941/ahfe1002524](https://doi.org/10.54941/ahfe1002524),
   [PDF](https://openaccess-api.cms-conferences.org/articles/download/978-1-958651-37-7_9). Taken: Table 2 (CatBoost on
   pi-ratings 0.1925, accuracy 0.5582; Elo-based arms 0.1997 to 0.2055), the learning set of 218,916 matches and the
   206 test matches (Methods, Dataset; Results).
8. Hvattum, L. M., Arntzen, H. (2010). Using ELO ratings for match result prediction in association football.
   International Journal of Forecasting 26(3), 460-470,
   [doi:10.1016/j.ijforecast.2009.10.002](https://doi.org/10.1016/j.ijforecast.2009.10.002). Taken (via R&D and
   Bunker et al.): goal-based Elo $k = k_0(1 + \delta)^\lambda$, $c = 10$, $d = 400$, $k = 20$ as a reasonable fixed
   value, the ordered logit on the rating difference.
9. Constantinou, A. C., Fenton, N. E. (2013). Determining the level of ability of football teams by dynamic ratings
   based on the relative discrepancies in scores between adversaries. Journal of Quantitative Analysis in Sports
   9(1), 37-50, [doi:10.1515/jqas-2012-0036](https://doi.org/10.1515/jqas-2012-0036),
   [PDF](http://www.constantinou.info/downloads/papers/pi-ratings.pdf). Taken: the pi-rating recursion (Section 2),
   $\psi(e) = 3\log_{10}(1 + e)$, the learning rates of Table B.1.
10. Constantinou, A. C. (2019). Dolores: a model that predicts football match outcomes from all over the world.
    Machine Learning 108, 49-75, [doi:10.1007/s10994-018-5703-7](https://doi.org/10.1007/s10994-018-5703-7). Its
    submitted forecasts (0.2083) serve as the second published comparator.
11. Berrar, D., Lopes, P., Dubitzky, W. (2019). Incorporating domain knowledge in machine learning for soccer outcome
    prediction. Machine Learning 108, 97-126,
    [doi:10.1007/s10994-018-5747-8](https://doi.org/10.1007/s10994-018-5747-8). Cited for its 0.2054 (Table 8 of
    source 2).
12. Epstein, E. S. (1969). A scoring system for probability forecasts of ranked categories. Journal of Applied
    Meteorology 8(6), 985-987,
    [doi:10.1175/1520-0450(1969)008<0985:ASSFPF>2.0.CO;2](https://doi.org/10.1175/1520-0450(1969)008%3C0985:ASSFPF%3E2.0.CO;2).
    The RPS.
13. Constantinou, A. C., Fenton, N. E. (2012). Solving the problem of inadequate scoring rules for assessing
    probabilistic football forecast models. Journal of Quantitative Analysis in Sports 8(1),
    [doi:10.1515/1559-0410.1418](https://doi.org/10.1515/1559-0410.1418). The case for the RPS in football.
14. Gneiting, T., Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. JASA 102(477),
    359-378, [PDF](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). Propriety of the
    RPS, its link to the CRPS, optimum score estimation.
15. McCullagh, P. (1980). Regression models for ordinal data. JRSS B 42(2), 109-127,
    [doi:10.1111/j.2517-6161.1980.tb01109.x](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x). The ordered logit.
16. Bradley, R. A., Terry, M. E. (1952). Rank analysis of incomplete block designs I: the method of paired
    comparisons. Biometrika 39, 324-345, [doi:10.1093/biomet/39.3-4.324](https://doi.org/10.1093/biomet/39.3-4.324).
    Paired comparisons.
17. Aldous, D. (2017). Elo ratings and the sports model: a neglected topic in applied probability? Statistical Science
    32(4), 616-629, [doi:10.1214/17-STS628](https://doi.org/10.1214/17-STS628). Elo as tracking of drifting strengths.
18. Szczecinski, L., Djebbi, A. (2020). Understanding draws in Elo rating algorithm. Journal of Quantitative Analysis
    in Sports 16(3), 211-220, [doi:10.1515/jqas-2019-0102](https://doi.org/10.1515/jqas-2019-0102). Abstract read:
    Elo as an instance of the Elo-Davidson algorithm and its implicit 50 % draw rate. Davidson, R. R. (1970), JASA 65,
    317-328, [doi:10.1080/01621459.1970.10481082](https://doi.org/10.1080/01621459.1970.10481082).
19. Byrd, R. H., Lu, P., Nocedal, J., Zhu, C. (1995). A limited memory algorithm for bound constrained optimization.
    SIAM J. Sci. Comput. 16(5), 1190-1208, [doi:10.1137/0916069](https://doi.org/10.1137/0916069). L-BFGS-B.
20. Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. KDD 2016,
    [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785); xgboost 3.4.1 on PyPI.
21. Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. NeurIPS 2018,
    [arXiv:1706.09516](https://arxiv.org/abs/1706.09516); catboost 1.2.10 on PyPI.
22. Davison, A. C., Hinkley, D. V. (1997). Bootstrap Methods and their Application, Cambridge University Press,
    Section 3.8 (hierarchical data). The cluster bootstrap.
23. Diebold, F. X., Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business and Economic Statistics
    13(3), 253-263, [doi:10.1080/07350015.1995.10524599](https://doi.org/10.1080/07350015.1995.10524599).
24. Cox, D. R. (1958). Two further applications of a model for binary regression. Biometrika 45, 562-565,
    [doi:10.2307/2333203](https://doi.org/10.2307/2333203). Calibration slope and intercept.
25. Brant, R. (1990). Assessing proportionality in the proportional odds model for ordinal logistic regression.
    Biometrics 46(4), 1171-1178, [doi:10.2307/2532457](https://doi.org/10.2307/2532457).
26. Hubáček, O., Šourek, G., Železný, F. (2022). Forty years of score-based soccer match outcome prediction: an
    experimental review. IMA Journal of Management Mathematics 33(1), 1-18,
    [doi:10.1093/imaman/dpab029](https://doi.org/10.1093/imaman/dpab029). Cited through Bunker et al. (Table 1.2 and
    Section 1.2.2.2) for score-based models near 0.2103 on ISDB; the paper itself was left unread.
