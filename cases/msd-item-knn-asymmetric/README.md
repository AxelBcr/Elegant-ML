---
title: "Item-based nearest neighbours with an asymmetric cosine and a locality exponent, the Million Song Dataset Challenge winner, against EASE and implicit ALS on mAP@500"
slug: msd-item-knn-asymmetric
status: partly-reproduced
domain: recommender systems (top-N recommendation from implicit feedback)
problem: "rank 500 songs for each user from half of the user's listening history and the full histories of 1,019,318 other users, judged on the mean average precision truncated at 500 (mAP@500) over the hidden half"
sources:
  - doi:10.1145/2507157.2507189 (Aiolli, RecSys 2013, the method, Tables 1 to 4, Figures 1 and 2)
  - http://web.archive.org/web/20220214165151/http://www.ke.tu-darmstadt.de/events/PL-12/papers/08-aiolli.pdf (Aiolli, PL-12 workshop 2012, the challenge-time version)
  - https://www.math.unipd.it/~aiolli/CODE/MSD/ (Aiolli's code for the winning submissions, GPL v3)
  - https://www.kaggle.com/competitions/msdchallenge/writeups/aio-my-solution-to-the-msd-challenge (1st-place write-up)
  - https://www.kaggle.com/c/msdchallenge/leaderboard (private leaderboard)
  - doi:10.1145/2187980.2188222 (McFee, Bertin-Mahieux, Ellis, Lanckriet, WWW 2012 Companion, the challenge and its metric)
  - doi:10.1145/3308558.3313710 (Steck, WWW 2019, EASE)
  - doi:10.1145/3523227.3548486 (Rendle, Krichene, Zhang, Koren, RecSys 2022, iALS revisited; arXiv:2110.14037)
data:
  - name: Echo Nest Taste Profile Subset, training triplets (1,019,318 users)
    url: http://millionsongdataset.com/sites/default/files/challenge/train_triplets.txt.zip
    licence: Echo Nest API terms of use, as the MSD FAQ applies them to the dataset (non-commercial research use with attribution, results may be published, no redistribution)
    sha256: 307d95b69a8c7aa6dca3e2c078dd0493828991e1861caa3ee7680cb4ee6210e9
  - name: MSD Challenge year-1 evaluation data (10,000 validation and 100,000 test users, visible and hidden halves)
    url: http://millionsongdataset.com/sites/default/files/challenge/EvalDataYear1MSDWebsite.zip
    licence: same terms as the Taste Profile Subset (MSD challenge page and FAQ)
    sha256: 054e4a05e4ad0be391b86c3d47118a27eecc3b7117e3b0f51748142ec84d88ea
score_claimed: 9/14
score_verified: 11/14
rubric: 0.2.0
updated: 2026-12-17
---

# Item-based nearest neighbours with an asymmetric cosine and a locality exponent, the Million Song Dataset Challenge winner, against EASE and implicit ALS on mAP@500

## At a glance

- **Verdict**: partly-reproduced (elegant)
- **Score**: verified 11/14; claimed 9/14; rubric 0.2.0
- **Deciding choice**: the BASE baseline pool is fixed before the run (EASE-20K, EASE-41K and iALS up to 1,024 factors); post hoc, iALS at 2,048 factors leaves the item-based ranker ahead by +0.00135 [0.00077, 0.00193], and one seed at 4,096 factors with the 512-factor regularisation scores lower (+0.00689 [0.00626, 0.00751]), so BASE would flip only under an iALS re-tuned at 4,096 factors (not run).
- **Regime**: 100,000 test users against 1,019,318 training users; the method-only run took 33.5 min at 8 threads and 99.7 min at 4 threads, and the full comparison took 168 min on a pod.
- **Main failure**: the winning private score 0.17909 stays out of reach: 0.16932 for the uncalibrated blend and 0.16205 with the rebuilt per-song calibration.
- **Checks**: script lint 0 errors (2026-12-20); judge 2026-12-17

## In one paragraph

The 2012 Million Song Dataset Challenge asked for 500 songs per user, given half of each user's listening history and
the full histories of about one million other users, and judged the lists on mAP@500 over the hidden half. Aiolli won
it (private leaderboard 0.17909 against 0.17195 for second place) with item-based nearest neighbours whose similarity
is a product of two co-listening conditional probabilities weighted by one exponent $\alpha$, raised to a locality
power $q$ and summed over the user's songs, blended with a user-based ranker that fills one list position in five. The
reproduction rebuilds the item-based ranker and the blend exactly, checks them on the official test users (whose hidden
halves are public) and on a rebuild of the author's own validation split, and adds the two baselines the source never
ran, EASE and tuned implicit ALS, each tuned on the same validation users. Outcome (partly reproduced, 2026-12-17):
every HV value of the source reproduces within 0.0006, and on all 100,000 test users the tuned item-based ranker beats
the strongest baseline, EASE on 41,140 songs, by 0.0093 [0.0085, 0.0100]; the winning private score 0.17909 stays out
of reach: 0.16932 for the uncalibrated blend and 0.16205 for the blend with the case's rebuild of the entry's per-song
calibration, whose statistic was never published.
The lesson: when feedback is binary, the catalogue large with targets deep in its tail and the query histories short,
two readable exponents on co-occurrence counts are the baseline a learned model must beat on a deep ranking metric.

## The problem

- **Decision or prediction**: for each evaluation user $u$, an ordered list $y_u$ of $\tau = 500$ distinct songs, none
  of them in the user's visible half $V_u$, ranked by how likely each song is to be in the user's hidden half $H_u$.
  The inputs are $V_u$ and the complete listening sets of 1,019,318 training users; play counts exist and the
  organisers warned they are unreliable (Aiolli 2013, footnote 1). Each history is an unordered set, split at random
  into the two halves.
- **Judged metric**: mean average precision truncated at $\tau = 500$ (McFee et al. 2012, Eq. 1 to 3; Kaggle
  evaluation page, "mean average precision (truncated at 500)"). With $M_{u,i} = 1$ when song $i \in H_u$ and
  $y_u(k)$ the song at rank $k$,
  $$P_k(u, y_u) = \frac{1}{k}\sum_{p=1}^{k} M_{u, y_u(p)}, \qquad \mathrm{AP}(u, y_u) = \frac{1}{n_u}\sum_{k=1}^{\tau} P_k(u, y_u)\, M_{u, y_u(k)}, \qquad n_u = \min\big(\tau, \lvert H_u\rvert\big),$$
  $$\mathrm{mAP@500} = \frac{1}{m}\sum_{u=1}^{m} \mathrm{AP}(u, y_u),$$
  averaged over the $m$ evaluation users with weight 1 each. It lies in $[0, 1]$, higher is better, dimensionless.
  Aiolli's code computes exactly this (function `AP`, division by `min(np, tau)`). Proxies reported beside it:
  precision at 10, recall at 500, normalised discounted cumulative gain at 500, mean reciprocal rank (the additional
  metrics of McFee et al. Section 4.3).
- **Data**: all real. Training: the Echo Nest Taste Profile Subset, 48,373,586 (user, song, play count) triplets of
  1,019,318 users over 384,546 songs. Evaluation: the challenge's 10,000 validation users (the Kaggle public
  leaderboard) and 100,000 test users (the private leaderboard), each with a visible and a hidden half; the hidden halves
  were released after the contest ("here is the data from the challenge so you can reproduce the results", MSD
  challenge page). Simulated data appear in the tests only.
- **Constraints**: scale (a 1.02 M by 384 K binary matrix at 0.012 % density); evaluation users are disjoint from
  training users, so every method must handle users it never saw (strong generalisation); 0.06 % of hidden test entries
  are songs no training user played, which no collaborative method can return. The contest allowed two submissions per
  day and scored the public leaderboard on the 10,000 validation users.

## The elegant solution

The method of Aiolli (PL-12 Sections 2.1 to 2.4; RecSys 2013 Sections 2 to 4), with the details the papers leave
open fixed from his released code (`MSD_rec.py`, classes `PredSI`, `PredSU`, `SReco`).

**Notation.** $U(i)$ is the set of training users who played song $i$, $n_i = \lvert U(i)\rvert$ its listener count;
$I(v)$ is the set of songs of training user $v$; $c_{ij} = \lvert U(i) \cap U(j)\rvert$ is the co-listening count of
songs $i$ and $j$. Play counts are ignored: the data are the binary relation "user $v$ played song $i$".

**Asymmetric cosine.** For a candidate song $i$ and a song $j$ the user already played,
$$w_{ij} = \frac{c_{ij}}{n_i^{\alpha}\, n_j^{1-\alpha}} = \hat P(i \mid j)^{1-\alpha}\, \hat P(j \mid i)^{\alpha}, \qquad \hat P(i \mid j) = \frac{c_{ij}}{n_j},\quad \alpha \in [0, 1]$$
(PL-12 Eq. 1 and 2; RecSys Eq. 5; code `PredSI.Match`, where the candidate's count carries the exponent $\alpha$). At
$\alpha = 0$ the weight is the conditional probability that a listener of $j$ also played $i$ (Karypis 2001); at
$\alpha = 1/2$ it is the cosine of the two binary listener vectors; $\alpha$ is dimensionless. In RecSys Section 3.1
the product $P(a \mid b)^{\alpha} P(b \mid a)^{1-\alpha}$ puts $\alpha$ on the other conditional than the closed form
beside it, $a^\top b / (\lVert a\rVert^{2\alpha}\lVert b\rVert^{2(1-\alpha)})$; the closed form, the set form, the
PL-12 equations and the code agree, and the case follows them.

**Locality and item-based score.** With an integer locality exponent $q \ge 1$,
$$\hat r_{ui} = \sum_{j \in V_u} w_{ij}^{\,q} = n_i^{-\alpha q} \sum_{j \in V_u} n_j^{-(1-\alpha) q}\, c_{ij}^{\,q},$$
and the list $y_u$ is the 500 songs with the highest $\hat r_{ui}$ among songs with $n_i \ge 1$ and $i \notin V_u$
(PL-12 Section 2.3; RecSys Eq. 2). The second form shows what each exponent does: $\alpha q$ is the elasticity of the
score with respect to the candidate's listener count (a popularity discount), $(1-\alpha) q$ down-weights evidence from
popular query songs, and $q$ sharpens the co-listening counts. Ranking by $\sum_j w_{ij}^q$ is ranking by the
$\ell_q$ norm $(\sum_j w_{ij}^q)^{1/q}$ of the user's similarity vector, so $q$ moves the aggregation from a sum
($q = 1$) toward the maximum similarity ($q \to \infty$): a soft nearest-neighbour rule without a neighbourhood size.

**User-based score** (second ranker of the blend). With $w_{uv} = \lvert V_u \cap I(v)\rvert / (\lvert V_u\rvert^{\alpha_U}\lvert I(v)\rvert^{1-\alpha_U})$,
$$\hat r^{U}_{ui} = \sum_{v \in U(i)} w_{uv}^{\,q_U}$$
(PL-12 Section 2.1; code `PredSU`). The winning configuration uses no asymmetric-prediction exponent $\beta$ (RecSys
Section 4.1): the user-based ranker alone scores 0.14098 in Table 3, between the $\beta = 1$ values at $q = 5$ for
$\alpha = 0$ and $\alpha = 0.5$ (0.13400 and 0.14355, Table 1d and 1e) and far below the 0.16152 that $\beta = 0.8$
gives at $\alpha = 0.5$, $q = 5$ (Table 2); the PL-12 paper, written during the contest, and the released code have no
$\beta$.

**Stochastic aggregation.** Given the item-based list and the user-based list (visible songs removed), each of the 500
positions is filled by drawing ranker $k$ with probability $p_k$ and taking its best song not yet placed (PL-12
Section 2.4; code `SReco.GetStochasticRec`). The winning configuration: item-based $(\alpha, q) = (0.15, 3)$,
user-based $(\alpha_U, q_U) = (0.3, 5)$, $(p_{IS}, p_{US}) = (0.8, 0.2)$ (RecSys Table 3 caption: "The (0.8,0.2)
combination corresponds exactly to the winning configuration used in the MSD challenge").

**Calibration** (in the case as ablation A5, and in E3 as the write-up's account of the winning entry for C2). The
write-up names a per-song calibration as step 2 of the entry. The code (`PredSIc`) divides the item-based score by
$\lvert V_u\rvert$ and maps it through a piecewise linear function of the song's mean score on positive pairs $h_i$,
with $\theta = 0.5$ and upper anchor 1:
$r' = \theta\, r / h_i$ for $r \le h_i$ and $r' = \theta + (1-\theta)(r - h_i)/(1 - h_i)$ above; songs without an
estimate of $h_i$ score 0. The file of $h_i$ values and the sample it came from are unpublished.

**Theory it rests on.**
- Co-occurrence statistics as conditional probability estimates (Karypis 2001; Deshpande and Karypis 2004, whose
  empirical popularity scaling Aiolli's $\alpha$ generalises, RecSys Section 3.2). The asymmetric cosine is an exact
  identity for binary vectors: a geometric interpolation between $\hat P(i \mid j)$ and $\hat P(j \mid i)$. The
  asymmetry argument is the U2 example (RecSys Section 3.2): a listener of a rare song by an artist probably plays the
  artist's hit, while a listener of the hit tells little about the rare song.
- Item-based scoring as additive evidence from each played song (Sarwar et al. 2001; Deshpande and Karypis 2004), with
  the locality exponent replacing a hard neighbourhood size (RecSys Section 3.3).
- Nothing is trained: the "model" is the co-occurrence counts, and the five exponents and weights are set by mAP@500 on
  held-out halves.

**Assumptions** (2 and 3 are checked by the diagnostics under Protocol; 1 is probed by the log-count variant of
iALS; 4 stays untested):
1. The binary relation carries the signal; play counts add little.
2. Co-listening conditional probabilities estimated on training users transfer to the evaluation users, up to a common
   factor (the screen finds the evaluation users have shorter histories than the training users).
3. The product form $\hat P(i\mid j)^{1-\alpha}\hat P(j\mid i)^{\alpha}$ captures the popularity correction, so free
   exponents on $n_i$ and $n_j$ add nothing.
4. Evidence from different played songs adds after the power $q$; pairs of songs carry the signal.

**Parameters**: two in the item-based ranker ($\alpha$ dimensionless in $[0, 1]$, $q$ a positive integer), two in the
user-based ranker, one mixing probability; the 10,000 validation users (131,039 visible and 135,938 hidden entries)
pin them down.

## Baselines

Every arm sees the same information: the binary training matrix of the 1,019,318 training users (play counts allowed
for implicit ALS as a tuning option), and for each evaluation user its visible half as the query. Every tuned arm is
selected on mAP@500 of the 10,000 official validation users. Ties in any score break by training popularity, then by
song index. C4's baseline pool holds the two strong baselines below plus EASE-41K (A4 b) and iALS at 512 and 1,024
factors (A6); Results, Reading of C4, gives the rule.

| Arm | What it is | Tuning (configurations scored on validation) | Why it is here |
|---|---|---|---|
| Popularity | rank songs by $n_i$, visible songs removed (McFee et al. Eq. 4) | none | the null model of the challenge and of Aiolli Table 1a |
| Cosine item-kNN | the item-based score with $\alpha = 1/2$, $q = 1$: the plain cosine item-kNN sum over all neighbours (Sarwar et al. 2001) | none (Aiolli Table 1c finds $q = 1$ best for the cosine) | the classical method the asymmetry and the locality claim to improve |
| User-kNN | the user-based score above | $\alpha_U \in \{0.3, 0.5, 0.7\} \times q_U \in \{4, 5, 6\}$: 9 | second ranker of the blend |
| EASE-20K (strong baseline) | Steck's closed form on the 20,000 most popular songs: $\hat P = (X^\top X + \lambda I)^{-1}$, $\hat B = I - \hat P\,\mathrm{diagMat}(1 \oslash \mathrm{diag}(\hat P))$, scores $x_u \hat B$ (Steck 2019, Eq. 4, 7 and 8) | $\lambda \in \{50, 150, 400, 1000, 2500, 6000\}$: 6 | the linear item model that beat WMF and Mult-VAE on MSD under the Liang et al. protocol (Steck Table 1, where SLIM did not finish) and the tuned iALS of Rendle et al. (Table 4) |
| iALS (strong baseline) | implicit matrix factorisation (Hu, Koren and Volinsky 2008) with the `implicit` library, conjugate-gradient solver, 15 iterations; evaluation users folded in by the exact least-squares user step | 128 factors: confidence weight `alpha` $\in \{10, 51\}$ $\times$ `regularization` $\in \{1, 10, 100\}$ on binary input (6); the best of these on log-count input $\log_2(1 + \text{count})$, which equals 1 for a single play (1); the best at 256 factors (1): 8 | the factor model of the field's reality check on MSD (Rendle et al.); the source calls matrix factorisation "very poor" on this task (RecSys Section 5.4) |
| Fixed references | the private leaderboard: aio 0.17909, learner 0.17195 (learning to rank on neighbourhood features, RecSys Section 5.4), nohair 0.15892 | as published | the 2012 field |

**Why these settings.** EASE's single regularisation was about 200 on MSD with 571,355 users and 41,140 songs (Steck
Sections 5.1 and 5.2); the Gram matrix here has 1.8 times the users, so the grid is centred near 400. Restricting EASE
to the 20,000 most popular songs keeps the dense matrix at 3.2 GB in float64 and its inversion at an estimated 30 s on
8 cores; it covers 70.2 % of the hidden test entries (screen). Ablation A4 (b) runs EASE on the 41,140 songs with at
least 200 listeners, which is exactly Steck's item set (screen), on the 32 GB desktop (24 GB or more needed), and that
arm joins C4's baseline pool. For iALS, Rendle et al. report $\alpha_0 = 0.02$ (unobserved weight relative to an
observed pair) and gains up to 8,192 factors on MSD (Table 2, Figure 2); `implicit` weights an observed pair by
`alpha` times its value and an unobserved one by 1, so their setting maps to `alpha` $= (1 + \alpha_0)/\alpha_0 = 51$
on binary input, the grid's upper value; 8,192 factors and their frequency-scaled regularisation ($\nu = 1$) are
beyond a CPU hour and beyond `implicit` and stay a published reference, and ablation A6 gives the factor count its own
run (512 and 1,024 factors, both in C4's baseline pool).

**Tuning budget.** The asymmetric item-based ranker is scored on a grid of 66 configurations,
$\alpha \in \{0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1\} \times q \in \{1, \dots, 6\}$, which costs about
6 minutes; the baselines get fewer configurations and more wall-clock time (EASE about 8 minutes, iALS about 20), because
one of their configurations costs 10 to 50 times one of the method's. The grids include the literature's settings, so
no baseline can end below them.

## Why it is elegant

Claimed-pass scorecard, scored by the independent judge (batch D, candidate D4) from the sources alone, re-checked
here against the rubric's current anchors and gates after re-reading the sources. Changes: GOAL raised from 1 to 2 and
PARAMS lowered from 2 to 1 (reasons in the rows); the winning configuration corrected (the user-based ranker has no
$\beta$); the BASE noise argument made exact with a bound; two red flags added from the source and the screen.

### Scorecard: asymmetric-cosine item-kNN with locality, plus the user-based blend  (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 2 | Tuned on: mAP@500 over held-out halves ("Conformingly to the challenge, we used the truncated mAP", RecSys Section 5.2; $\alpha$, $q$ and the blend weight chosen on it, Tables 1 to 3, Figure 1). Judged on: mAP@500 over the hidden halves of the test users (Kaggle evaluation page). Nothing else is fitted: the co-occurrence counts are statistics with no surrogate loss, and the ranking is the decision. The judge scored 1 ("no optimisation of mAP"); a grid search of every free quantity on the judged metric is direct metric optimisation under the rubric's anchor for 2 |
| THEORY | 1 | The asymmetric cosine is an identity for binary vectors, $\hat P(j\mid i)^{\alpha}\hat P(i\mid j)^{1-\alpha}$ (PL-12 Eq. 1 and 2; RecSys Section 3.1, Eq. 3), argued with the U2 example (Section 3.2); the locality exponent is motivated in words (Section 3.3); no assumption is checked on the data |
| PARAMS | 1 | Five tuned numbers in the winning entry: $\alpha = 0.15$, $q = 3$, $\alpha_U = 0.3$, $q_U = 5$, $p = 0.8$ (Table 3), plus $\theta = 0.5$ and one calibration statistic per song if calibration entered the entry (write-up). Each has a meaning and the sensitivity curves are smooth (Table 1: at $\alpha = 0$, $q = 3$ gives 0.17144 and $q = 4$ gives 0.17004; Figure 1a), while the sampling stability of the chosen values (bootstrap over users) is unreported. The judge scored 2 on the smooth curves; the rubric's anchor for 2 asks for intervals or resampling spread |
| READ | 2 | Every recommendation traces to the user's played songs and their co-listening conditional probabilities; $\alpha$ reads as the popularity discount on candidates and $q$ as how strongly the closest neighbours dominate; an expert can say in advance that raising $\alpha$ demotes hits |
| BASE | 2 | Private leaderboard, about 100,000 users: 0.17909 against 0.17195 for second place, a margin of 0.00714 (Kaggle leaderboard; the source's Figure 2 screenshot shows 0.17910 and 0.17196). Because each user's AP lies in $[0, 1]$, a per-user paired difference has SD at most 1, so the standard error of the margin is at most $1/\sqrt{100{,}000} = 0.0032$ and the margin exceeds 2.2 standard errors even in the worst case. The Kaggle page shows no public-to-private rank change for the top three. The 2012 field is the strongest evidence the source has; EASE (2019) and a tuned iALS were never run against it, which C4 tests |
| COST | 1 | Data public with no login and a scripted HTTP download (549 MB); GPL Python 2 code published; the winning run took "10/15 secs" per user on a cluster, jobs of 1,000 users in "about 4 hours" (write-up, author's reply), so about 400 CPU-hours for 110,000 users |
| UNC | 0 | Ranked lists only; the calibration of RecSys Section 4.2 rescales scores to $[0, 1]$ with no check that they behave as probabilities |

Score: 9 / 14 (64 %). Verdict: elegant. Flags: none.
Red flags: (1) the entry is a two-ranker blend, and its exact form is in conflict between sources: the RecSys Table 3
caption calls the uncalibrated blend (0.17896 on the author's split) "exactly the winning configuration", while the
write-up lists calibration as step 2 with the public score going from 0.16665 to 0.17712, then "roughly 0.178" after
the blend; (2) the author's validation split (HV) is built from training users, whose histories run from 10 to 4,400
songs, while the official evaluation users have 10 to 106 (screen), so HV levels need not transfer: the write-up's
public 0.16665 for the similarity stage sits 0.0107 below the HV value 0.17732 of the best item-based configuration.
Open checks: C1 to C5 below; the baselines the source never ran (EASE; iALS tuned as in Rendle et al.), which C4 tests
(BASE); the transfer of conditional probabilities to evaluation users (THEORY); the bootstrap stability of
$(\alpha, q)$ (PARAMS); the one-command run under an hour (COST).

For contrast, EASE-20K on the same rubric: GOAL 1 (squared reconstruction loss, $\lambda$ tuned on mAP@500), PARAMS 0
(400 million dense weights, about 60 % of them negative on MSD per Steck Section 5.2), READ 1 (an item-item matrix that
can be inspected, with negative weights that are hard to read). iALS: GOAL 1, PARAMS 0 (about 180 million factor
values at 128 factors), READ 0 to 1.

### Verified pass (independent judge, 2026-12-17)

The independent judge's verified pass on this case's code and results, inserted as written, with its headings one
level down. Rewordings for the writing rules, wording only: the opening sentence on the judge's independence, the UNC
row's last sentence, the title of red flag 3, and the last sentences of red flags 5 and 6, each restated as a positive
fact.

#### Scorecard: msd-item-knn-asymmetric, item-based ranker with asymmetric cosine and locality exponent, tuned (alpha, q) = (0.1, 3)  (pass: verified)

I judge this case from outside its plan, build and runs. I read the README, `results/` (`metrics.json`, `method_only.json`, the CSVs), `out/progress.log`, `out/logs/method_only.log`, the code under `src/` and the test names. I ran nothing.

**Judged object.** The ranker alone, as the plan says. The blend is excluded from BASE.

**Objective lines.**
- Optimised: (alpha, q) are picked on mAP@500 over the 10,000 validation users. Nothing else is fitted.
- Judged: mAP@500 over the 100,000 official test users (E3).

**Pre-set rules applied.** These are the README sections "Diagnostics for the verified scorecard" and "Readings for the verified scorecard", fixed before any run.

| Code | Claimed | Verified (pre-set rule) | Evidence for the verified score |
|---|---|---|---|
| GOAL | 2 | 2 | The tuned and judged metrics are the same, mAP@500. The ranker has no training loss, and both exponents are chosen on the judged metric (`metrics.json` `val.is_grid`, `chosen.is`). The earlier independent claimed-pass judge gave 1 here and the Lead raised it. See "Alternative readings". |
| THEORY | 1 | 1 | Check (i), transfer of conditional probabilities: slope 0.9972 over 20 bins, inside [0.85, 1.15], pass (`theory_transfer`). Check (ii), A2's best off-family free exponent pair gains 0 on validation, and the A2 pick minus IS(0.1, 3) is -0.00036 [-0.00059, -0.00012], pass. A3 fails: the best top-k rule (alpha 0.1, k = 20) scores 0.16015 against 0.16687 on validation, so `soft_neighbourhood_supported` is false. The rule therefore gives 1. The asymmetric cosine is an identity for binary vectors. No cited result makes (alpha, q) optimal, so 1 holds even if A3 had passed. |
| PARAMS | 1 | 2 | p = 2 (alpha dimensionless in [0, 1], q a positive integer), fitted on 10,000 users with 135,938 hidden entries. In 200 bootstrap resamples of the validation users, q* = 3 in 200 of 200, and alpha* is 0.1 in 186 and 0.15 in 14, all within 0.05 (`params_bootstrap`: stable). The rule gives 2. The curve is flat at q = 3: 0.16594, 0.16687, 0.16665, 0.16541 for alpha 0.05 to 0.2. |
| READ | 2 | 2 | The score is n_i^(-alpha q) times a sum over played songs j of n_j^(-(1-alpha) q) c_ij^q. Alpha q is the elasticity on candidate popularity, and the U2 toy test (`test_u2_example_rare_song_points_to_the_hit`) checks the direction. Every list traces to co-listening counts. |
| BASE | 2 | 2 | IS(0.1, 3) minus EASE-41K on E3 is +0.009265 [0.008514, 0.010016] (`e3.comparisons.C4`, reading "superior", 100,000 paired users, per-user SD 0.121, bootstrap [0.00855, 0.01001]). EASE-41K is the pool's best by validation mAP (0.15888), ahead of iALS at 1,024 factors (0.14970). Other margins: +0.0322 over EASE-20K, +0.0516 over iALS 256 (E3), +0.0199 [0.0183, 0.0215] over iALS 1,024 (E1). |
| COST | 1 | 2 | The plan's bar: one command (`run --method-only`), public data, `uv.lock`, under one hour on 8 cores. Measured 2,007.7 s = 33.5 min at 8 numba threads (validation sweep 269.9 s, test scoring 1,737.8 s). See the COST section below. |
| UNC | 0 | 0 | Ranked lists only. The README's intervals describe evaluation noise only. |

**Score.** Claimed 9/14 = 64%. Verified 11/14 = 79%. Verdict: elegant, one point under the "exemplary" band.

**Gap between claimed and verified.**
- PARAMS rose from 1 to 2 on the bootstrap result.
- COST rose from 1 to 2 because the plan's 8-core bar was met.
- BASE stayed at 2 but rests on different evidence. The claimed 2 came from the 2012 private-leaderboard margin (0.17909 against 0.17195). That margin did not reproduce: the uncalibrated blend scores 0.16932 and the calibrated blend 0.16205 (`e3.arms`, README Status). The verified 2 comes from the case's own comparison with EASE-41K.

#### Contrast rows (verified; BASE is scored against IS as the strongest alternative)

| Code | EASE-41K | iALS, 1,024 factors | Evidence |
|---|---|---|---|
| GOAL | 1 | 1 | Squared losses; lambda (or alpha and reg) tuned on mAP@500. |
| THEORY | 1 | 1 | EASE: closed-form constrained ridge, checked by `test_ease_columns_are_ridge_regressions`, with no data-side check. iALS: confidence-weighted least squares, with the low-rank assumption unchecked. |
| PARAMS | 0 | 0 | EASE: about 1.7e9 dense weights. iALS: about 1.4e9 factor values at 1,024 factors. |
| READ | 1 | 0 | An EASE item-item matrix can be inspected. iALS factors have no domain meaning. |
| BASE | 0 | 0 | EASE loses to IS by 0.0093 on E3, beyond noise. iALS loses to IS by 0.0199 on E1 and to EASE-41K by about 0.011 on E1 (point values 0.14689 against 0.15808, no interval). |
| COST | 1 | 1 | EASE: 8.5 min at 32 threads with 115.7 GB free, 24 GB or more needed. iALS: 598 s per 1,024-factor fit at 32 threads. Neither was timed at 4 threads. |
| UNC | 0 | 0 | Point scores. |
| Score | 4/14 (29%) | 3/14 (21%) | By the letter of the BASE gate both read "simplification". EASE-41K's cut to 41,140 songs is that omission. |

#### Weighing the two questions

**Does the open iALS trend bear on BASE under the pre-set rule? It does not.**
- The pre-set rule scores BASE against the validation-best arm of a fixed pool: EASE-20K, EASE-41K, iALS up to 1,024 factors. That arm is EASE-41K, and the interval is above 0, so BASE is 2.
- The plan names the open lever twice, in Risks ("A C4 win over the pool leaves a stronger iALS open") and in Limits (8,192 factors). It does not feed the score.

**My alternative reading is BASE 1.** The rubric asks for the strongest reasonable alternative, tuned with the same effort, and the iALS arm is not that.
- iALS gains per doubling of factors from 128 are +0.0171, +0.0175 and +0.0156 on validation, with no plateau (`ials_large`, `val.ials`).
- Extrapolating with increments shrinking about 10% per doubling gives roughly 0.164 at 2,048 and 0.177 at 4,096, against IS at 0.1669 on validation. That puts a crossing between 2,048 and 4,096 [inference].
- The iALS tuning sits on its grid edges. Alpha 10 to 51 gained +0.0107 and 51 is the grid maximum. Reg 1 is the grid minimum. The 128-factor settings were reused unchanged at 256, 512 and 1,024.
- I read Rendle et al. (arXiv:2110.14037). Section 3.2 says that if a curve is not ∩-shaped "the boundaries of the search may need to be expanded". It also says a regularisation found at a small dimension "might not be a good one for larger dimensions". It reports the MSD gain levelling off only "around d = 8192".
- Rendle's Table 4 has EASE ahead of iALS on the Liang protocol (Recall@20 0.333 against 0.309, 8,192 factors). That ordering need not carry to this metric. Here iALS ranks all 384,546 songs and the metric reads 500 deep. iALS-1,024 already has R@500 0.5485 against 0.4837 for EASE-41K (E1).

**Does the 33.5 min at 8 threads support any COST score under today's anchor?**
- Support for 1: yes, as a floor. Public data (both sha256 checked), `uv.lock`, one command, no GPU, a 24 s download on the pod, and roughly one hour of compute.
- Support for 2: no measurement exists. `results/` holds only `method_only.json`, and the `COST4=1` part never ran.
- Linear scaling gives about 67 min at 4 threads, above the one-hour bar [inference]. The true value lies between 33.5 min and about 67 min.
- Comparing E3 at 32 threads with `method_only` at 8 suggests scaling is sublinear at high thread counts. IS and US scoring took 1,148 s at 32 threads for 3 IS and 2 US configurations. At 8 threads it took about 1,584 s for 2 IS and 1 US configuration, after subtracting an estimated 154 s for the blend. That is a speedup of at least 1.4x for 4x the threads, and the rough comparison is [inference]. A time under 67 min at 4 threads is therefore plausible but unproven.
- Hardware: a 16-core, 32-vCPU server CPU with 114.6 GB free RAM. A rented 4-vCPU slice may be only 2 physical cores.
- The 33.5 min starts with the data zips already cached. The command also reads `results/metrics.json` to choose the 16-configuration grid (`is_grid(load_metrics())`). Without that file it runs 66 configurations, adding a few minutes.
- The pre-set bar is 8 cores, so the verified COST is 2.
- The COST score covers the method only. The key BASE claim needs EASE-41K (24 GB or more RAM) and iALS at 512 and 1,024 factors. The full comparison took 168 min on the pod.

#### Alternative readings (stated separately; the pre-set scores above govern)

| Reading | Changes | Total | Band |
|---|---|---|---|
| Today's anchor and the strongest-baseline anchor | BASE 1, COST 1 | 9/14 (64%) | elegant |
| Also GOAL 1, as the earlier independent judge scored it | GOAL 1 | 8/14 (57%) | partly elegant |

The verdict is robust to the BASE and COST disputes. It drops a band only if GOAL also falls to 1.

#### Number check against `results/`

All 15 spot-checked numbers match.

| # | Item | README | results/ |
|---|---|---|---|
| 1 | IS(0.1, 3), E3 mAP | 0.16820 | 0.168202 |
| 2 | EASE-41K, E3 mAP | 0.15894 | 0.158938 |
| 3 | C4 delta and interval (key claim) | +0.00926 [0.00851, 0.01002] | 0.0092646 [0.0085137, 0.0100156] |
| 4 | C3 delta | +0.00993 | 0.168202 - 0.158277 = 0.009926 |
| 5 | C5 delta | +0.00143 [0.00129, 0.00157] | 0.0014326 [0.0012904, 0.0015748] |
| 6 | Published blend, E3 | 0.16932 (seed SD 0.00007) | 0.169320 (6.68e-5) |
| 7 | Calibrated blend and calibrated IS, E3 | 0.16205 and 0.15443 | match |
| 8 | Validation IS(0.15, 3) | 0.166647 | 0.1666469 |
| 9 | EASE-20K, six lambdas | 0.13336 to 0.12988, best at 1000 | match |
| 10 | iALS validation, 128 to 1,024 factors | 0.09953, 0.11658, 0.13405, 0.14970 | match |
| 11 | Bootstrap picks | q = 3 in 200 of 200; alpha 186 and 14 | match |
| 12 | Transfer slope | 0.997 | 0.99716 |
| 13 | `method_only` timing | 33.5 min (4.5 + 29.0) | 2,007.7 s (269.9 + 1,737.8); `progress.log` 2,009 s |
| 14 | Local validation timings | 16.0 / 9.7 / 34.8 min | 961.1 / 580.8 / 2,088.1 s |
| 15 | Hardware | AMD EPYC 4564P, 32 vCPU, 8 threads | matches `method_only.json` |

#### Red flags

1. **Under-tuned iALS (BASE).** At the 128-factor stage, alpha is at the grid maximum and reg at the grid minimum, and Rendle's own tuning guidance was not followed (see above). Frequency-scaled regularisation is absent. There is a single seed (`random_state=2012`) with no spread, and 15 fixed iterations.
2. **IS grid cut to 16 configurations.** The timing rule fired on a loaded desktop, so q = 6 and alpha 0.25, 0.75, 1 were never run, and (alpha, q) off the alpha = 0, alpha = 0.5 and q = 3 lines were not run either. A1's factorial corners coincide, so its "main effects +0.0047 each, interaction +0.0094" come from the grid and carry no information about the exponents. This only under-tunes the method, which leans against BASE. The stability bootstrap re-selects within the same coarse grid.
3. **A3 refutes within its grid only (THEORY).** The best k is the grid's smallest value (20), so a smaller k could narrow the 0.0067 gap. The README's lesson "the locality exponent does more than a neighbourhood size" is stronger than A3 supports.
4. **EASE restricted to 41,140 songs (82.3% of hidden entries).** The reason is dense-matrix memory, and the comparison is fair for the judged problem. A hybrid of EASE on the head and IS on the tail was never run. EASE-41K leads IS on P@10 (0.2177 against 0.2149) and MRR (0.4962 against 0.4805).
5. **Missing intervals and a weaker retrain baseline.** A5, A6 and A7 report point differences against EASE-41K or iALS 256 with no intervals. A8 retrains EASE-20K, and EASE-41K stays out of the retrain.
6. **C2 did not reproduce.** The 2012 winning score and its claimed BASE margin are unconfirmed. The second-place method (17-parameter learning to rank) enters through its leaderboard number alone. The tuned blend reaches 0.17195 on E3, equal to that score.
7. **No leakage found.** Similarity statistics use training users only, hidden halves enter only the metric, and `test_hidden_half_never_reaches_a_list` and `test_leave_own_user_out_equals_deleting_the_user` exist. Selection used validation only. The E2 rebuild reproduces the source's values within 0.0006.

#### Open checks

- **BASE:** run iALS at 2,048 and 4,096 factors on the pod, with alpha extended past 51, reg re-tuned at 512 factors, and at least 3 seeds. Estimated cost is about 25 min at 2,048 and 1 to 2 h at 4,096 at 32 threads (598 s at 1,024 times 2.4 to 4 per doubling) [inference]. BASE stays 2 only if IS minus the new best iALS stays above 0 on E3 and iALS has plateaued.
- **COST:** run `COST4=1 bash pod/run_on_pod.sh` (about 1 h). COST 2 holds under today's anchor if the 4-thread wall time is under 60 min.
- **THEORY:** run A3 with k < 20 to see whether a hard-neighbourhood rule closes the 0.0067 gap.

#### Verdict lines

- **Verdict:** elegant, 11/14 (79%) by the pre-set rules, with a 9/14 alternative reading (BASE 1, COST 1) that is also elegant. Key claim: IS beats EASE-41K by +0.0093 [0.0085, 0.0100] on 100,000 users, and the 2012 winning score is unreproduced.
- **Weakest evidence:** COST under today's anchor. No 4-thread run exists, and the scaling inference lands near 67 min. BASE ranks second because the iALS arm is untuned at its edges and still rising.
- **Check that would settle it:** `COST4=1 bash pod/run_on_pod.sh` for COST. For BASE, iALS at 2,048 and 4,096 factors with extended alpha and re-tuned reg.

## Results

The tolerances below were fixed before any method was run on these data and revised once, still before any run, after
the independent plan review (end of Reproduction). The validation tuning ran locally; every test-user and HV number
comes from the pod run of 2026-12-17 (`results/metrics.json`, written by the commands under "Project and commands").

**Claims.**
- **C1, the author's validation levels.** On a rebuild of the author's split (E2: 100,000 training users held out and
  split in halves, the remaining users as training), popularity scores 0.02262 (RecSys Table 1a), the item-based ranker
  0.17144 at $(\alpha, q) = (0, 3)$ (Table 1b), the cosine 0.16439 at $(0.5, 1)$ (Table 1c), 0.17732 at $(0.15, 3)$
  (Figure 1a; Table 3), the blend 0.17896 (Table 3), and the locality gain at $\alpha = 0$ from $q = 1$ to $q = 3$ is
  $0.17144 - 0.12224 = 0.04920$ (Table 1b).
- **C2, the winning level on the official test users.** The private leaderboard gives 0.17909 on the 100,000 test
  users. Two sources describe the entry: the uncalibrated blend (RecSys Table 3 caption) and the calibrated blend
  (write-up; A5's `PredSIc` at $(0.15, 3)$ with US $(0.3, 5)$ at $(0.8, 0.2)$). Both run in E3; C2 matches when
  either lands in 0.1771 to 0.1811, and the write-up records which account matched. C2b, secondary: the item-based
  ranker at $(0.15, 3)$, uncalibrated, scores 0.16665 on the 10,000 validation users (the write-up's public score for
  the similarity stage; the configuration behind that number is inferred, so C2b is reported and kept out of the
  verdict).
- **C3, asymmetry and locality help.** On the official test users, the tuned item-based ranker $(\alpha^*, q^*)$ beats
  the cosine item-kNN $(0.5, 1)$; on the author's split the gap is $0.17732 - 0.16439 = 0.01293$ (Figure 1a against
  Table 1c).
- **C4, key claim.** On the official test users, the tuned item-based ranker is at least as good on mAP@500 as the
  best baseline, the arm of C4's pool (EASE-20K, EASE-41K, iALS up to 1,024 factors; Reading of C4 below) with the
  highest validation mAP. The source's claim: "matrix factorization based techniques showed a very poor performance
  on this task" (RecSys Section 5.4); EASE postdates it, and Steck (Section 4.3) cites this competition as one where
  "neighborhood-based approaches dominated".
- **C5, the blend helps.** On the official test users the winning blend beats the item-based ranker alone at
  $(0.15, 3)$; on the author's split the gain is $0.17896 - 0.17732 = 0.00164$ (Table 3).

**Statistics and how users are combined.**
- Unit: the evaluation user. Every level is the mean of per-user AP with weight 1 per user (the challenge's mAP).
  Every comparison is a paired mean difference over the same users,
  $\Delta = \frac1m \sum_u [\mathrm{AP}_u(A) - \mathrm{AP}_u(B)]$.
- Uncertainty: users are independent draws, so the 95 % interval is $\hat\Delta \pm 1.96\, s_\Delta/\sqrt m$ with
  $s_\Delta$ the per-user SD; a paired bootstrap over users (2,000 resamples, percentile interval) is reported beside it
  as a check. Stochastic aggregation adds randomness: every blend is run with 5 seeds, its mAP is the mean over seeds,
  and the SD over seeds is reported (it enters the interval when it exceeds 10 % of the user-sampling standard error).
- C1: levels on 20,000 HV users (E2). C2: level on all 100,000 test users (E3; the 20,000-user sample of E1 gives the
  preliminary value). C2b: level on the 10,000 validation users. C3, C4, C5: paired differences on all 100,000 test
  users (E3), with E1's 20,000-user values reported as preliminary.
- Reading of C4, with the margin $\delta = 0.002$ set now (about 1 % of the level; below the gain from tuning $\alpha$
  on the author's split, $0.17732 - 0.17144 = 0.0059$, and the calibration gain, 0.0038, so a baseline within the
  margin matches every published component except the blend): $\Delta = \mathrm{mAP}(\text{IS}) -
  \mathrm{mAP}(\text{best baseline})$; **superior** when the whole interval lies above 0; **non-inferior** (match)
  when its lower end lies above $-\delta$; **inconclusive** when it contains $-\delta$; **contradicted** when its upper
  end lies below $-\delta$. C4's best baseline is the arm with the highest validation mAP among EASE-20K, EASE-41K
  (A4 b), iALS on the main grid and iALS at 512 and 1,024 factors (A6); the chosen arm is scored on all 100,000 test
  users (E3), so A4 (b) and A6 run in the verdict pass (24 GB of RAM or more; the 32 GB desktop qualifies). The
  verified BASE scores the item-based ranker alone (the stricter object; the claimed card scores the blend) and
  follows the rubric's noise anchors on the same 95 % interval: above 0 gives 2, containing 0 gives 1, below 0 gives 0
  and the gate ('simplification'); the margin sets the reproduction reading only.
- Power: per-user SDs cannot be measured before a method runs. AP lies in $[0, 1]$, so $s_\Delta \le 1$ always; for
  two competent rankers on the same users $s_\Delta$ between 0.10 and 0.25 is the working range. On 100,000 users the
  standard error of $\Delta$ is then 0.0003 to 0.0008, and a true $\Delta = 0$ is declared non-inferior with probability
  0.72 at $s_\Delta = 0.25$, 0.99 at 0.15 and above 0.999 at 0.10. On the 20,000-user sample of E1 the standard error is
  0.0007 to 0.0018, and a true $\Delta = 0$ passes with probability 0.47 at $s_\Delta = 0.15$ and 0.20 at 0.25, so C4
  and its baseline pool are read on E3. The run reports $s_\Delta$ for every comparison.
- C2 is a level on the same 100,000 users as the private leaderboard, so user sampling does not enter; the tolerance
  covers implementation details (ties, list fill, the random draws of the aggregation).
- C1 compares our 20,000 HV users with the author's HV users, whose number the source leaves unstated. The tolerances
  assume at least 2,500 author users: at a per-user SD of 0.2 the combined standard error is then 0.0042, so C1b to C1e
  carry $\pm 0.008$ (0.1634 to 0.1794, 0.1564 to 0.1724, 0.1693 to 0.1853, 0.1710 to 0.1870), C1a $\pm 0.003$ (0.0196
  to 0.0256) and C1f keeps $\pm 0.006$.
- Secondary comparisons, reported with the same statistic and no bearing on the verdict: IS against each member of
  C4's baseline pool separately; the published configuration $(0.15, 3)$ against the best baseline; the blend against
  the best baseline; the tuned blend; the 2 by 2 factorial of A1.

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1a | mAP@500, popularity, E2 (HV rebuild) | 0.02262 (RecSys Table 1a; PL-12 Table 1) | 0.02300 | 0.0196 to 0.0256 | match |
| C1b | mAP@500, IS $(\alpha, q) = (0, 3)$, E2 | 0.17144 (RecSys Table 1b) | 0.17161 | 0.1634 to 0.1794 | match |
| C1c | mAP@500, cosine IS $(0.5, 1)$, E2 | 0.16439 (RecSys Table 1c) | 0.16491 | 0.1564 to 0.1724 | match |
| C1d | mAP@500, IS $(0.15, 3)$, E2 | 0.17732 (RecSys Figure 1a: 0.177322; Table 3) | 0.17716 | 0.1693 to 0.1853 | match |
| C1e | mAP@500, blend IS $(0.15, 3)$ + US $(0.3, 5)$, $(0.8, 0.2)$, E2 | 0.17896 (RecSys Table 3) | 0.17850 (5 seeds, SD 0.00009) | 0.1710 to 0.1870 | match |
| C1f | locality gain, IS $(0, 3)$ minus IS $(0, 1)$, E2 | +0.04920 (RecSys Table 1b) | +0.04893 [0.04774, 0.05012] | +0.0432 to +0.0552 | match |
| C2 | mAP@500, winning blend in either account (uncalibrated, RecSys Table 3 caption; calibrated, write-up and A5), all 100,000 official test users (E3) | 0.17909 (Kaggle private leaderboard) | uncalibrated 0.16932 (5 seeds, SD 0.00007); calibrated 0.16205 | 0.1771 to 0.1811 for either account; the matching account is recorded | no match (both accounts below) |
| C2b | mAP@500, IS $(0.15, 3)$, 10,000 official validation users | 0.16665 (write-up, public leaderboard; configuration inferred) | 0.16665 (0.166647) | 0.1647 to 0.1687 (reported only) | match (reported only) |
| C3 | $\Delta$ = IS $(\alpha^*, q^*)$ minus cosine IS $(0.5, 1)$, E3 | +0.01293 on HV (Figure 1a against Table 1c) | +0.00993 [0.00945, 0.01041] | 95 % interval above 0 | match |
| C4 (key) | $\Delta$ = IS $(\alpha^*, q^*)$ minus the best baseline, E3 | $\Delta \ge 0$ (RecSys Section 5.4) | +0.00926 [0.00851, 0.01002] against EASE-41K | lower end of the 95 % interval above $-0.002$ | match (superior) |
| C5 | $\Delta$ = blend minus IS $(0.15, 3)$, E3 | +0.00164 on HV (Table 3) | +0.00143 [0.00129, 0.00157] | 95 % interval above 0 | match |

**Validation users (local run, 2026-12-17).** mAP@500 on the 10,000 official validation users, the public-leaderboard
users; values of tuned arms are in-sample, values of fixed configurations are clean.
- Popularity 0.02225. Item-based, the source's 16-configuration sweep (the timing rule shrank the grid, Limits):
  $\alpha = 0$: 0.12689, 0.15912, 0.16300, 0.16235, 0.16132 for $q = 1$ to 5; $\alpha = 0.5$: 0.15698, 0.15077,
  0.14498, 0.14065, 0.13748; $q = 3$: 0.16594, 0.16687, 0.16665, 0.16541, 0.16086, 0.15381 for
  $\alpha = 0.05, 0.1, 0.15, 0.2, 0.3, 0.4$. Chosen $(\alpha^*, q^*) = (0.1, 3)$; the published $(0.15, 3)$ gives
  0.166647, the write-up's public score 0.16665 to the fifth decimal (C2b). The sweep has the shape of RecSys Table 1
  and Figure 1a (best $q = 3$ at $\alpha = 0$, best $q = 1$ for the cosine, a peak near $\alpha = 0.1$ to 0.15 at
  $q = 3$), with levels 0.007 to 0.011 below the HV values except $(0, 1)$, 0.005 above: the gap red flag (2) predicts
  between HV and the official users.
- User-based: best $(\alpha_U, q_U) = (0.7, 6)$ at 0.14708 (grid edge); the published $(0.3, 5)$ gives 0.14027
  (RecSys Table 3: 0.14098 on HV).
- Baselines (pod part `val` and the `--full-test` parts). EASE-20K for $\lambda$ = 50, 150, 400, 1000, 2500, 6000:
  0.13336, 0.13438, 0.13564, 0.13589, 0.13408, 0.12988 ($\lambda^* = 1000$). EASE-41K (A4 b, float64) for
  $\lambda$ = 150, 400, 1000: 0.15824, 0.15888, 0.15725. iALS at 128 factors, `alpha` 10 with `regularization` 1, 10,
  100: 0.08887, 0.08878, 0.08785; `alpha` 51: 0.09953, 0.09934, 0.09893; log-count input at (51, 1): 0.09927; at
  (51, 1) with 256, 512 and 1,024 factors: 0.11658, 0.13405, 0.14970. C4's pool therefore picks EASE-41K (0.15888),
  ahead of iALS at 1,024 factors (0.14970) and EASE-20K (0.13589).
- Blend of the tuned pair: $p_{IS} = 0.5$ to 1.0 give 0.17032, 0.17141, 0.17125, 0.17014, 0.16840, 0.16687 (mean
  over 5 seeds; seed SD about 0.0002); chosen $p^* = 0.6$. The published blend (0.15, 3) + (0.3, 5) at (0.8, 0.2)
  gives 0.16844, 0.0018 above its item-based ranker (HV: 0.00164).
- THEORY diagnostic (i), transfer of conditional probabilities: 0.97 billion pairs with $c_{ij} \ge 10$ in 20 bins
  (every bin above 100 hits); the weighted slope of log hit rate on log $\hat P(i \mid j)$ is 0.997, inside
  $[0.85, 1.15]$: pass.
- PARAMS diagnostic, 200 bootstrap resamples of the validation users: $q^* = 3$ in 200 of 200, $\alpha^* = 0.1$ in
  186 and 0.15 in 14 (all within 0.05): stable, PARAMS 2 on this criterion.

Verdict rule: `reproduced` when C4 is non-inferior or superior and C1 (at least five of its six rows, the row rule
fixed now), C2, C3 and C5 match; `not-reproduced` when C4 is contradicted or no target matches; `partly-reproduced` in
every remaining case, that is C4 non-inferior, superior or inconclusive with some other target missing, and C4
inconclusive with every other target matching. A contradicted C4
with matching C1 and C2 is recorded as "the 2012 result reproduces and a modern baseline overtakes it": the verified
BASE is then 0 and the elegance verdict "simplification".

**Official test users (pod run, 2026-12-17).** mAP@500 per arm on the validation users (in-sample for tuned arms), on
E1's 20,000-user sample and on all 100,000 test users (E3), with E3's proxy metrics (`results/e1_arms.csv`,
`results/e3_arms.csv`; the calibrated arms from A5). Each arm's configuration was chosen on validation.

| Arm | Configuration | Validation | E1 | E3 | P@10 | R@500 | nDCG@500 | MRR |
|---|---|---|---|---|---|---|---|---|
| Popularity | none | 0.02225 | 0.02282 | 0.02320 | 0.0371 | 0.2016 | 0.0980 | 0.1123 |
| IS, tuned | $(0.1, 3)$ | 0.16687 | 0.16679 | 0.16820 | 0.2149 | 0.5698 | 0.3751 | 0.4805 |
| IS, published | $(0.15, 3)$ | 0.16665 | 0.16643 | 0.16789 | 0.2139 | 0.5703 | 0.3744 | 0.4762 |
| Cosine item-kNN | $(0.5, 1)$ | 0.15698 | 0.15737 | 0.15828 | 0.2062 | 0.5664 | 0.3651 | 0.4689 |
| User-kNN, tuned | $(0.7, 6)$ | 0.14708 | 0.14543 | 0.14629 | 0.1951 | 0.5037 | 0.3346 | 0.4718 |
| User-kNN, published | $(0.3, 5)$ | 0.14027 | 0.13915 | 0.13983 | 0.1860 | 0.4949 | 0.3252 | 0.4525 |
| Blend, published, uncalibrated | IS $(0.15, 3)$ + US $(0.3, 5)$ at $(0.8, 0.2)$ | 0.16844 | 0.16801 | 0.16932 | 0.2176 | 0.5735 | 0.3774 | 0.4801 |
| Blend, tuned | IS $(0.1, 3)$ + US $(0.7, 6)$ at $(0.6, 0.4)$ | 0.17141 | 0.17054 | 0.17195 | 0.2219 | 0.5794 | 0.3826 | 0.4896 |
| IS, calibrated (A5) | $(0.15, 3)$, $\theta = 0.5$ | 0.15373 | 0.15380 | 0.15443 | 0.2197 | 0.3361 | 0.2960 | 0.4900 |
| Blend, calibrated (A5) | calibrated IS + US $(0.3, 5)$ at $(0.8, 0.2)$ | 0.16161 | 0.16125 | 0.16205 | 0.2240 | 0.4426 | 0.3347 | 0.4924 |
| EASE-20K | $\lambda = 1000$ | 0.13589 | 0.13487 | 0.13603 | 0.1932 | 0.4374 | 0.3100 | 0.4615 |
| EASE-41K (A4 b) | $\lambda = 400$, float64 | 0.15888 | 0.15808 | 0.15894 | 0.2177 | 0.4837 | 0.3462 | 0.4962 |
| iALS | 256 factors, `alpha` 51, `regularization` 1, binary | 0.11658 | 0.11587 | 0.11660 | 0.1576 | 0.5280 | 0.3157 | 0.3891 |
| iALS (A6) | 512 factors, same | 0.13405 | 0.13216 | E1 only | | | | |
| iALS (A6) | 1,024 factors, same | 0.14970 | 0.14689 | E1 only | | | | |

Blends are means over seeds 1 to 5 (seed SD 0.00007 for the published blend on E3, 0.00012 on E1). One test user per
kNN arm has fewer than 500 positively scored songs and gets popularity fill; none of E1's users does.

Paired differences, $\Delta$ with its normal 95 % interval, the paired bootstrap interval (2,000 resamples) and the
per-user SD $s_\Delta$:

| Comparison | Users | $\Delta$ | 95 % interval | Bootstrap | $s_\Delta$ |
|---|---|---|---|---|---|
| C3: IS $(0.1, 3)$ minus cosine $(0.5, 1)$ | E3 | +0.00993 | [0.00945, 0.01041] | [0.00944, 0.01041] | 0.077 |
| C4: IS $(0.1, 3)$ minus EASE-41K | E3 | +0.00926 | [0.00851, 0.01002] | [0.00850, 0.01000] | 0.121 |
| C5: published blend minus IS $(0.15, 3)$ | E3 | +0.00143 | [0.00129, 0.00157] | [0.00130, 0.00156] | 0.021 |
| IS $(0.1, 3)$ minus EASE-20K | E3 | +0.03217 | [0.03129, 0.03305] | [0.03119, 0.03313] | 0.142 |
| IS $(0.1, 3)$ minus iALS 256 | E3 | +0.05160 | [0.05071, 0.05249] | [0.05066, 0.05252] | 0.144 |
| IS $(0.1, 3)$ minus iALS 512 | E1 | +0.03463 | [0.03285, 0.03642] | [0.03286, 0.03642] | 0.129 |
| IS $(0.1, 3)$ minus iALS 1,024 | E1 | +0.01990 | [0.01828, 0.02152] | [0.01830, 0.02154] | 0.117 |
| IS $(0.15, 3)$ minus EASE-41K | E3 | +0.00895 | [0.00821, 0.00969] | [0.00824, 0.00967] | 0.120 |
| published blend minus EASE-41K | E3 | +0.01038 | [0.00967, 0.01110] | [0.00972, 0.01112] | 0.115 |
| EASE-41K minus EASE-20K | E1 | +0.02320 | [0.02221, 0.02419] | [0.02227, 0.02417] | 0.072 |

The seed spread of the published blend enters C5's interval (seed SD of the difference 0.00003, above 10 % of the
user-sampling standard error 0.00007). E1's preliminary values, with C4's pool as it stood after the main run
(EASE-20K and iALS 256): C3 +0.00942 [0.00837, 0.01048], C4 +0.03192 [0.02995, 0.03388] against EASE-20K, C5 +0.00157
[0.00127, 0.00187]; the published blend's E1 level 0.16801 is C2's preliminary value.

**Author's split (E2, 20,000 of the 100,000 rebuilt HV users, 919,318 training users).** Every HV value of the source
that E2 scores lands within 0.0006 of it: IS at $\alpha = 0$ for $q = 1$ to 5 gives 0.12268, 0.16608, 0.17161,
0.17036, 0.16852 (RecSys Table 1b: 0.12224, 0.16581, 0.17144, 0.17004, 0.16830); the cosine $(0.5, 1)$ 0.16491
(0.16439); $(0.15, 3)$ 0.17716 (0.177322); US $(0.3, 5)$ 0.14094 (Table 3: 0.14098); the blend 0.17850 (0.17896). The
$q = 3$ sweep gives 0.17535, 0.17701, 0.17716, 0.17595, 0.17135, 0.16437 for $\alpha$ = 0.05 to 0.4, with its peak at
0.15 as in Figure 1a, and $\alpha = 0.5$ gives 0.16491, 0.16219, 0.15520, 0.14917, 0.14476 for $q = 1$ to 5
(`results/e2_c1.csv`, `metrics.json` key `e2`).

**Status: partly reproduced.** C1 (six of six rows), C3, C4 and C5 match, and C4 reads superior: on all 100,000 test
users the tuned item-based ranker beats the strongest baseline of the pool, EASE on Steck's 41,140 songs, by 0.0093
[0.0085, 0.0100]. C2 does not match: neither account of the winning entry reaches its private score 0.17909. The
uncalibrated blend that RecSys Table 3 calls the winning configuration scores 0.16932 on the same users, 0.0098 below;
the calibrated blend of the write-up, with the case's own estimate of the unpublished per-song statistic $h_i$ (A5),
scores 0.16205. The write-up's public score for the similarity stage reproduces to the fifth decimal (C2b) and its
calibrated public score (0.17712) does not (A5: 0.15373), so the gap sits in the calibration step, whose per-song
statistic the source never released. A blend retuned on the public users reaches 0.17195 on the test users, equal to
the second-placed entry's private score.

### Readings for the verified scorecard (computed, applied by the verified pass)

By the rules fixed in Protocol, "Diagnostics for the verified scorecard":
- **BASE**: the item-based ranker alone minus the pool's best baseline (EASE-41K) on E3 is +0.0093 [0.0085, 0.0100],
  above 0: the rule gives 2. The pool stops at 1,024 iALS factors, where iALS still gained 0.016 per doubling
  (A6).
- **THEORY**: (i) transfer slope 0.997 over 20 bins, inside $[0.85, 1.15]$: pass. (ii) The best of A2's 49 free
  exponent pairs on validation is $(a, b) = (0.15, 0.85)$, on the $\alpha$ family, a gain of 0; on E1 A2's pick
  minus IS $(0.1, 3)$ is $-0.00036$ $[-0.00059, -0.00012]$: below 0.001, pass. A3: the best top-$k$ rule (asymmetric
  weights at $\alpha = 0.1$, $k = 20$, $q = 1$) scores 0.16015 on validation, 0.0067 below $(\alpha^*, q^*)$, outside
  $\delta = 0.002$, so A3 does not support the soft-neighbourhood reading of $q$. The rule gives 1 ((i) and (ii)
  alone).
- **PARAMS**: $q^* = 3$ in 200 of 200 bootstrap resamples and $\alpha^*$ within 0.05 of 0.1 in 200 of 200: stable,
  the criterion for 2 holds.
- **COST**: one command (`run --method-only`), public data with a scripted download, dependencies pinned in `uv.lock`:
  33.5 min wall (validation sweep 4.5 min, test scoring 29.0 min) at 8 numba threads on a rented AMD EPYC 4564P
  (16 cores, 32 vCPU), with the data already downloaded and cached by earlier parts (download 24 s on the
  pod, cache build 42 s on the desktop). This meets the plan's bar, under one hour on 8 cores. The rubric's current
  anchor for 2 takes a rented CPU limited to 4 threads as the laptop's stand-in, and this run used 8 threads, so the
  4-thread time is unmeasured; it is the optional pod part `COST4=1` (Limits). Scaling linearly in threads would
  give about 67 min [inference]. The full comparison took 60.5 min locally (validation, 8 threads, loaded machine)
  plus 101.3 min on the pod at 32 threads (E1, E2, E3, A4 b, A6, the calibration statistic and the rest of
  validation).
- **UNC**: 0; the method outputs rankings.

### Ablation results

On E1's 20,000 test users unless named; "best baseline" is EASE-41K, the pool's pick (`metrics.json` key
`ablations`).
- **A1** (factorial): the cosine, the asymmetry corner and the locality corner coincide at 0.15737 (the shrunk grid,
  Limits); both exponents together give 0.16679. The computed main effects (+0.0047 each) and interaction (+0.0094)
  follow from these coinciding corners of the 16-configuration grid and carry no information on either exponent alone;
  what A1 measures is the joint move from $(0.5, 1)$ to $(0.1, 3)$, +0.0094 on E1 (C3 on E3: +0.0099).
- **A2** (free popularity exponents, 49 pairs on validation): the best pair is $(0.15, 0.85)$, on the $\alpha$
  family; the best pair off it, $(0.1, 0.95)$, scores 0.16597 against 0.16665, and the surface's ridge runs along
  $a + b$ between 1 and 1.05. On E1 the pick scores 0.16643: minus IS $(0.1, 3)$ $-0.0004$ $[-0.0006, -0.0001]$ (the
  free grid lacks $(0.1, 0.9)$), minus EASE-41K +0.0084 [0.0067, 0.0100].
- **A3** (top-$k$ neighbours per played song, $q = 1$, validation): cosine weights rise with $k$, 0.15172 at 20 to
  0.15577 at 1,000 (all neighbours: 0.15698); weights at $\alpha = 0.1$ fall with $k$, 0.16015 at 20 to 0.14502 at
  1,000, with the best at the grid's smallest $k$. On E1, $\alpha = 0.1$ with $k = 20$ minus IS $(0.1, 3)$:
  $-0.0073$ $[-0.0080, -0.0065]$, minus EASE-41K +0.0015 $[-0.0003, +0.0032]$; the cosine with $k = 1{,}000$:
  $-0.0107$ $[-0.0118, -0.0097]$ and $-0.0020$ $[-0.0036, -0.0004]$.
- **A4 (a)** (IS restricted to EASE-20K's 20,000 songs as inputs and candidates): 0.11841; minus IS $(0.1, 3)$
  $-0.0484$ $[-0.0502, -0.0466]$, minus EASE-20K $-0.0165$ $[-0.0173, -0.0156]$, minus EASE-41K $-0.0397$
  $[-0.0410, -0.0383]$. On the same head of the catalogue, EASE ranks better; the item-based edge comes from the tail.
  **A4 (b)** (EASE-41K): float64, 115.7 GB free; 0.15808 on E1, 0.15894 on E3, +0.0232 [0.0222, 0.0242] over EASE-20K
  on E1. On E3 it beats IS $(0.1, 3)$ in P@10 (0.2177 against 0.2149) and MRR (0.4962, the highest of all arms,
  against 0.4805) and trails it in R@500 (0.4837 against 0.5698).
- **A5** (calibration): $h_i$ from 50,000 training users (seed 2016), 1,191,389 positive pairs, estimates for 157,258
  songs (median 0.00035). Of these, 64,229 rest on one positive pair and 112,155 on fewer than five; 4.98 % of the
  hidden test entries fall on songs with no estimate (scored 0 as in `PredSIc`) and 12.4 % on songs whose estimate
  rests on fewer than five pairs (`run --calib-support`, computed after the results, outside the plan). Calibrated IS:
  validation 0.15373 (write-up: 0.17712 public), E1 0.15380, E3 0.15443; minus uncalibrated IS $(0.15, 3)$ on E1
  $-0.0126$ $[-0.0136, -0.0117]$. Calibrated blend: 0.16161, 0.16125, 0.16205; minus the uncalibrated blend on E1
  $-0.0068$ $[-0.0076, -0.0060]$. Against EASE-41K on E1 the point differences are $-0.0043$ and +0.0032 (no
  interval computed). Calibration lifts the top of the list (E3 P@10 0.2197 against 0.2139, MRR 0.4900 against
  0.4762) and halves its depth (R@500 0.3361 against 0.5703).
- **A6** (iALS capacity): 512 and 1,024 factors at (51, 1), validation 0.13405 and 0.14970, E1 0.13216 and 0.14689;
  IS $(0.1, 3)$ leads them by +0.0346 [0.0329, 0.0364] and +0.0199 [0.0183, 0.0215]. Gains per doubling on validation
  from 128 factors: +0.0171, +0.0175, +0.0156; over iALS 256 on E1 the point gains are +0.0163 and +0.0310. Fit times
  at 32 threads: 93 s, 126 s, 250 s, 598 s.
- **A7** (aggregation of the published pair at $(0.8, 0.2)$): stochastic 0.16801 (seed SD 0.00012), linear 0.16958,
  Borda 0.16183; linear minus stochastic +0.0016 [0.0013, 0.0019], Borda minus stochastic $-0.0062$
  $[-0.0071, -0.0053]$; point differences against EASE-41K +0.0115 (linear) and +0.0038 (Borda).
- **A8** (training users subsampled, seed 2015), 25 %, 50 % and all users: IS $(0.1, 3)$ 0.15478, 0.16211, 0.16679;
  EASE-20K 0.12853, 0.13265, 0.13487; iALS 256 0.11579, 0.11640, 0.11587; popularity 0.02280, 0.02274, 0.02282. The
  order IS, EASE-20K, iALS, popularity holds at every size; IS minus EASE-20K is +0.0263 [0.0244, 0.0281] at 25 % and
  +0.0295 [0.0275, 0.0314] at 50 %.
- **A9** (the 110,000 evaluation users' visible halves added to training): IS $(0.1, 3)$ 0.16769, +0.0009
  [0.0007, 0.0011] over the official setting; EASE-20K 0.13517; iALS 256 0.11570; same order.
- **A10** (population): E2 minus E1 for the same configuration (different users, unpaired): popularity +0.0002,
  cosine +0.0075, IS $(0.1, 3)$ +0.0102, IS $(0.15, 3)$ +0.0107, US $(0.3, 5)$ +0.0018, the blend +0.0105. Restricted
  to the 17,994 HV users with at most 106 songs: +0.0000, +0.0030, +0.0034, +0.0037, $-0.0008$, +0.0034. The longer
  histories of training users explain about two thirds of the HV-to-official gap; at a per-user AP SD near 0.2
  [assumed] each of these unpaired differences carries a standard error near 0.002.

### Post hoc runs (after the verified pass)

Labelled post hoc: approved by Axel after the verified pass of 2026-12-17 to answer two of the judge's open checks,
and kept apart from the pre-set results above. The pre-set scorecard (11/14), the verdict, the status and every target
stay as set; nothing below changes them. Stage 1 ran on a rented AMD EPYC 9575F pod on 2026-12-17 (`POSTHOC=1 bash
pod/run_on_pod.sh` with no 4,096-factor seeds; archive pulled 19:32, parts `cost4`, `ials_xl_tune`,
`ials_xl_f2048_s2012` to `s2014`, `ials_xl_report_2048` all with status `.done`, run logs in `data/posthoc/out/`).
Stage 2 ran one seed of iALS at 4,096 factors on 2026-12-20 after Axel chose one seed over three (same pod class,
`POSTHOC=1 XL4096_SEEDS=2012 XL4096_TIMEOUT=6h TAG=_xl4096 bash pod/run_on_pod.sh`, stage 1 parts skipped as done,
parts `fetch`, `ials_xl_f4096_s2012` and `ials_xl_report` with status `.done`, logs in `data/posthoc/out_xl4096/`,
2.15 USD). Numbers below come from `results/method_only_threads4.json`, `results/posthoc_ials_xl.json` and the
derived `results/posthoc_summary.json`.

Rules fixed before the runs:
- **COST at 4 threads** (part `cost4`): `run --method-only` with numba, BLAS and OpenMP at 4 threads, first and alone
  on the pod, with the download and the cache build inside the timed command (recorded as `wall_s_fetch` and
  `wall_s_load`).
- **iALS at 2,048 and 4,096 factors** (module `posthoc`): at 512 factors on the 10,000 validation users, `alpha` over
  51, 100, 200 at `regularization` 1, doubled past the top while the top wins (at most twice), then `regularization`
  over 0.1, 0.3, 1, 3 at that `alpha`, extended by a factor 3 past a winning end (at most twice). The chosen pair is
  reused at 2,048 and 4,096 factors with seeds 2012, 2013 and 2014; each fit is scored on the validation users and on
  all 100,000 test users, and IS $(0.1, 3)$ minus the seed-averaged iALS gets the paired interval and C4's reading.
  Users are folded in by the exact user step in float64 through the Woodbury identity (`ials.fold_in_exact`, tested
  against the closed form), since the per-user Cholesky of order 4,096 that `implicit` uses would dominate; `implicit`
  computes its Gram products with numpy's BLAS threaded and keeps its per-row BLAS at one thread. The first tuning fit
  repeats the pre-set 512-factor configuration (`alpha` 51, `regularization` 1, seed 2012; validation 0.13405) as a
  check of the new path.
- **Reading**: a post hoc iALS that beats EASE-41K on validation becomes the best baseline of a post hoc C4 reading,
  reported beside the pre-set C4.

**Post hoc results (stage 1).**
- **Path check**: the first tuning fit (512 factors, `alpha` 51, `regularization` 1) gives validation 0.134053 against
  the pre-set 0.134052.
- **COST at 4 threads**: the method-only run took 5,983.3 s = **99.7 min** wall at 4 numba threads on an AMD EPYC
  9575F (128 vCPU visible, 353.7 GB free RAM), as the first and only job on the pod: download 26.1 s, cache build
  12.8 s, validation sweep 648.6 s, test scoring 5,295.8 s (99.1 min without download and cache). Every score matches
  the 8-thread run of 33.5 min (2,007.7 s) on the AMD EPYC 4564P: IS $(0.1, 3)$ 0.16820, blend 0.16932, C5 +0.00143
  [0.00129, 0.00157], same 16-configuration grid and the same validation-best pair. The 4-thread run took 2.98 times the
  8-thread wall time (the validation sweep 2.40 times) on a newer CPU, a ratio above the 2 that linear scaling gives;
  the cause is unmeasured (the pod's neighbours are unknown) [inference].
- **iALS at 512 factors, retuned** (10 fits of about 175 s each, validation users): `alpha` 51, 100, 200, 400, 800 at
  `regularization` 1 gives 0.13405, 0.14072, 0.14624, 0.14855, 0.14519; at `alpha` 400, `regularization` 0.1, 0.3, 1,
  3, 9, 27 gives 0.14405, 0.14616, 0.14855, 0.14947, 0.14980, 0.14889. The rule's extensions fired as written: `alpha`
  doubled twice (the top moved from 200 to 400, then 800 lost) and `regularization` tripled twice (the top moved from
  3 to 9, then 27 lost). Chosen: **`alpha` 400, `regularization` 9**, validation 0.14980, +0.01574 over the pre-set
  (51, 1). The optimum lies above 1, so the values below 1 (0.1, 0.3) only bracket it.
- **iALS at 2,048 factors** (`alpha` 400, `regularization` 9, three seeds; fit 771 to 844 s and scoring about 145 s per
  seed at 32 threads, peak 17.5 GB): validation 0.16722, 0.16711, 0.16727 (mean 0.16720); E3 0.16684, 0.16696,
  0.16676 (mean 0.16685, seed SD 0.00006).
- **IS $(0.1, 3)$ minus iALS 2,048 on E3** (IS 0.16820): per seed +0.00136, +0.00125, +0.00145 (point values; the
  per-user vectors stayed on the pod, so no per-seed interval exists; seed SD of 0.00006 against a pooled interval
  half-width of 0.00058 places each seed's interval about that wide [inference]). Pooled over the seed-averaged iALS
  and the 100,000 paired users: **+0.00135 [0.00077, 0.00193]** (bootstrap [0.00079, 0.00190], per-user SD 0.091).
- **Trend, validation mAP@500 of iALS by factors**: 256: 0.11658; 1,024: 0.14970 (both at the pre-set (51, 1)); 512
  retuned: 0.14980; 2,048 retuned: 0.16720 (see `results/posthoc_summary.json` `trend_val`). At the pre-set (51, 1)
  the doublings from 256 gave +0.0175 and +0.0156. From 512 to 2,048 at the retuned pair the two doublings together
  give +0.0174, +0.0087 per doubling on average. Retuning at 512 factors alone raised validation by +0.0157, the size
  of one pre-set doubling. No retuned 1,024-factor fit exists, so the split of the +0.0174 between the two doublings
  is unmeasured. The curve is still rising at 2,048 factors; the per-doubling gain is about half of the pre-set one
  [inference from three configurations of two kinds].
- **Validation against test**: on the 10,000 validation users iALS 2,048 (0.16720) is ahead of IS $(0.1, 3)$ (0.16687)
  by +0.00033 (no interval computed); on the 100,000 test users IS is ahead by +0.00135. From validation to E3 IS
  moves by +0.00133 and iALS by $-0.00035$.

**Readings recorded for the judge (post hoc, beside the pre-set ones).**
- **C4, post hoc pool**: iALS 2,048 (validation 0.16720) beats EASE-41K (0.15888) on validation and becomes the best
  baseline of the post hoc pool. Under C4's rule ($\delta = 0.002$) the lower end of the interval, 0.00077, lies above
  0: the reading stays **superior**, with a margin of 0.0014 against 0.0093 for EASE-41K. The pre-set C4 stays
  +0.00926 [0.00851, 0.01002] against EASE-41K.
- **BASE**: the pre-set rule (interval above 0 against the pool's best baseline) was scored on the pool of EASE-20K,
  EASE-41K and iALS up to 1,024 factors and gives 2; the post hoc pool gives the same reading (interval above 0). The
  judge's alternative condition, that iALS has plateaued, is unmet: validation still gains about 0.009 per doubling
  at 2,048 factors, and iALS leads on validation. The alternative BASE 1 stays recorded beside the pre-set 2.
- **COST under Axel's rule** (a rented CPU limited to 4 threads counts as laptop-class when the hardware is named;
  hardware named: AMD EPYC 9575F, 4 numba threads): 99.7 min against the one-hour anchor. The anchor for COST 2 is
  missed, so under that reading COST is 1, which is the judge's alternative reading (9/14, elegant). The pre-set
  COST 2 stands on the plan's 8-core bar (33.5 min at 8 threads). The 4-thread timing therefore confirms the
  alternative reading and leaves the pre-set score unchanged.
- **Stage 2 recommendation** (for the Lead to put to Axel): the evidence says a 4,096-factor fit is likely to close or
  invert the E3 gap. The gap is 0.00135; iALS gains about 0.009 per doubling on validation between 512 and 2,048
  factors, and even a gain per doubling halved again at 4,096 would be 0.003 to 0.005, above 0.00135 [inference]. Neither outcome
  changes a band: every reading so far (11/14, 9/14) is elegant, and the BASE alternative of 1 already holds because
  iALS has not plateaued. The seed SD of 0.00006 is 20 times smaller than the gap, so three seeds add little. If Axel
  wants the plateau question answered, run one seed at 4,096 factors (`POSTHOC=1 XL4096_SEEDS=2012 bash
  pod/run_on_pod.sh` with the stage 1 files of `data/posthoc/out/status/` restored on the pod, so that `cost4` and the
  tuning are skipped; 2 to 8 h, about a third of the 7 to 27 USD quoted for three seeds); the full three-seed stage 2
  adds cost for a spread that stage 1 already shows to be small.

**Post hoc results (stage 2, one seed at 4,096 factors).**
- **iALS at 4,096 factors** (`alpha` 400, `regularization` 9 from the 512-factor tuning, seed 2012; fit 5,927 s at 32
  threads on an AMD EPYC 9575F, scoring about 200 s, peak 35.3 GB): validation 0.16144, E3 0.16132. Both sit below
  the 2,048-factor fits (validation 0.16720, E3 0.16685): the doubling from 2,048 to 4,096 factors lost 0.0058 on
  validation instead of gaining.
- **IS $(0.1, 3)$ minus iALS 4,096 on E3**: **+0.00689 [0.00626, 0.00751]** (bootstrap [0.00628, 0.00748], 100,000
  paired users, one seed). C4's reading against it is superior. The post hoc pool's best baseline stays iALS 2,048
  (validation 0.16720 against 0.16144 at 4,096 and 0.15888 for EASE-41K), so the post hoc C4 and BASE readings of
  stage 1 stand.
- **Against the stage 2 recommendation**: the recommendation expected a 4,096-factor fit to close or invert the E3
  gap; with `regularization` held at the value tuned for 512 factors it widened it. The plateau question stays open:
  the drop fits a model that is over-parameterised for its regularisation at 4,096 factors as well as a true plateau,
  and only a fit with `regularization` re-tuned at 4,096 factors separates the two [inference]. The pre-set scorecard
  (11/14), the verdict and the alternative BASE 1 reading stay as recorded.

## Reproduction

Status: partly reproduced (2026-12-17). Code built and tested (28 pytest tests passed locally and on the pod; a 29th,
for the post hoc runs' exact fold-in, passes locally); the timing check and the validation tuning of the item-based
ranker, the user-based ranker and the blend ran locally; every other part ran on a rented CPU pod with
`pod/run_on_pod.sh` (run logs under "Project and commands", results under Results).

### Data

Two files from the Million Song Dataset site, fetched over plain HTTP (the site refused HTTPS connections on port 443 on
2026-12-16, so the sha256 check carries the integrity). Both training URLs serve the same file (same ETag
`1e869964-4b473c7502640`, same size, Last-Modified 2011-12-19); the fetch script tries the first and falls back to the
mirror.

| File | URL | Bytes | sha256 | Use |
|---|---|---|---|---|
| `train_triplets.txt.zip` (one member, `train_triplets.txt`, 3,001,659,271 bytes, tab-separated user, song, play count) | http://millionsongdataset.com/sites/default/files/challenge/train_triplets.txt.zip; mirror http://labrosa.ee.columbia.edu/~dpwe/tmp/train_triplets.txt.zip | 512,137,572 | `307d95b69a8c7aa6dca3e2c078dd0493828991e1861caa3ee7680cb4ee6210e9` | training histories |
| `EvalDataYear1MSDWebsite.zip` (members `year1_valid_triplets_visible.txt` 8,132,618 bytes, `year1_valid_triplets_hidden.txt` 8,436,703, `year1_test_triplets_visible.txt` 81,917,216, `year1_test_triplets_hidden.txt` 84,929,703; Last-Modified 2012-08-23) | http://millionsongdataset.com/sites/default/files/challenge/EvalDataYear1MSDWebsite.zip | 37,077,317 | `054e4a05e4ad0be391b86c3d47118a27eecc3b7117e3b0f51748142ec84d88ea` | validation and test users |

**Licence.** The Taste Profile page states the licensing is "Same as the Echo Nest API license", and the MSD FAQ
applies it to the dataset: "The Echo Nest data is released under the same terms of use as their API ... Put simply, if
you are a researcher and want to publish results on the dataset, you are fine." The Echo Nest terms (archived
2012-08-14) and ground rules (archived 2012-10-17) allow non-commercial use with attribution and forbid sublicensing or
redistribution; the Kaggle rules add "All data is at least available for strictly non-commercial research purposes.
(Academics, you're fine)." The case is non-commercial research; the files stay in the git-ignored `data/`; the write-up
cites Bertin-Mahieux et al. (2011) and The Echo Nest as the MSD asks. The Echo Nest was absorbed by Spotify and its
developer site no longer resolves; the terms are read from the Internet Archive. Aiolli's code is GPL v3 and asks that
results produced with it acknowledge RecSys 2013; the case ports its logic and cites it.

**Cleaning**, in code, each step logged with counts:
- Read the four evaluation files and the training file with pyarrow (all fields as text, play count as integer); build
  one song index over all files (386,213 songs) and a user index per split.
- No row is dropped: the screen found no duplicate (user, song) pair in any file, no empty field, and no overlap
  between a user's visible and hidden halves or between training and evaluation users. The fetch and clean steps assert
  these facts and stop if one fails.
- The 1,667 songs that occur only in evaluation files have no training listener; every arm leaves them out of its
  candidates, and the hidden entries they hold (0.06 %) count as misses for every arm.
- Play counts are kept for the log-count variant of iALS; every other arm binarises.

### Screen (run before any model, 2026-12-16)

A throwaway script (deleted afterwards) downloaded both files, checked their sizes and hashes and counted; no method
was scored.
- **Training file**: 48,373,586 triplets, 1,019,318 users, 384,546 songs, no duplicate pairs. Play count 1 in 59.4 %
  of triplets (median 1, 90th percentile 6, 99th 24, maximum 9,667). Songs per user: minimum 10, median 27, mean
  47.457, maximum 4,400; listeners per song: minimum 1, median 13, mean 125.794, maximum 110,479, the values of
  Aiolli's statistics table (RecSys Section 5.1, which lists a minimum of 0). Quantiles of history length: 10 % 12,
  25 % 16, 50 % 27, 75 % 55, 90 % 105, 99 % 284; 67 users have 1,000 songs or more.
- **Evaluation files**: validation 10,000 users, 131,039 visible and 135,938 hidden entries; test 100,000 users,
  1,319,894 visible and 1,368,430 hidden. Users are disjoint from training users; visible and hidden halves are disjoint;
  every hidden half equals its visible half in size or exceeds it by one song (validation 5,101 and 4,899 users; test
  51,464 and 48,536), so the halves split each history at $\lceil n/2 \rceil$ hidden songs. Total history per test user:
  10 to 106 songs (validation 10 to 100), quantiles 10 % 11, 25 % 14, 50 % 22, 75 % 35, 90 % 51, 99 % 77, mean 26.9;
  visible halves 5 to 53 songs, median 11, mean 13.2. No user has more than 500 hidden songs, so $n_u = \lvert H_u\rvert$
  for every evaluation user.
- **Population difference**: the evaluation users are shorter-history users than the training users even below the
  same cap: among training users with at most 106 songs (90.2 % of them) the median is 24 and the mean 32.9, against 22
  and 26.9 for test users. The author's HV split, drawn from training users, has the uncapped distribution (mean 47.5).
- **Cold songs**: 386,213 songs over all files, 1,667 without a training listener; hidden entries with such a song:
  0.060 % (test), 0.061 % (validation).
- **Popularity coverage** of hidden test entries by the most popular training songs: top 5,000 45.8 %, 10,000 57.7 %,
  20,000 70.2 %, 30,000 77.2 %, 50,000 85.3 %, 100,000 93.4 % (validation within 0.003 of these). McFee et al. found
  "nearly 60%" for the top 10,000. Songs with at least 200 training listeners: 41,140, exactly the item count of the MSD
  benchmark used by Steck and Rendle et al.; they hold 82.3 % of hidden test entries. Test users with no visible song in
  the top 20,000: 1,038 of 100,000; visible songs inside the top 20,000: 9.27 per user on average (70 %).
- **Compute screen** (counts of work, no scores): with $s_j = \sum_{v \in U(j)} \lvert I(v)\rvert$, an exact
  item-based or user-based score for one evaluation user touches $\sum_{j \in V_u} s_j$ co-occurrence counters, on
  average $7.2 \times 10^6$ per test user; the user-overlap step of the user-based score needs
  $\sum_{j\in V_u} n_j = 8.5 \times 10^4$. Materialising the co-occurrence rows of the 9,300 songs seen by 1,000 test
  users gave 369 million nonzeros (2.96 GB as float32 values and int32 indices) in 60 s with single-threaded scipy;
  the union of visible songs is 49,154 songs for 10,000 users, 73,182 for 20,000 and 156,491 for all 100,000. The rows
  cannot all be held in memory, so the scoring runs per user over inverted lists. Gram work $\sum_v \lvert I(v)\cap
  N\rvert^2$ for EASE: $1.67 \times 10^9$ for the top 10,000 songs, $2.56 \times 10^9$ for 20,000, $3.19 \times 10^9$
  for 30,000; the top 20,000 hold 67.6 % of training triplets.

### Protocol

Three experiments. Training statistics always come from training users only (Aiolli's code builds its song-to-users
map from `train_triplets.txt` alone); an evaluation user's visible half is only a query, and its hidden half is read only
by the metric. Every seeded draw starts from a fixed order: users, and a user's songs, in order of first appearance in
the file that lists them.

**E1, official split, one-hour main comparison (C2b; C3, C4, C5 preliminary).**
- Training: all 1,019,318 training users. Tuning: the 10,000 official validation users. Test: a uniform sample of
  20,000 of the 100,000 official test users (numpy `default_rng(2012)`, a permutation of the test users in order of
  first appearance in `year1_test_triplets_visible.txt`, the first 20,000).
- Arms and tuning as in Baselines: IS grid of 66 configurations; user-kNN grid of 9; blend weights
  $p_{IS} \in \{0.5, 0.6, \dots, 1.0\}$ for the tuned pair, 5 seeds each; EASE-20K 6 values of $\lambda$; iALS 8
  configurations; popularity and cosine fixed. Each arm's configuration with the highest validation mAP is carried to
  the test users, together with the published configurations: IS $(0.15, 3)$, US $(0.3, 5)$, the blend $(0.8, 0.2)$.
- On the test sample: every chosen arm, the published configurations, and the 2 by 2 factorial of A1.

**E2, rebuild of the author's split HV (C1).**
- From the 1,019,318 training users draw 100,000 (seed 2013, users in order of first appearance in
  `train_triplets.txt`); shuffle each one's songs (seed 2013) and hide $\lceil n/2\rceil$ of them, as the official
  split does; the other 919,318 users are the HV training set ("about 900K users of training", RecSys Section 5).
  Score a uniform sample of 20,000 of the 100,000 HV users (seed 2014).
- Fixed published configurations only, no tuning: popularity; IS at $\alpha = 0$ and $\alpha = 0.5$ for
  $q = 1, \dots, 5$; IS at $q = 3$ for $\alpha \in \{0.05, 0.1, 0.15, 0.2, 0.3, 0.4\}$ (Figure 1a); US $(0.3, 5)$; the
  blend $(0.8, 0.2)$ with 5 seeds. Users with more than 500 hidden songs can occur here (67 training users have 1,000
  songs or more) and are normalised by 500.
- The E2 minus E1 difference for the same configuration measures the population effect (A10).

**E3, all 100,000 official test users (C2, and C3, C4, C5 at full power; about 30 minutes more, after the verdict-pass
baselines).**
- First, on the validation users: A4 (b) (EASE-41K) and A6 (iALS at 512 and 1,024 factors), which complete C4's
  baseline pool, and A5's $h_i$, which the calibrated blend needs.
- Then, on every test user: the configurations chosen in E1, unchanged; the published ones (IS $(0.15, 3)$, US
  $(0.3, 5)$, the uncalibrated blend $(0.8, 0.2)$); A5's calibrated blend (C2's second account); and the pool's chosen
  baseline (C4). E3 belongs to the planned reproduction; C2 to C5 are read on it.

**Exact scoring.** Items and users are scored without truncation of neighbourhoods, as in the source:
- Item-based, for user $u$: for each $j \in V_u$ with $n_j \ge 1$, accumulate $c_{ij}$ for every $i$ by walking
  $v \in U(j)$ and $i \in I(v)$ into a per-thread integer counter, then for each touched $i$ add
  $(c_{ij} / (n_i^{\alpha} n_j^{1-\alpha}))^q$ to the score array of every configuration in the grid, then reset the
  touched counters. One walk serves all 66 configurations.
- User-based, for user $u$: accumulate overlaps $\lvert V_u \cap I(v)\rvert$ by walking $j \in V_u$, $v \in U(j)$;
  then for each touched $v$ add $w_{uv}^{q_U}$ to the score of every $i \in I(v)$.
- Both run in numba, parallel over users (`prange`), with the training matrix as CSR (user to songs) and CSC (song to
  users). The top 500 per configuration come from a partial sort with the tie rule (score, then training popularity,
  then song index). If fewer than 500 songs have a positive score, the list is filled by popularity; the run counts
  such users per arm (Aiolli's code fills them in arbitrary dictionary order, a difference of at most these users).
- Stochastic aggregation: item-based and user-based lists of 1,000 songs each (so no list runs out), one
  `numpy.random.Generator` per user seeded from (seed, user index), draws as in `SReco.GetStochasticRec`.
- Before the grids, the run times 200 validation users; if the projected E1 plus E2 time exceeds 90 minutes it shrinks
  the IS grid to the source's own sweep (16 configurations: $q = 1, \dots, 5$ at $\alpha \in \{0, 0.5\}$ and the
  $\alpha$ sweep at $q = 3$) and records the change in `results/`.

**Baseline details.**
- EASE-20K: $N$ = the 20,000 songs with the most training listeners (ties by index); $G = X_N^\top X_N$ accumulated as
  a dense float64 array over blocks of 50,000 users; $\hat P = (G + \lambda I)^{-1}$ through a Cholesky
  factorisation; $\hat B_{ij} = -\hat P_{ij} / \hat P_{jj}$ off the diagonal, 0 on it. Scores $x_{u,N} \hat B$ for the
  visible songs inside $N$; candidates are the songs of $N$; a user with no visible song in $N$ (1,038 test users)
  gets popularity order within $N$.
- iALS: `implicit.cpu.als.AlternatingLeastSquares(factors, regularization, alpha, iterations=15, use_cg=True,
  random_state=2012)` on the training matrix; evaluation users folded in by the exact user step given the item
  factors, $x_u = (Y^\top C_u Y + \lambda I)^{-1} Y^\top C_u p_u$ (`recalculate_user=True`); scores over all 384,546
  training songs.

**Diagnostics for the verified scorecard** (thresholds fixed now):
- THEORY, (i) transfer of conditional probabilities: on the validation users, over pairs ($j \in V_u$, $i \notin V_u$)
  with $n_i, n_j \ge 50$ and $c_{ij} \ge 10$ (relative error of $\hat P(i \mid j)$ below a third), bin
  $\hat P(i \mid j)$ from training users into 20 log-spaced bins, compute the rate at which $i \in H_u$, drop bins with
  fewer than 100 hits, and fit log rate on log $\hat P(i \mid j)$ by least squares weighted by pair counts; the slope
  lies in $[0.85, 1.15]$ (proportional transfer; the level differs by the half split and the shorter histories). The
  bin counts come from the item-based walk itself, so the check adds no pass over the data. (ii) The product form:
  ablation A2's free exponents improve on the one-parameter $\alpha$ by less than 0.001 on the test sample. Both pass
  and A3 supports the soft-neighbourhood reading of $q$ (a top-$k$ rule within the C4 margin $\delta$ of
  $(\alpha^*, q^*)$ on validation): THEORY 2; (i) and (ii) alone keep THEORY at 1.
- PARAMS: 200 bootstrap resamples of the validation users, each re-selecting $(\alpha^*, q^*)$ on the grid; stable
  when $q^*$ equals the full-sample value in at least 80 % of resamples and $\alpha^*$ lies within 0.05 of it in at
  least 80 %. Stable: PARAMS 2.
- COST: one command reproduces the method's judged result (fetch, the IS grid on the validation users,
  IS $(\alpha^*, q^*)$ and the published blend on all 100,000 test users) in under one hour on 8 cores: COST 2; the full
  comparison's time (E1, E2, E3, A4 b, A6) is reported beside it.
- UNC stays 0: the method outputs rankings; the intervals above describe evaluation uncertainty.

### Ablations: one per competing explanation

Each reports two paired differences with the C4 interval on the E1 test sample, unless it names another set: the arm
minus the arm it modifies, and the arm minus the best baseline; times are estimates for 8 threads.

| # | Explanation | Arm | Time |
|---|---|---|---|
| A0 | The 2012 margin is noise | none: the $[0, 1]$ bound under BASE and the E3 intervals | none |
| A1 | One of asymmetry or locality does all the work | 2 by 2 factorial on the test sample: $(0.5, 1)$, $(\alpha^*_{q=1}, 1)$, $(0.5, q^*_{\alpha=0.5})$, $(\alpha^*, q^*)$, each corner tuned on validation within its row or column of the grid; main effects and interaction | in the main run |
| A2 | The probability product form is incidental; any popularity correction does as well | free exponents $\hat r_{ui} = n_i^{-a q^*}\sum_{j \in V_u} n_j^{-b q^*} c_{ij}^{q^*}$ with $a \in \{0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5\}$ and $b \in \{0.5, 0.7, 0.85, 0.95, 1, 1.15, 1.3\}$ (49 configurations, the $\alpha$ family being $a + b = 1$), tuned on validation | 8 min |
| A3 | The locality exponent is a soft neighbourhood size | top-$k$ neighbours per played song ($k \in \{20, 50, 100, 200, 500, 1000\}$) with $q = 1$, for the cosine and for $\alpha^*$, tuned on validation | 6 min |
| A4 | The edge over EASE is reach into the long tail (EASE-20K covers 70.2 % of hidden entries) | (a) IS restricted to the 20,000 songs of EASE-20K as inputs and candidates; (b) EASE-41K on the 41,140 songs with at least 200 listeners, float32, Gram accumulated over the same 50,000-user blocks, $\lambda \in \{150, 400, 1000\}$, about 14 GB peak, run on the 32 GB desktop with `--full-test`; it joins C4's baseline pool | (a) 4 min; (b) 25 min |
| A5 | Calibration, undocumented in the papers, explains the write-up's leaderboard gain | `PredSIc` as above; $h_i$ from 50,000 training users (seed 2016) split like E2, each user's own rows removed from the counts ($c_{ij} - 1$, $n_i - 1$ for its songs); songs without an estimate score 0 as in the code; calibrated IS and calibrated blend on validation (reference 0.17712 public, write-up) and test (reference 0.17909); $h_i$ runs with `--full-test` and the calibrated blend is also scored in E3 for C2 | 10 min |
| A6 | Matrix factorisation lacks capacity at 256 factors | iALS at 512 and 1,024 factors with the best `alpha` and `regularization`, both in C4's baseline pool and run with `--full-test`; Rendle et al.'s 8,192 factors with $\nu = 1$ stay a published reference (Table 4, on the Liang et al. protocol, context only) | 40 to 90 min |
| A7 | The aggregation rule matters | Borda and linear aggregation (RecSys Sections 4.3.2, 4.3.3) of the published pair at $(0.8, 0.2)$; seed spread of the stochastic rule | 3 min |
| A8 | Subsampling training users would change the ranking of arms | popularity, IS $(\alpha^*, q^*)$, EASE-20K and the best iALS retrained on 25 % and 50 % of training users (seed 2015), scored on the E1 test sample; the ordering of arms and the $\Delta$ of C4 at each size | 25 min |
| A9 | Using evaluation users' visible halves as training data (allowed on Kaggle) changes the result | IS, EASE-20K and the best iALS with all 110,000 visible halves added to the training matrix | 15 min |
| A10 | The author's split is easier than the official one | the E2 minus E1 level for each shared configuration; E2 restricted to HV users with at most 106 songs | none extra |

Reading: C4 takes its best baseline from the pool under Results (EASE-20K, EASE-41K, iALS up to 1,024 factors); A1 and
A2 say whether the gain is the asymmetry, the locality, or a popularity correction any form would give; A5 and A7
settle the conflict over the winning entry; A8 says whether a cheaper rerun on fewer training users keeps the
conclusions.

### Tests (pytest, before the full run)

Synthetic data come from generators of known structure, from families different from every arm.
- **Metric**: hidden $\{a, b\}$ and ranking $[a, x, b]$ give $\mathrm{AP} = (1/1 + 2/3)/2 = 0.8333$; no hit gives 0;
  600 hidden songs with all 500 slots hits give 1 (normalisation by $\min(\tau, \lvert H\rvert)$); equality to a port of
  Aiolli's `AP` and `mAP` on random inputs to $10^{-12}$.
- **Similarity**: $w_{ij}$ equals the set formula on random binary matrices; $\alpha = 1/2$ gives the cosine,
  $\alpha = 0$ gives $c_{ij}/n_j$. The U2 example: songs $r$ (rare) and $p$ (popular) in a toy catalogue where $p$ is
  the only song every listener of $r$ also played; for a user who played only $r$, $p$ ranks first at $\alpha = 0$ for
  every $q$, and its weight is $(n_r/n_p)^{\alpha}$, which shrinks as $\alpha$ grows.
- **Exact scoring**: the numba item-based and user-based scores and top-500 lists equal a brute-force port of
  `PredSI` and `PredSU` (Python sets) on random data (300 users, 80 songs) for $\alpha \in \{0, 0.15, 0.5, 1\}$ and
  $q \in \{1, 3, 5\}$, with the tie rule; the leave-own-user-out variant of A5 equals the brute force on the data with
  that user deleted.
- **Aggregation**: $p = (1, 0)$ returns the item-based list; output length 500, no duplicate, no visible song; on two
  disjoint lists, the share of the first 500 positions from list 1 is $0.8 \pm 0.02$ over 2,000 users; a fixed seed
  reproduces the lists.
- **EASE**: on a random $200 \times 40$ binary matrix, $\hat B$ has a zero diagonal and each column equals the ridge
  regression of $x_j$ on the other columns with penalty $\lambda$, to $10^{-8}$.
- **iALS fold-in**: the folded-in user vector equals the closed form computed with numpy in float64 to a relative
  $10^{-3}$.
- **Popularity world** (known truth: popularity is the Bayes ranking): 2,000 songs with Zipf weights $b_i \propto
  i^{-1}$, every user's history drawn without replacement from $b$ with 10 to 100 songs (sizes from a negative binomial
  shifted by 10, mean 27, capped at 100), 20,000 training and 2,000 test users split at $\lceil n/2\rceil$. No
  personalised arm (IS, US, blend, EASE, iALS) beats popularity's mAP by more than 3 standard errors.
- **Taste clusters** (known truth: the generating posterior): 20 clusters with song preferences
  $\pi_{k,i} \propto b_i \exp(1.5\, z_{k,i})$, $z_{k,i} \sim N(0, 1)$, a uniform cluster per user, histories as above.
  The oracle ranks by $\sum_k p(k \mid V_u)\, \pi_{k,i}$, the posterior over clusters taken from the multinomial
  likelihood of the visible songs (an approximation for draws without replacement). Checks: no arm
  beats the oracle by more than 3 standard errors (a leakage detector); IS $(\alpha^*, q^*)$ beats popularity by more
  than 5 standard errors; IS mAP rises from 5,000 to 40,000 training users.
- **No leakage**: changing a test user's hidden half leaves every arm's list for that user unchanged; training and
  evaluation user sets are disjoint; the E2 split hides $\lceil n/2\rceil$ songs, the halves are disjoint and their
  union is the history.
- **Data** (skipped when `data/` is absent): the screen's counts (48,373,586 triplets; 1,019,318 users; 384,546
  songs; 10,000 and 100,000 evaluation users with 131,039, 135,938, 1,319,894 and 1,368,430 entries; mean songs per
  user $48{,}373{,}586 / 1{,}019{,}318 = 47.456815$ (Aiolli prints 47.45681), asserted to $10^{-6}$) and both hashes.

### Project and commands

A uv project in this folder (Python 3.12), package `msd_item_knn_asymmetric`. Dependencies, versions checked on PyPI on
2026-12-16, all with Windows wheels for CPython 3.12: numpy 2.5.5 (numba 0.68.1 requires numpy below 2.6), scipy
1.18.1, pyarrow 26.0.1, numba 0.68.1, implicit 0.7.3, threadpoolctl 3.8.0 (BLAS threads off while numba runs),
matplotlib 3.11.2; dev: pytest 9.2.0 (pinned in `uv.lock`). Modules: `fetch`; `data` (read, index, the screen's
checks, splits, the E2 and A5 rebuilds); `knn` (numba item-based, user-based, top-$k$ neighbour, linear-blend and
popularity kernels, exact, parallel over users); `aggregate` (stochastic and Borda); `ease`; `ials`; `metrics` (AP,
proxies, paired intervals, bootstrap, the C4 reading); `run` (parts `timing`, `val`, `e1`, `e2`, `calib`, `ease41k`,
`ials_large`, `e3`, `--method-only` and `--calib-support`); `ablations`; `report` (CSV and PNG from
`results/metrics.json`); `simulate` (the test worlds); `posthoc` (the post hoc iALS runs, Results). Per-user AP
vectors stay in `data/cache/ap` for the paired statistics; `results/` holds `metrics.json`, `method_only.json`, the
CSV tables (`val_is_grid.csv`, `e1_arms.csv`, `e2_c1.csv`, `e3_arms.csv`) and `val_is_grid.png`; the pod's logs and
status files are in `out/` (git-ignored, from the archive kept in `data/pod/`).

```bash
uv sync
uv run python -m msd_item_knn_asymmetric.fetch                      # two zips into data/, sha256 checked
uv run python -m msd_item_knn_asymmetric.run                        # timing, val, e1, e2 (E1 and E2)
uv run python -m msd_item_knn_asymmetric.run --part val             # one part: timing, val, e1, e2, calib, ease41k, ials_large, e3
uv run python -m msd_item_knn_asymmetric.run --full-test            # calib, ease41k, ials_large, then E3 on all 100,000 test users
uv run python -m msd_item_knn_asymmetric.run --method-only          # COST: fetch, IS grid, IS* and the published blend on E3
uv run python -m msd_item_knn_asymmetric.run --calib-support        # A5: positive pairs behind each h_i (after calib), seconds
uv run python -m msd_item_knn_asymmetric.ablations --only A2 A3     # A2, A3, A4a, A5, A7, A8, A9, A10 (default: all)
uv run pytest                                                       # 29 tests
bash pod/run_on_pod.sh                                              # every remaining part on a Linux pod, resumable
COST4=1 bash pod/run_on_pod.sh                                      # adds --method-only at 4 threads (rubric's laptop stand-in)
POSTHOC=1 bash pod/run_on_pod.sh                                    # post hoc parts only: cost4, then iALS at 2,048 and 4,096
uv run python -m msd_item_knn_asymmetric.posthoc tune               # post hoc steps one by one: tune, fit <factors> <seed>, report
```

`--method-only` writes `results/method_only.json` and the `metrics.json` key `method_only` at 8 threads (the plan's
COST definition) and `method_only_threads<n>` at any other count.

Thread counts follow `NUMBA_NUM_THREADS` (numba and `implicit`) and `OPENBLAS_NUM_THREADS` (EASE). Each part skips the
validation steps whose results `results/metrics.json` already holds, and rebuilds the E1 per-user vectors when a later
part runs on a clean clone.

**Run log, local machine** (Ryzen 7 7700, 8 cores, 32 GB, Windows 11; shared with other agents and saturated, so every
wall time is a loaded-machine upper bound): building the data cache 42 s; `pytest` 28 passed (first run 5 min, mostly
numba compilation; with the compiled cache and 2 threads, 24 unit tests in 9 s and the 4 known-truth worlds in 38 s);
timing check 1.4 min; validation item-based sweep 16.0 min, user-based grid 9.7 min, blend tuning 34.8 min. The run
was stopped during EASE-20K, when the machine's memory commit was nearly exhausted by other jobs; since then every run
goes to the pod (Axel's rule for this shared PC: local work is limited to edits, unit tests and short smoke runs).

**Pod run** (`pod/run_on_pod.sh`): installs uv, `uv sync --frozen`, fetches and checks both zips, runs `pytest`, then
the parts `val` (EASE-20K and iALS; the rest is in `metrics.json`), `e1`, `e2`, `calib`, `ease41k` (float64 when 22 GB
are free), `ials_large`, `e3`, `method_only` (8 threads, the COST definition), and the ablations A2, A3, A4a, A5, A7,
A8, A9, A10, each under its own timeout with a status file in `out/status/`; rerunning skips finished parts. Output:
`/workspace/msd-item-knn-asymmetric_out.tgz` (`out/` and `results/`). Estimates before the run, for 16 vCPU: about 11
to 16 h.

**Run log, pod** (2026-12-17, rented by the Lead: AMD EPYC 4564P, 16 cores and 32 vCPU, 124 GB, Linux 6.8 with glibc
2.39, Python 3.12.3; 32 threads per part, 8 for `method_only`): 168.2 min wall, 3.14 USD, all
18 parts with exit code 0 (`out/progress.log`). Minutes per part: `fetch` 0.4 (both hashes match), `tests` 1.0 (28
passed), `val` 16.2 (EASE-20K 1.2, iALS 15.0), `e1` 4.7, `e2` 12.3, `calib` 5.5, `ease41k` 8.5 (float64, 115.7 GB
free), `ials_large` 18.6 (512 factors 5.0, 1,024 factors 13.6), `e3` 35.4, `method_only` 33.5, A2 6.6, A3 3.4, A4a 1.1,
A5 4.2, A7 5.5, A8 5.0, A9 5.2, A10 0.0. The two scorings of the method on E3, part `e3` at 32 threads and
`method_only` at 8, agree to every printed digit (`metrics.json` keys `e3` and `method_only`). After the archive came
back, `run --calib-support` ran locally (2 threads, 3 s; `metrics.json` key `calibration_support`).

### Compute budget

CPU only, 8 threads, 32 GB of RAM (the main run fits in 16 GB; A4 (b) needs 24 GB); estimates before any run, from the
screen's work counts at 3 to 5 ns per counter increment in numba (unmeasured, hence the timing check in Protocol):

| Step | Estimate |
|---|---|
| Read the triplets (pyarrow read 6 s in the screen) and build CSR and CSC | 2 min |
| Popularity, all splits | under 1 min |
| IS grid, 66 configurations, 10,000 validation users | 6 min |
| User-kNN grid, 9 configurations, validation | 5 min |
| Blend weights, 6 values by 5 seeds | 1 min |
| EASE-20K: Gram ($2.56 \times 10^9$ multiply-adds), 6 Cholesky inversions of order 20,000, scoring | 8 min |
| iALS: 8 trainings of 15 iterations on 48.4 million entries, fold-in, scoring over 384,546 songs | 20 min |
| E1 test sample, 20,000 users, chosen and published configurations | 5 min |
| E2, 20,000 HV users, 16 IS configurations, US, blend | 12 min |
| Intervals, bootstrap, tables, figures | 2 min |
| Main run, E1 and E2 | about 60 min |
| Method-only command (COST check: IS grid, IS $(\alpha^*, q^*)$ and the published blend on all 100,000 test users) | about 25 min after the download |
| `--full-test`: A4 (b) 25 min, A5's $h_i$ about 5 min and A6 40 to 90 min on validation, then E3 on all 100,000 test users about 30 min | about 1.7 to 2.5 h |
| Remaining ablations (A2, A3, A4 a, A5 scoring, A7 to A9; A1 and A10 come with the main run) | about 1.1 h |

**Measured** (timing check on 200 validation users, 8 threads, loaded machine): item-based grid of 66 configurations
172 ms per user, the 16-configuration sweep 72 ms, two configurations with lists of 1,000 58 ms; user-based grid of 9
68 ms, two configurations 24 ms. Projected E1 plus E2: 207 min, above the 90-minute line, so the item-based grid shrank
to the source's sweep as planned. The screen's work count was low: $\sum_{j \in V_u} s_j$ averages
$2.56 \times 10^7$ counters per validation user (the screen gave $7.2 \times 10^6$), and the per-pair work of a grid
adds to it.

**Measured on the pod** (32 threads, run log above): the method-only command 33.5 min at 8 threads against the
estimate of 25 min; E3 35.4 min against 30; EASE-41K 8.5 min against 25 (float64); iALS at 512 and 1,024 factors 18.6
min against 40 to 90; the calibration statistic 5.5 min against 5; the ablations 31.2 min against 1.1 h. EASE-20K
took 1.2 min for six values of $\lambda$ and the eight iALS configurations 15.0 min.

Peak memory in the main run: training CSR and CSC near 0.8 GB, EASE-20K 3.2 GB (plus one 50,000-user Gram block of
about $1.3 \times 10^8$ nonzeros on average, near 1.5 GB, while $G$ accumulates; two copies during inversion 6.4 GB),
iALS factors 0.7 GB at 128 factors, per-thread score arrays near 1 GB in all. With `--full-test`: EASE-41K in float32
6.8 GB per copy, about 14 GB during inversion; iALS factors 5.8 GB at 1,024 factors.

### Risks

- **Which entry won.** The paper and the write-up disagree on calibration. C2 accepts either account and records
  which one matches.
- **Inferred configuration.** The write-up's 0.16665 does not name its $(\alpha, q)$; C2b stays out of the verdict.
- **Population.** The HV rebuild draws other users than the author's draw and may split differently; the official
  users differ from both. C1's tolerance covers sampling for an author sample of at least 2,500 users, a size the
  source leaves unstated; A10 measures the population effect.
- **Strong baselines under a CPU budget.** EASE runs on 20,000 songs (70.2 % of hidden entries) in the main run and on
  41,140 (82.3 %) in A4 (b) on the 32 GB desktop; iALS stops at 256 factors in the main run and 1,024 in A6, below
  Rendle et al.'s 8,192, which stay a published reference, and `implicit` lacks their frequency-scaled
  regularisation. C4's baseline pool holds all of these arms. A C4 win over the pool leaves a stronger iALS open, and
  the write-up will say so.
- **Unmeasured timings.** The numba cost per user is an estimate; the timing check shrinks the IS grid before any test
  scoring, and the change is recorded.
- **Ties and fill.** Users with fewer than 500 positively scored songs are filled by popularity; the count per arm is
  reported.
- **Hosting.** Plain HTTP; the mirror sits under a `tmp` path; both are pinned by sha256. The data must stay out of git
  under the Echo Nest terms.
- **Private leaderboard scope.** Kaggle computed the private score on "approximately 91% of the test data"; the MSD
  challenge page puts the public board on the 10,000 validation users and the final results on the 100,000 test users,
  so 100,000 of 110,000 users (90.9 %) is the reading used for C2.

### Plan changes after independent review (before any run)

Independent plan review of 2026-12-17, applied before any method ran on the data; finding numbers are the review's.
- 1 (major): C4's best baseline is the validation winner among EASE-20K, EASE-41K (A4 b), iALS on the main grid and iALS at 512 and 1,024 factors (A6), scored on all 100,000 test users in E3; A4 (b) and A6 move into `--full-test`.
- 1 (Lead decisions): EASE-41K runs as A4 (b) on this 32 GB desktop (compute budget, peak memory and Risks updated); Rendle et al.'s 8,192-factor iALS stays a published reference.
- 2 (major): the verified BASE scores the item-based ranker alone on the rubric's noise anchors (interval above 0 gives 2, containing 0 gives 1, below 0 gives 0 and the gate); the margin sets the reproduction reading only.
- 3 (major): C1's tolerances sized for an author sample of at least 2,500 users: C1a $\pm 0.003$, C1b to C1e $\pm 0.008$, C1f unchanged at $\pm 0.006$; the Risks entry on population follows.
- 4 (minor): C2 accepts either account of the entry, the uncalibrated blend or A5's calibrated blend, both scored in E3, and records which one matched; the Calibration paragraph and the Risks entry follow.
- 5 (minor): red flag (3) moved into the open checks; BASE and the claimed score stay unchanged.
- 6 (minor): the THEORY transfer check keeps pairs with $c_{ij} \ge 10$, drops bins with fewer than 100 hits and weights the slope fit by pair counts; the slope band $[0.85, 1.15]$ is unchanged.
- 7 (minor): THEORY 2 also needs A3 to support the soft-neighbourhood reading of $q$.
- 8 (minor): verdict rule aligned with the skill's definitions; the review's text left an inconclusive C4 with every other target matching unassigned, and the stricter reading sends it to `partly-reproduced`, with `not-reproduced` taking precedence.
- 9 (minor): every ablation reports two paired differences, the arm minus the arm it modifies and the arm minus the best baseline.
- 10 (minor): COST 2 needs one command for the method's judged result (new `run --method-only`, about 25 min after the download, in the compute budget); the full comparison's time is reported beside it; the `run` comment marks C3 to C5 as preliminary.
- 11 (minor): the cases index row for this case is applied by the Lead.
- 12 (nit): the `implicit` weight mapping corrected to `alpha` $= (1 + \alpha_0)/\alpha_0 = 51$; the review lets the grid value 50 stay, and the stricter reading replaces it by 51 so the grid holds the literature's setting exactly.
- 13 (nit): the data test asserts the exact mean 47.456815 to $10^{-6}$.
- 14 (nit): the C4 margin renamed $\delta$; $m$ keeps the number of users.
- 15 (nit): the Screen records that Aiolli's table lists a minimum of 0 listeners per song.
- 16 (nit): every seeded draw starts from the order of first appearance in its file (Protocol, E1, E2); the stricter reading extends the rule to A5's draw of 50,000 training users, which also gets seed 2016.
- 17 (nit): the iALS fold-in test compares with float64 numpy to a relative $10^{-3}$.
- 18 (nit): the EASE Gram matrix accumulates densely over blocks of 50,000 users (EASE-41K too), and the block enters the peak-memory line.
- 19 (nit): two sentences restated as positive facts.
- Lead decision (before any run): EASE-41K is solved in float64 when it fits in memory (order 41,140: about 13.5 GB per matrix), else in float32 checked against float64 on a 5,000-song subset, with the agreement reported.

## Lessons

From the reproduction of 2026-12-17 (numbers under Results) and from the derivations of the method:
- On the 100,000 official test users, an item-based ranker with two readable exponents on co-occurrence counts,
  $(\alpha, q) = (0.1, 3)$, beats every baseline the case ran on mAP@500: EASE on the 41,140-song benchmark item set by
  0.0093 [0.0085, 0.0100], iALS at 1,024 factors by 0.020 (E1), EASE on the 20,000 most popular songs by 0.032.
  Nothing is trained; the ranking rests on counts and two numbers tuned on 10,000 users.
- The edge comes from reach into the long tail. On the same 20,000 songs as inputs and candidates, EASE beats the
  item-based ranker by 0.0165 [0.0156, 0.0173] (A4 a), and EASE-41K leads it in precision at 10 and reciprocal rank
  while recalling 48.4 % of the hidden songs in 500 positions against 57.0 %. A learned dense item model ranks the head
  of the catalogue better; co-occurrence counts over the whole catalogue win a metric that reads 500 positions deep
  when 17.7 % of the targets lie outside the 41,140-song head.
- Levels measured on a validation split carved out of training users overstate a leaderboard drawn from users with
  shorter histories. The rebuilt HV split reproduces every HV value of the source within 0.0006, and the same
  configurations score 0.010 to 0.011 lower on the official users; capping HV histories at 106 songs closes about two
  thirds of that gap (A10). The choice of configuration transfers: $(0.1, 3)$ and $(0.15, 3)$ stay within 0.0003 of
  each other on HV, validation and test users.
- The probability product $\hat P(i \mid j)^{1-\alpha}\hat P(j \mid i)^{\alpha}$ is the popularity correction the
  data select: the best of 49 free exponent pairs lies on the $\alpha$ family (A2), and conditional probabilities
  estimated on training users predict the evaluation users' hidden songs in proportion (slope 0.997).
- Within A3's grid a hard neighbourhood falls short of the locality exponent: the best top-$k$ rule at $q = 1$ sits
  0.0067 below $q = 3$ on validation, and its best $k$ is the grid's smallest (20), so a smaller $k$ could narrow the
  gap; whether $q$ acts as a soft neighbourhood size stays open.
- A per-song calibration stands or falls with its statistic. Estimated from 50,000 held-out training users, 41 % of the
  song estimates rest on one positive pair and 5 % of the hidden test entries fall on songs with none; the calibrated
  ranker then lifts precision at 10 and loses 0.0126 mAP@500 (A5). The 2012 winner's calibration file was never
  published, and neither account of the entry reaches its private score; retuning the blend's weights on the public
  users reaches the second place's score (0.17195).
- iALS gains about 0.016 mAP@500 per doubling of factors from 128 to 1,024 and has not levelled off there (A6), with
  `alpha` and `regularization` tuned at the edges of their grid (Limits): the factor count and that tuning are the
  levers a stronger baseline would pull first.
- The order of arms holds with 25 % of the training users (A8), and adding the evaluation users' visible halves to
  training moves the item-based ranker by 0.0009 (A9): cheaper reruns keep the conclusions.
- Planning statistics: per-user SDs of paired differences ran from 0.021 (a blend against its own item ranker) to 0.19
  (against popularity), 0.12 for C4, inside the planned working range of 0.10 to 0.25 for competing rankers. On 100,000
  users the standard error of any mAP@500 difference is at most 0.0032 because AP lies in $[0, 1]$, so the 2012 winning
  margin of 0.00714 is beyond noise on that bound alone.
- Compute: the screen's counter estimate was low by a factor 3.5 ($2.56 \times 10^7$ against $7.2 \times 10^6$ per
  validation user); timing 200 users before the grids caught it and shrank the grid as planned.
- Ranking by $\sum_j w_{ij}^q$ equals ranking by the $\ell_q$ norm of the user's similarity vector: the locality
  exponent moves item-based scoring from a sum of evidence toward the single strongest neighbour, with no neighbourhood
  size to tune.
- The asymmetric cosine splits one popularity correction between the candidate ($n_i^{-\alpha q}$) and the played song
  ($n_j^{-(1-\alpha)q}$); at $\alpha = 0$ it is the conditional probability of the candidate given the played song.
- Problem features that call for this pattern: binary implicit feedback; a catalogue of hundreds of thousands of items
  whose long tail holds a sizeable share of the targets; short query histories; a judged ranking metric deep enough
  (here 500 positions) to reward recall in the tail; side information (metadata) that adds little (the author and the
  21st-placed team both found so in the write-up's comments). The pattern loses ground on the head of the catalogue,
  where a learned model with negative item-item weights ranks better (A4 a; EASE-41K's lead in precision at 10).

## Limits and open checks

- The case covers the item-based ranker, the user-based ranker and their blend; the asymmetric prediction exponent
  $\beta$ (RecSys Table 2), the linear aggregation with the $\beta$ user-based ranker (Table 4) and the MovieLens
  results (Table 5) are outside the main comparison (A7 covers the aggregation rules).
- Calibration follows the released code with an unpublished statistic file; A5's $h_i$ sample is the case's choice,
  and with it the calibrated account of the entry misses C2 by 0.017.
- Mult-VAE, RecVAE and SLIM are left out; the published numbers on the Liang et al. benchmark (Steck Table 1; Rendle
  et al. Table 4) use another user set, another item set, Recall@20, Recall@50 and NDCG@100, and are cited for settings
  only.
- Comparable published numbers under this protocol: the private leaderboard levels on E3 (same users) and, in
  expectation, on E1's uniform sample; the public leaderboard levels on the validation users (in-sample for tuned arms,
  clean for fixed configurations); Aiolli's HV tables only on the E2 rebuild, within sampling error. McFee et al.'s
  baselines (cut-off $10^4$, a pre-contest split) and the Liang et al. benchmark numbers belong to other protocols and
  serve as context.
- The check that would change the verdict most lies outside the plan: iALS at Rendle et al.'s 8,192 factors with
  frequency-scaled regularisation, a published reference on another protocol (EASE-41K and iALS at 1,024 factors sit
  in C4's baseline pool). A6 found iALS still gaining 0.016 per doubling at 1,024 factors, 0.020 below the item-based
  ranker on E1, so the question stays open.
- iALS was tuned at the edges of its grid: `alpha` at the grid's maximum (51; 10 to 51 gained +0.0107 at 128 factors),
  `regularization` at its minimum (1), and the 128-factor settings reused unchanged at 256, 512 and 1,024 factors,
  with one seed (2012), 15 iterations and no frequency-scaled regularisation. Rendle et al. (Section 3.2) widen a
  search whose optimum sits on an edge and re-tune the regularisation per dimension; the post hoc runs (Results)
  extend `alpha` past 51 and `regularization` below 1 at 512 factors.

**Deviations from the plan, recorded before any test-user result.**
- The timing rule fired (projected E1 plus E2: 207 min on the loaded machine), so the item-based grid is the source's
  16-configuration sweep: $\alpha^*$ comes from $\{0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5\}$ at $q = 3$ and $q^*$
  from 1 to 5 at $\alpha \in \{0, 0.5\}$; $q = 6$ and $\alpha \in \{0.25, 0.75, 1\}$ are left out. A consequence for
  A1: the $q = 1$ row and the $\alpha = 0.5$ column both peak at the cosine $(0.5, 1)$ on validation, so two corners of
  the factorial coincide with the cosine, and A1's main effects and interaction (computed as planned) follow from the
  grid (reading corrected after the verified pass, Ablation results).
- The user-based optimum $(0.7, 6)$ sits on the edge of its grid; the grid stays as planned.
- The EASE Gram matrix is accumulated by a pair loop over users straight into one dense float32 array (exact counts)
  in place of 50,000-user sparse blocks; the peak memory is lower than the plan's.
- EASE-41K follows the Lead's rule: float64 when 22 GB are free (the pod), else float32 with the 5,000-song float64
  check stored in `metrics.json`. In a local smoke run the float32 inverse differed from float64 by $1.3 \times
  10^{-6}$ relative, with equal mAP to $10^{-7}$.
- The stochastic blend draws 1,000 uniforms per user from `numpy.random.default_rng([seed, user index])` with seeds 1
  to 5; at most 500 draws come from each list (a skip from list 1 needs a song placed from list 2), so lists of 1,000
  never run out. Borda (A7) scores lists of 1,000 with $p_k (L - \text{rank} + 1)$ and 0 for absent songs; the linear
  rule normalises each ranker's scores over the candidate songs (visible songs excluded).
- THEORY (i) bins $\log_{10} \hat P(i \mid j)$ on 20 equal bins over $[-4.05, 0]$ (the smallest value with
  $c_{ij} \ge 10$ is $\log_{10}(10/110{,}479) = -4.04$) and regresses on the bin centres. PARAMS uses resampling seed
  200; A5 draws its 50,000 users with seed 2016; E2 draws users, then each user's shuffle, from one generator seeded
  2013.
- The `implicit` fold-in uses its exact user step (`recalculate_user`, a Cholesky solve in float32), tested against a
  float64 closed form to $10^{-3}$ relative.
- Wall times: the local ones are loaded-machine upper bounds; the COST check (`--method-only`, 8 threads) runs on the
  pod.

**Deviations and notes from the runs (after the test-user results).**
- The pod was larger than planned: AMD EPYC 4564P with 32 vCPU and 124 GB (planned: 16 vCPU, 64 GB); parts ran at 32
  threads and `method_only` at 8, the plan's COST definition. The rubric's current COST anchor asks for a rented CPU
  limited to 4 threads; that time is unmeasured (open points).
- C4's pool on E1 held EASE-20K and iALS 256 only, since EASE-41K and iALS at 512 and 1,024 factors ran in later
  parts; C4 is read on E3 as planned, where the full pool picked EASE-41K, and every ablation's "minus best baseline"
  uses EASE-41K.
- A5 and A7 give their difference against EASE-41K, and A6 its gain over iALS 256, as point differences of E1 levels
  with no interval; the plan asked for paired intervals there. A8 retrains EASE-20K and iALS 256, the pool as it stood
  in the main run, so its $\Delta$ is against EASE-20K; EASE-41K was not retrained on the subsamples.
- EASE-41K ran in float64 (115.7 GB free), the first branch of the Lead's rule; the float32 check ran only in the
  smoke run.
- `implicit` warned on the pod that OpenBLAS was configured for 32 threads (its check when a model is built); fits and
  fold-ins run under `threadpool_limits(1, "blas")`, so the warning bears on wall time only.
- One E3 user per kNN arm gets popularity fill. A3's best $k$ at $\alpha = 0.1$ is the grid's smallest (20).
- `run --calib-support` (A5's support counts) was added after the results and ran locally from the cache; it reads
  the calibration split and the test users' hidden halves only.

**Open points.**
- C2's calibrated account: the author's $h_i$ file is unpublished. A statistic with more support per song (from all
  training users with their own rows removed, or shrunk toward a common value for songs with few positive pairs) would
  test whether the write-up's public gain of 0.0105 reproduces; this lies outside the plan and would be read as
  exploratory. From all 1,019,318 training users the statistic would take about 2 h on the pod at 32 threads
  [estimate from the 5.5 min for 50,000 users].
- COST at 4 threads and iALS at 2,048 factors ran as post hoc stage 1, and one seed of iALS at 4,096 factors as stage
  2 (Results, Post hoc runs). The 4,096-factor fit reused the regularisation tuned at 512 factors; a fit with the
  regularisation re-tuned at 4,096 factors (each fit about 100 min at 32 threads) stays unrun, so whether iALS has
  plateaued stays open.
- A3 with $k$ below 20 (the judge's THEORY check), the iALS seed spread at the pre-set sizes, and Rendle et al.'s
  8,192 factors with frequency-scaled regularisation stay unrun.
- Long query histories: on E2 only the kNN arms ran on HV users with more than 106 songs, so whether a sum of pairwise
  evidence loses ground to EASE there stays untested.
- The user-based optimum $(0.7, 6)$ sits on the edge of its grid; a wider grid could lift the tuned blend, which stays
  outside the verdict.

## Sources

1. Aiolli, F. (2013). Efficient top-N recommendation for very large scale binary rated datasets. RecSys 2013,
   pp. 273-280, [doi:10.1145/2507157.2507189](https://doi.org/10.1145/2507157.2507189),
   [PDF](https://www.math.unipd.it/~aiolli/PAPERS/MSD_final.pdf). Taken: the asymmetric cosine (Section 3.1, Eq. 3 to
   5), the locality (Section 3.3), calibration (Section 4.2) and aggregation (Section 4.3), the HV protocol (Section 5),
   the statistics table (Section 5.1), the metric (Section 5.2), Table 1 (popularity 0.02262; item-based and user-based
   sweeps), Figure 1 (0.177322 at $\alpha = 0.15$; 0.143551 at $\alpha = 0.6$), the calibrated values 0.181084 and
   0.16487, Tables 2 to 4, Figure 2 (private leaderboard screenshot: 0.17910, 0.17196, 0.15892, 153 teams), the claim on
   matrix factorisation (Sections 1 and 5.4).
2. Aiolli, F. (2012). A preliminary study on a recommender system for the Million Songs Dataset Challenge. PL-12
   workshop at ECAI 2012, [archived PDF](http://web.archive.org/web/20220214165151/http://www.ke.tu-darmstadt.de/events/PL-12/papers/08-aiolli.pdf).
   Taken: Eq. 1 and 2 (the similarity written as $P(j\mid i)^\alpha P(i\mid j)^{1-\alpha}$), Tables 1 to 3 (the same values
   as source 1, with no $\beta$ and no calibration).
3. Aiolli, F. (2012). MSD challenge code, [MSD_util.py, MSD_rec.py, MSD_subm_rec.py](https://www.math.unipd.it/~aiolli/CODE/MSD/),
   GPL v3. Taken: `AP` and `mAP`, `PredSI.Match` (exponent placement), `PredSIc` (calibration with $\theta = 0.5$,
   upper anchor 1, songs without an estimate at 0), `PredSU`, `SReco.GetStochasticRec`, similarity statistics from
   `train_triplets.txt` only, the example configuration $(0.15, 3)$.
4. aio (F. Aiolli) (2012). My solution to the MSD challenge, Kaggle write-up and comments,
   [link](https://www.kaggle.com/competitions/msdchallenge/writeups/aio-my-solution-to-the-msd-challenge). Taken: the
   public scores 0.16665, 0.17712 and "roughly 0.178"; the undocumented calibration; the run time ("10/15 secs" per user,
   about 4 hours per 1,000 users); the host's note that the test data were released.
5. Kaggle (2012). Million Song Dataset Challenge, [private leaderboard](https://www.kaggle.com/c/msdchallenge/leaderboard)
   (aio 0.17909, 27 entries; learner 0.17195; nohair 0.15892; Team Ubuntu 0.15694; TheMiner 0.15638; "approximately 91%
   of the test data") and [overview and evaluation](https://www.kaggle.com/competitions/msdchallenge/overview/evaluation)
   (mAP truncated at 500; the task; 2 entries per day; the non-commercial research licence note).
6. McFee, B., Bertin-Mahieux, T., Ellis, D. P. W., Lanckriet, G. R. G. (2012). The Million Song Dataset Challenge.
   WWW 2012 Companion, pp. 909-916, [doi:10.1145/2187980.2188222](https://doi.org/10.1145/2187980.2188222),
   [archived PDF](http://web.archive.org/web/20130810080813/http://www.columbia.edu:80/~tb2332/Papers/admire12.pdf).
   Taken: Eq. 1 to 4, the additional metrics (Section 4.3), the 10K/100K design (Section 6.4), Table 2 (popularity 0.026,
   same artist 0.095, BPR-MF 0.031 at cut-off $10^4$), the "nearly 60%" head share.
7. Million Song Dataset, [challenge page](http://millionsongdataset.com/challenge/) (year-1 data, the validation and
   test roles), [Taste Profile page](http://millionsongdataset.com/tasteprofile/) (counts, download links, licence line),
   [FAQ](http://millionsongdataset.com/faq/) (licensing terms). Read 2026-12-16.
8. The Echo Nest, [terms of service](http://web.archive.org/web/20120814095422/http://developer.echonest.com:80/terms)
   and [licensing ground rules](http://web.archive.org/web/20121017094147/http://developer.echonest.com:80/licensing.html),
   archived 2012. Taken: non-commercial use, attribution, no redistribution.
9. Bertin-Mahieux, T., Ellis, D. P. W., Whitman, B., Lamere, P. (2011). The Million Song Dataset. ISMIR 2011. The
   citation the dataset asks for.
10. Steck, H. (2019). Embarrassingly shallow autoencoders for sparse data. WWW 2019, pp. 3251-3257,
    [doi:10.1145/3308558.3313710](https://doi.org/10.1145/3308558.3313710), [arXiv:1905.03375](https://arxiv.org/abs/1905.03375).
    Taken: the closed form (Eq. 4, 7 and 8), the 41,140-song MSD benchmark (Section 5.1), $\lambda \approx 200$ on MSD and about
    60 % negative weights (Section 5.2), Table 1 (MSD: EASE Recall@20 0.333, Recall@50 0.428, NDCG@100 0.389; WMF
    0.211, 0.312, 0.257; Mult-VAE 0.266, 0.364, 0.316), the remark on the MSD competition (Section 4.3).
11. Rendle, S., Krichene, W., Zhang, L., Koren, Y. (2022). Revisiting the performance of iALS on item recommendation
    benchmarks. RecSys 2022, pp. 427-435, [doi:10.1145/3523227.3548486](https://doi.org/10.1145/3523227.3548486),
    [arXiv:2110.14037](https://arxiv.org/abs/2110.14037). Taken: Table 2 (MSD: $\lambda = 0.002$, $\alpha_0 = 0.02$,
    16 epochs, 8,192 dimensions, $\nu = 1$), Table 4 (iALS 0.309, 0.415, 0.368; "only one method, EASE, outperforms
    our iALS results"), Figure 2 (dimension effect), the fold-in by the closed-form user step.
12. Hu, Y., Koren, Y., Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. ICDM 2008,
    pp. 263-272, [doi:10.1109/ICDM.2008.22](https://doi.org/10.1109/ICDM.2008.22). The iALS model.
13. Liang, D., Krishnan, R. G., Hoffman, M. D., Jebara, T. (2018). Variational autoencoders for collaborative
    filtering. WWW 2018, pp. 689-698, [doi:10.1145/3178876.3186150](https://doi.org/10.1145/3178876.3186150). The MSD
    benchmark protocol used by sources 10 and 11 (cited through them).
14. Karypis, G. (2001). Evaluation of item-based top-N recommendation algorithms. CIKM 2001, pp. 247-254,
    [doi:10.1145/502585.502627](https://doi.org/10.1145/502585.502627). The conditional probability similarity (cited
    through source 1).
15. Deshpande, M., Karypis, G. (2004). Item-based top-N recommendation algorithms. ACM TOIS 22(1), 143-177,
    [doi:10.1145/963770.963776](https://doi.org/10.1145/963770.963776). The empirical popularity scaling that the
    asymmetric cosine generalises (cited through source 1).
16. Sarwar, B., Karypis, G., Konstan, J., Riedl, J. (2001). Item-based collaborative filtering recommendation
    algorithms. WWW 2001, pp. 285-295, [doi:10.1145/371920.372071](https://doi.org/10.1145/371920.372071). Cosine
    item-kNN.
17. Volkovs, M., Zemel, R. (2012). Collaborative ranking with 17 parameters. NIPS 2012, pp. 2303-2311. The
    second-placed approach (cited through source 1, Section 5.4).
18. Frederickson, B. implicit 0.7.3, [PyPI](https://pypi.org/project/implicit/), [GitHub](https://github.com/benfred/implicit).
    The iALS implementation (conjugate-gradient solver, `recalculate_user`).
