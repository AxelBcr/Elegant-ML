---
title: "Item-based nearest neighbours with an asymmetric cosine and a locality exponent, the Million Song Dataset Challenge winner, against EASE and implicit ALS on mAP@500"
slug: msd-item-knn-asymmetric
status: planned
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
score_verified: n/a
updated: 2026-12-17
---

# Item-based nearest neighbours with an asymmetric cosine and a locality exponent, the Million Song Dataset Challenge winner, against EASE and implicit ALS on mAP@500

## In one paragraph

The 2012 Million Song Dataset Challenge asked for 500 songs per user, given half of each user's listening history and
the full histories of about one million other users, and judged the lists on mAP@500 over the hidden half. Aiolli won
it (private leaderboard 0.17909 against 0.17195 for second place) with item-based nearest neighbours whose similarity
is a product of two co-listening conditional probabilities weighted by one exponent $\alpha$, raised to a locality
power $q$ and summed over the user's songs, blended with a user-based ranker that fills one list position in five. The
reproduction rebuilds the item-based ranker and the blend exactly, checks them on the official test users (whose hidden
halves are public) and on a rebuild of the author's own validation split, and adds the two baselines the source never
ran, EASE and tuned implicit ALS, each tuned on the same validation users. The lesson to be confirmed: when feedback is
binary, the catalogue large and the query histories short, two readable exponents on co-occurrence counts are the
baseline any learned model must beat on the judged ranking metric.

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

## Results

All cells are pending; the tolerances below were fixed before any method was run on these data and revised once, still
before any run, after the independent plan review (end of Reproduction).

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
| C1a | mAP@500, popularity, E2 (HV rebuild) | 0.02262 (RecSys Table 1a; PL-12 Table 1) | pending | 0.0196 to 0.0256 | pending |
| C1b | mAP@500, IS $(\alpha, q) = (0, 3)$, E2 | 0.17144 (RecSys Table 1b) | pending | 0.1634 to 0.1794 | pending |
| C1c | mAP@500, cosine IS $(0.5, 1)$, E2 | 0.16439 (RecSys Table 1c) | pending | 0.1564 to 0.1724 | pending |
| C1d | mAP@500, IS $(0.15, 3)$, E2 | 0.17732 (RecSys Figure 1a: 0.177322; Table 3) | pending | 0.1693 to 0.1853 | pending |
| C1e | mAP@500, blend IS $(0.15, 3)$ + US $(0.3, 5)$, $(0.8, 0.2)$, E2 | 0.17896 (RecSys Table 3) | pending | 0.1710 to 0.1870 | pending |
| C1f | locality gain, IS $(0, 3)$ minus IS $(0, 1)$, E2 | +0.04920 (RecSys Table 1b) | pending | +0.0432 to +0.0552 | pending |
| C2 | mAP@500, winning blend in either account (uncalibrated, RecSys Table 3 caption; calibrated, write-up and A5), all 100,000 official test users (E3) | 0.17909 (Kaggle private leaderboard) | pending | 0.1771 to 0.1811 for either account; the matching account is recorded | pending |
| C2b | mAP@500, IS $(0.15, 3)$, 10,000 official validation users | 0.16665 (write-up, public leaderboard; configuration inferred) | 0.16665 (0.166647) | 0.1647 to 0.1687 (reported only) | match (reported only) |
| C3 | $\Delta$ = IS $(\alpha^*, q^*)$ minus cosine IS $(0.5, 1)$, E3 | +0.01293 on HV (Figure 1a against Table 1c) | pending | 95 % interval above 0 | pending |
| C4 (key) | $\Delta$ = IS $(\alpha^*, q^*)$ minus the best baseline, E3 | $\Delta \ge 0$ (RecSys Section 5.4) | pending | lower end of the 95 % interval above $-0.002$ | pending |
| C5 | $\Delta$ = blend minus IS $(0.15, 3)$, E3 | +0.00164 on HV (Table 3) | pending | 95 % interval above 0 | pending |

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

## Reproduction

Status: code built and tested (28 pytest tests pass); the timing check and the validation tuning of the item-based
ranker, the user-based ranker and the blend ran locally on 2026-12-17 (results under Results, "Validation users");
every remaining part runs on a rented CPU pod with `pod/run_on_pod.sh` (section "Project and commands"). The case stays
`planned` until the pod run returns C1 to C5.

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
`ials_large`, `e3`, and `--method-only`); `ablations`; `report` (CSV and PNG from `results/metrics.json`); `simulate`
(the test worlds). Per-user AP vectors stay in `data/cache/ap` for the paired statistics; `results/` holds
`metrics.json`, the CSV tables and `val_is_grid.png`.

```bash
uv sync
uv run python -m msd_item_knn_asymmetric.fetch                      # two zips into data/, sha256 checked
uv run python -m msd_item_knn_asymmetric.run                        # timing, val, e1, e2 (E1 and E2)
uv run python -m msd_item_knn_asymmetric.run --part val             # one part: timing, val, e1, e2, calib, ease41k, ials_large, e3
uv run python -m msd_item_knn_asymmetric.run --full-test            # calib, ease41k, ials_large, then E3 on all 100,000 test users
uv run python -m msd_item_knn_asymmetric.run --method-only          # COST: fetch, IS grid, IS* and the published blend on E3
uv run python -m msd_item_knn_asymmetric.ablations --only A2 A3     # A2, A3, A4a, A5, A7, A8, A9, A10 (default: all)
uv run pytest                                                       # 28 tests
bash pod/run_on_pod.sh                                              # every remaining part on a Linux pod, resumable
```

Thread counts follow `NUMBA_NUM_THREADS` (numba and `implicit`) and `OPENBLAS_NUM_THREADS` (EASE). Each part skips the
validation steps whose results `results/metrics.json` already holds, and rebuilds the E1 per-user vectors when a later
part runs on a clean clone.

**Run log, local machine** (Ryzen 7 7700, 8 cores, 32 GB, Windows 11; shared with other agents and saturated, so every
wall time is a loaded-machine upper bound): building the data cache 42 s; `pytest` 28 passed (first run 5 min, mostly
numba compilation; with the compiled cache and 2 threads, 24 unit tests in 9 s and the 4 known-truth worlds in 38 s);
timing check 1.4 min; validation item-based sweep 16.0 min, user-based grid 9.7 min, blend tuning 34.8 min. The run
was stopped during EASE-20K, when the machine's memory commit was nearly exhausted by other jobs; since then every run
goes to the pod (Axel's rule for this shared PC: local work is limited to edits, unit tests and short smoke runs).

**Pod run** (`pod/run_on_pod.sh`, Ubuntu 24.04, 16 vCPU, 64 GB): installs uv, `uv sync --frozen`, fetches and checks
both zips, runs `pytest`, then the parts `val` (EASE-20K and iALS; the rest is in `metrics.json`), `e1`, `e2`, `calib`,
`ease41k` (float64 when 22 GB are free, which 64 GB allows), `ials_large`, `e3`, `method_only` (8 threads, the COST
definition), and the ablations A2, A3, A4a, A5, A7, A8, A9, A10, each under its own timeout with a status file in
`out/status/`; rerunning skips finished parts. Output: `/workspace/msd-item-knn-asymmetric_out.tgz` (`out/` and
`results/`). Estimates for the pod, scaled from the local per-user timings: `val` 0.7 to 1.5 h, `e1` 0.5 h, `e2` 1 h,
`calib` 0.7 h, `ease41k` 0.5 h, `ials_large` 1 to 3 h, `e3` 2 to 3 h, `method_only` 1.5 to 2 h, ablations 3 to 4 h:
about 11 to 16 h, about 200 CPU-hours; peak memory about 22 GB (EASE-41K in float64).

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

To be confirmed by the reproduction; derived facts so far:
- Ranking by $\sum_j w_{ij}^q$ equals ranking by the $\ell_q$ norm of the user's similarity vector: the locality
  exponent moves item-based scoring from a sum of evidence toward the single strongest neighbour, with no neighbourhood
  size to tune.
- The asymmetric cosine splits one popularity correction between the candidate ($n_i^{-\alpha q}$) and the played song
  ($n_j^{-(1-\alpha)q}$); at $\alpha = 0$ it is the conditional probability of the candidate given the played song.
- On 100,000 users the standard error of any mAP@500 difference is at most 0.0032, whatever the per-user variance,
  because AP lies in $[0, 1]$; the winning margin of 0.00714 is beyond noise on that bound alone.
- Validation splits carved from training users need not match a leaderboard drawn from another population: here the
  evaluation users have 10 to 106 songs (median 22) against 10 to 4,400 (median 27) for training users.
- Dense item-item models restricted to the head of the catalogue give up part of the targets: the 20,000 most popular
  songs hold 70.2 % of the hidden test entries, the 41,140 with at least 200 listeners 82.3 %.
- Problem features that call for this pattern: binary implicit feedback, a catalogue of hundreds of thousands of items
  with a long tail, short query histories, a ranking metric that rewards the top of the list, and side information
  (metadata) that adds little (the author and the 21st-placed team both found so in the write-up's comments). The
  pattern is expected to lose ground where a learned model can exploit negative item-item weights on a dense head
  (EASE on the Liang et al. benchmark), and with long query histories, where a sum of pairwise evidence double counts.

## Limits and open checks

- The case covers the item-based ranker, the user-based ranker and their blend; the asymmetric prediction exponent
  $\beta$ (RecSys Table 2), the linear aggregation with the $\beta$ user-based ranker (Table 4) and the MovieLens
  results (Table 5) are outside the main comparison (A7 covers the aggregation rules).
- Calibration follows the released code with an unpublished statistic file; A5's $h_i$ sample is the case's choice.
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
  in C4's baseline pool).

**Deviations from the plan, recorded before any test-user result.**
- The timing rule fired (projected E1 plus E2: 207 min on the loaded machine), so the item-based grid is the source's
  16-configuration sweep: $\alpha^*$ comes from $\{0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5\}$ at $q = 3$ and $q^*$
  from 1 to 5 at $\alpha \in \{0, 0.5\}$; $q = 6$ and $\alpha \in \{0.25, 0.75, 1\}$ are left out. A consequence for
  A1: the $q = 1$ row and the $\alpha = 0.5$ column both peak at the cosine $(0.5, 1)$ on validation, so two corners of
  the factorial coincide with the cosine and A1 reads as "neither exponent alone improves on the cosine within the
  sweep; together they do" (main effects and interaction computed as planned).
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
  pod, whose 16 vCPU are shared with nothing else.

**Open points.**
- Every test-user result (C1 to C5, the verdict, BASE, COST and the ablations) waits for the pod run.
- On the validation users the uncalibrated published blend scores 0.16844, near 0.01 below the write-up's "roughly
  0.178" for the calibrated entry; C2 on E3 tests both accounts.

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
