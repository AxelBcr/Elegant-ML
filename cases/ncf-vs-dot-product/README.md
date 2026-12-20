---
title: "A tuned dot product against learned MLP similarities (NCF) on MovieLens 1M, with EASE, iALS and a synthetic test of how much data an MLP needs to learn a dot product"
slug: ncf-vs-dot-product
status: reproduced
domain: recommender systems (implicit-feedback item ranking)
problem: "rank each user's held-out latest MovieLens 1M interaction among 100 candidates (NCF protocol), judged on HR@10 and NDCG@10"
sources:
  - arXiv:2005.09683 (Rendle, Krichene, Zhang, Anderson 2020, NCF vs MF revisited)
  - arXiv:1708.05031 (He, Liao, Zhang, Nie, Hu, Chua 2017, Neural Collaborative Filtering)
  - https://github.com/hexiangnan/neural_collaborative_filtering (split files and code, commit 4aab159, Apache-2.0)
  - https://github.com/google-research/google-research/tree/master/dot_vs_learned_similarity (MF and synthetic-study code, Apache-2.0)
  - arXiv:2110.14037 (Rendle, Krichene, Zhang, Koren 2022, iALS revisited)
  - arXiv:1905.03375 (Steck 2019, EASE)
  - doi:10.1145/3394486.3403226 (Krichene, Rendle 2020, sampled metrics)
  - arXiv:1911.07698 (Ferrari Dacrema, Boglio, Cremonesi, Jannach 2021, reproducibility analysis)
  - arXiv:2107.13472 (Anelli, Bellogín, Di Noia, Pomo 2021, replication of the NCF and MF comparison)
data:
  name: "NCF split of MovieLens 1M (train, test, test negatives) and the GroupLens ML-1M archive; the four files are listed under Reproduction, Data"
  url: https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/4aab159e81c44b062c091bdaed0ab54ac632371f/Data/
  licence: "MovieLens 1M terms of GroupLens (research use only, no redistribution, no commercial use, citation of Harper and Konstan 2015); the NCF repository is Apache-2.0 and its split files are derived from ML-1M, so the GroupLens terms apply to them"
  sha256: ddef1a89cba79b99b92225148eb360dfda463d65c4b75432ff8d5bdee6ccad91  # manifest of the 4 files, defined under Reproduction > Data
score_claimed: 4/14
score_verified: 5/14
rubric: 0.2.0
updated: 2026-12-17
---

# A tuned dot product against learned MLP similarities (NCF) on MovieLens 1M, with EASE, iALS and a synthetic test of how much data an MLP needs to learn a dot product

## At a glance

- **Verdict**: reproduced (not elegant)
- **Score**: verified 5/14; claimed 4/14; rubric 0.2.0
- **Deciding choice**: MF is trained with Rendle's tuned recipe (L2, negatives over all items, a fixed 256-epoch budget, holdout stopping), fixed before the run; flips C3 if the same dot product were trained with one untuned NCF-style configuration (tested by rerun), where A2 scores 0.6959 / 0.4196, below NeuMF-pre beyond noise.
- **Regime**: MovieLens 1M NCF split with 100 candidates per user and 8 seeds at d = 192; E1 took 36.85 min on 8 workers of a 16-vCPU pod.
- **Main failure**: none: every pre-registered claim matches, and the elegance score stays at 5/14 through PARAMS 0 (1,871,233 parameters against 994,169 positive pairs) and READ 0.
- **Checks**: script lint 0 errors (2026-12-20); judge 2026-12-17

## In one paragraph

Neural collaborative filtering (He et al. 2017) replaced the dot product between a user embedding and an item
embedding with a learned multilayer perceptron and reported gains on MovieLens 1M, scored on HR@10 and NDCG@10 when
each user's latest interaction is ranked among 100 candidates. Rendle et al. (2020) reran the comparison with plain
matrix factorisation (a dot product plus one bias per user and per item, trained by SGD on the logistic loss with
hyperparameters chosen on a holdout) and report HR@10 0.7294 and NDCG@10 0.4523 at dimension 192, against 0.7093 and
0.4349 for a NeuMF rerun with validation-selected epochs; their synthetic study shows that an MLP of the NCF shape
needs far more data and width to learn a dot product than this dataset offers. This case rebuilds both sides on the
published split with the published settings, adds the two strongest simple models reported under this protocol (EASE
and a tuned iALS), decides every comparison with a two-way bootstrap over users and seeds fixed before any run, checks
the ordering under full-ranking metrics, and reruns the synthetic study at reduced size. The screen already
reproduced the popularity baseline exactly (0.4535 and 0.2543) and found that the test file holds 99 negatives per
user, and for 156 users one of them is the user's own test item. Result: reproduced. MF reaches 0.7275 / 0.4524 at
$d = 192$ (8 seeds) and beats NeuMF-pre (0.7098 / 0.4339) by +0.0177 [+0.0110, +0.0244] HR and +0.0185
[+0.0144, +0.0224] NDCG; the edge holds under full ranking and against a NeuMF tuned on a holdout, and Figure 3
reproduces in 24 of 24 cells. The independent judge's verified pass gives 5 / 14 (36 %), not elegant (claimed
4 / 14). The elegant solution is the dot product together with Rendle's training recipe: the recipe moves MF's
HR@10 by 0.032, more than the combiner gap of 0.018 to 0.020, and the same dot product trained with one untuned
NCF-style configuration (A2) scores 0.6959 / 0.4196, below NeuMF-pre beyond noise. The lesson: a reported gain of a
flexible combiner counts only after the simple model is trained with a tuned recipe (regularisation, negatives over
all items, enough epochs) and a stopping rule that never sees the test set; under NCF's recipe without pretraining
the dot product and NeuMF differ by +0.0085 [−0.0002, +0.0166].

## The problem

- **Decision or prediction**: for each of the 6,040 users, a score for every candidate item, computed from the
  user's binarised interaction history (user and item ids only, no side data); the items are then ranked. The
  candidates are the user's held-out latest interaction and 99 items the user never rated (98 for 156 users, see
  Screen).
- **Judged metrics**: with $r_u \in \{1, \dots, 100\}$ the rank of the held-out item among the candidates of user
  $u$ (1 is the top) and $U$ the set of test users,
  $$\mathrm{HR@10} = \frac{1}{|U|}\sum_{u \in U} \mathbb 1\{r_u \le 10\}, \qquad \mathrm{NDCG@10} = \frac{1}{|U|}\sum_{u \in U} \frac{\mathbb 1\{r_u \le 10\}}{\log_2(r_u + 1)}$$
  (He et al. Sec. 4.1; Rendle et al. Sec. 3.1; with a single relevant item the ideal DCG is 1). Both lie in
  $[0, 1]$, are dimensionless, and higher is better; both are judged, and NDCG@10 also rewards the position inside
  the top 10. Ties between the held-out item and a candidate are resolved by the expected value over a uniform random
  tie-break (defined under Protocol). Proxies reported beside them: the same two metrics under full ranking, where the
  held-out item is ranked among every item absent from the user's training rows (Krichene and Rendle 2020, Sec. 6.1),
  and the training loss of each model.
- **Data**: real. MovieLens 1M (Harper and Konstan 2015): 1,000,209 ratings of 1 to 5 stars by 6,040 users on 3,706
  movies, 2000-04-25 to 2003-02-28, at least 20 ratings per user, binarised (rated = 1). The NCF split holds out each
  user's latest rating: 994,169 training rows and 6,040 test rows, with sampled negatives per test row. Simulated: the
  synthetic dot-product study (generator of Rendle et al. Sec. 4.1, stated under Protocol, E2) and the simulators of
  the tests (stated under Tests). The synthetic study draws its labels from a dot product, the family of the method,
  so it measures how hard the dot product is for an MLP; which combiner fits MovieLens is the question of E1.
- **Constraints**: every arm sees the same training rows and is scored on the same candidates; no tuning step reads a
  test row; CPU only (8 cores); the main comparison runs in about one hour.

## The elegant solution

**Matrix factorisation with biases** (Rendle et al. Eq. 2 and Appendix A; their script `mf_simple.py`). The score of
user $u$ for item $i$ is

$$\phi(u, i) = b + b_u + b_i + \langle \mathbf p_u, \mathbf q_i \rangle, \qquad \mathbf p_u, \mathbf q_i \in \mathbb R^{d-1},$$

with $b$ a global bias, $b_u$ and $b_i$ user and item biases (log-odds units), and $\mathbf p_u, \mathbf q_i$ the
user and item factors. The embedding dimension $d$ counts the bias coordinate, as in Rendle's Eq. 2 and in the script
(which passes `embedding_dim - 1` factors), so $d = 192$ means 191 factors.

*Training data.* In every epoch each training pair $(u, i)$ gives one example with label $y = 1$ and $m$ examples
$(u, j, 0)$ with $j$ drawn uniformly from all 3,706 items (a positive item can be drawn; the script states this and
keeps it); the $(1 + m)\,|S|$ examples are shuffled. The per-example loss, with $\sigma(z) = 1/(1 + e^{-z})$, is

$$\ell(u, i, y) = -y \log \sigma(\phi) - (1 - y)\log\big(1 - \sigma(\phi)\big) + \tfrac{\lambda}{2}\big(\lVert \mathbf p_u \rVert^2 + \lVert \mathbf q_i \rVert^2 + b_u^2 + b_i^2 + b^2\big).$$

*Optimisation.* Plain SGD, one example at a time, no batching and no momentum. With $e = y - \sigma(\phi)$ computed
before any update, the script applies, in this order,

$$\mathbf p_u \leftarrow \mathbf p_u + \eta\,(e\,\mathbf q_i - \lambda\,\mathbf p_u), \quad \mathbf q_i \leftarrow \mathbf q_i + \eta\,(e\,\mathbf p_u - \lambda\,\mathbf q_i), \quad b_u \leftarrow b_u + \eta\,(e - \lambda b_u), \quad b_i \leftarrow b_i + \eta\,(e - \lambda b_i), \quad b \leftarrow b + \eta\,(e - \lambda b),$$

where the item update reads the user vector already updated (the script holds NumPy row views); Rendle's Eq. 9 to 12
write a simultaneous update, and the two differ by $O(\eta^2)$. The reproduction follows the script.

*What it optimises.* In expectation over the sampled negatives the epoch objective is
$\sum_{(u,i) \in S}\big[\ln(1 + e^{-\phi(u,i)}) + \frac{m}{|I|}\sum_{j \in I}\ln(1 + e^{\phi(u,j)})\big]$ plus the
penalty (docstring of `mf_simple.py`): an all-items logistic loss in which each unobserved pair of user $u$ carries
weight $m\,|S_u|/|I|$.

*Settings* (Rendle et al. App. A.2 and the script's README): $\eta = 0.002$, $m = 8$, $\lambda = 0.005$, 256 epochs,
factors initialised from $N(0, 0.1^2)$, biases at 0; $d \in \{16, 32, 64, 96, 128, 192\}$; every result is the mean
of 8 repeated trainings. These were chosen on a holdout built from the training file (App. A.2): a coarse grid of
$\eta \in \{0.001, 0.003, 0.01\}$ and $m \in \{4, 8, 16\}$ at $\lambda = 0$, then $\lambda \in \{0.001, 0.003,
0.01\}$, at $d = 64$ and 128 epochs, then refinements at $d = 128$ and 256 epochs.

*Ranking.* Within a user, $b$ and $b_u$ are constant, so items are ordered by $b_i + \langle \mathbf p_u, \mathbf q_i
\rangle$, a linear function of the item vector: top-$k$ retrieval is a maximum inner product search, for which
sublinear algorithms exist (Rendle et al. Sec. 5).

*The solution is the model with its recipe.* The elegant solution of this case is the dot product together with the
training recipe above: L2 on every parameter, 8 uniform negatives over all items, per-example SGD for 256 epochs, and
$\eta$, $m$ and $\lambda$ chosen on a holdout. On this split the recipe moves MF's HR@10 by 0.032 (A2), more than the
combiner gap to NeuMF of 0.018 to 0.020 (C3). A2 trains the same dot product with one untuned NCF-style
configuration (Adam 0.001, 4 negatives, no L2, epoch chosen from one holdout run and applied to 4 seeds) and lands
below NeuMF-pre; other NCF-style recipes stay untested.

**iALS, a second member of the family** (Rendle, Krichene, Zhang, Koren 2022, Eq. 1 to 5 and 13; Hu, Koren,
Volinsky 2008). Same dot-product score $\hat y(u, i) = \langle \mathbf w_u, \mathbf h_i \rangle$ without biases,
fitted on a squared loss over all pairs with frequency-scaled regularisation:

$$L = \sum_{(u,i) \in S}\big(\hat y(u,i) - 1\big)^2 + \alpha_0 \sum_{u \in U}\sum_{i \in I}\hat y(u,i)^2 + \lambda\sum_{u}\big(|I(u)| + \alpha_0 |I|\big)^{\nu}\lVert \mathbf w_u \rVert^2 + \lambda\sum_{i}\big(|U(i)| + \alpha_0 |U|\big)^{\nu}\lVert \mathbf h_i \rVert^2 .$$

Alternating exact solves, users first: with $G_H = H^\top H$,

$$\mathbf w_u = \Big(\sum_{i \in I(u)}\mathbf h_i \mathbf h_i^\top + \alpha_0 G_H + \lambda\big(|I(u)| + \alpha_0 |I|\big)\,\mathbb I\Big)^{-1}\sum_{i \in I(u)}\mathbf h_i,$$

and symmetrically for each $\mathbf h_i$ with $G_W = W^\top W$ and $|U(i)| + \alpha_0 |U|$ (code
`ials/ncf_benchmarks/ials.py`). Settings for ML-1M (Table 2 of the 2022 paper): $d = 192$, $\lambda = 0.007$,
$\alpha_0 = 0.3$, $\nu = 1$, 12 sweeps, embeddings from $N(0, (0.1/\sqrt d)^2)$; results are means of 10 runs.

**Theory it rests on.**
- *Low-rank logistic model.* If $P(y_{ui} = 1) = \sigma(b + b_u + b_i + \mathbf p_u^\top \mathbf q_i)$, the matrix of
  log-odds has rank at most $d + 1$; MF is a penalised fit of this exponential-family low-rank model (Collins,
  Dasgupta, Schapire 2001), with sampled negatives standing in for the unobserved pairs.
- *Learnability of the combiner.* The dot product of two $d$-vectors is a degree-2 polynomial of the $2d$
  concatenated inputs. An MLP can represent it (universal approximation; Cybenko 1989, Hornik et al. 1989), and the
  best bound Rendle et al. cite for learning it with a network needs $O(d^4/\varepsilon^2)$ steps for error
  $\varepsilon$ (Andoni et al. 2014), a sufficient condition; their experiment suggests a sample need of about
  $O((d/\varepsilon)^\alpha)$ with $1 \le \alpha \le 2$ (Sec. 4.2). A dot-product combiner needs no data to learn the
  product itself.
- *Identifiability.* GMF's score $\sigma(\mathbf w^\top(\mathbf p \odot \mathbf q))$ is unchanged under $(P/a, Q/a,
  a^2\mathbf w)$, so an L2 penalty on $P$ and $Q$ alone can be shrunk at will by rescaling (Rendle et al. Eq. 7): one
  added weight vector removes the effect of the regulariser.

**Assumptions** (checked by the diagnostics under Protocol and by ablations A4, A5, A9, A10):
1. The binarised preferences are close to a low-rank bilinear structure plus additive user and item effects.
2. Uniform negatives, positives included, approximate the all-items loss well enough for ranking.
3. The held-out latest interaction comes from the same process as the training rows. Leave-last-out adds time drift,
   and for 42 % of users the test item shares its second with the latest training row (Screen).
4. Ranking among 100 sampled candidates orders the methods as ranking among all items would (Krichene and Rendle
   show it can fail on this very split; A5 checks it).

**Parameters**: at $d = 192$, $(6{,}040 + 3{,}706) \times 192 + 1 = 1{,}871{,}233$ for MF and $1{,}871{,}232$ for
iALS, against 994,169 positive training pairs. Only the item bias reads as a quantity (a popularity offset in
log-odds); the factors have no meaning of their own.

## Baselines

All arms train on the same rows, use the item universe 0 to 3705, and are scored by one evaluation function.

| Arm | Model | Settings and source | Why it is here |
|---|---|---|---|
| ItemPop | score = number of training rows of the item | none | the null forecast; pipeline check against Rendle Table 1 (0.4535 / 0.2543) |
| GMF-64 | $\hat y = \sigma(\mathbf h^\top(\mathbf p_u \odot \mathbf q_i) + b_o)$, 64-dim embeddings | NCF Sec. 3.2; first stage of the NeuMF pipeline below | NCF's generalised dot product; Rendle Sec. 3.3.3 explains its weakness |
| MLP-128 | embeddings of 128 per side, concatenation (256) → ReLU 128 → ReLU 64 → $\sigma(\mathbf h^\top \mathbf a + b_o)$ | NCF Sec. 3.3 at predictive factor 64; the MLP stage of Dacrema's NeuMF configuration (code layers `[256,128,64]`, first entry the concatenation); second stage of the pipeline | the learned similarity alone, at $d = 2k = 128$, where Rendle places NCF's MLP-3 at factor 64 (App. A.3) |
| NeuMF-pre-192 (strong baseline) | GMF-64 and MLP-128 fused at the output, $\hat y = \sigma(\mathbf h^\top[\mathbf p^G \odot \mathbf q^G;\ \mathbf a^M] + b_o)$, initialised from the two trained stages with $\mathbf h = [0.5\,\mathbf h_G;\ 0.5\,\mathbf h_M]$ and $b_o = 0.5(b_G + b_M)$ | NCF Sec. 3.4 and 3.4.1, `NeuMF.py`; configuration of Dacrema et al. (additional material, Table 60): GMF factors 64, layers `[256,128,64]`, no L2, 4 negatives, batch 256, Adam lr 0.001 for the two stages, SGD lr 0.001 for NeuMF, 10 epochs per stage chosen by early stopping on their validation set | NCF's headline model; $d = 64 + 128 = 192$ per side, 1,912,513 parameters |
| EASE | $\hat B = \mathbb I - \hat P\,\mathrm{diagMat}(\vec 1 \oslash \mathrm{diag}\,\hat P)$, $\hat P = (X^\top X + \lambda\mathbb I)^{-1}$, score $X_{u\cdot}\hat B$ (Steck Eq. 4, 7, 8) | $\lambda$ chosen on the holdout from {100, 200, 500, 1000, 1320, 2000, 3000, 5000, 10000}; also $\lambda = 1{,}320$, Dacrema's value (additional material, Table 59) | the strongest model outside the dot-product family reported under this protocol (0.7192 / 0.4494, Dacrema Table 7); 13.7 million weights |
| Fixed references (published, never rerun here) | NCF NeuMF-pre factor 64: 0.730 / 0.447 (NCF Table 2); NCF MLP-3 factor 64: 0.702 / 0.426 (Tables 3, 4); NCF GMF factor 64: 0.705 / 0.430 (Fig. 4, read 0.704 / 0.430 from its vector paths with a calibration that reads 0.001 low; HR corrected to 0.705; about ±0.002); SLIM 0.7162 / 0.4468 and iALS 0.7111 / 0.4383 (Rendle Table 1, from Dacrema); NeuMF reruns 0.7120 / 0.4369 (Dacrema 2019 Table 6) and 0.6952 / 0.4211 (Anelli Table 1) | as published | the NCF numbers were selected on the test set (Rendle Sec. 3.4; `GMF.py`, `MLP.py`, `NeuMF.py` keep the epoch with the best test HR), so they are optimistic for NCF |

**NCF training recipe** (all three NCF arms, from `GMF.py`, `MLP.py`, `NeuMF.py` at commit `4aab159` and Dacrema's
Table 60): each epoch, every training pair gives one positive and 4 negatives drawn uniformly from the items absent
from the user's training rows (rejection sampling), redrawn every epoch and shuffled; batch 256; binary
cross-entropy averaged over the batch; embeddings from $N(0, 0.01^2)$; hidden dense layers with Glorot-uniform
weights and zero biases (Keras 1 default); output layer with LeCun-uniform weights $U(\pm\sqrt{3/\text{fan\_in}})$ and
zero bias; Adam with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ (Keras 1.0.7 defaults) and dense
gradients, so that the moment estimates move every embedding row at every step as Keras did; no L2. The NeuMF stage
uses plain SGD at 0.001, as NCF Sec. 3.4.1 prescribes after pretraining.

**Tuning budget.** Every arm enters the main comparison with the configuration its authors or replicators selected
on data disjoint from the test rows: MF from Rendle's holdout search (a grid of at least 12 configurations plus
refinements, App. A.2), iALS from Rendle 2022's manual holdout search, NeuMF and its stages from the NCF authors'
search (batch size, learning rate, factors; NCF Sec. 4.1) with epochs chosen by Dacrema's early stopping on a
validation split, EASE from a 9-value grid on this case's holdout (seconds of compute). The published configurations
differ in search effort, so ablation A1 gives the NCF arms a holdout search of the same size as MF's, and A2 trains
the dot product with the NCF recipe.

## Why it is elegant

Claimed-pass scorecard, scored by the independent judge (batch B, candidate B5, 5 / 12) from the sources alone and
re-checked here against the rubric's current anchors and gates. Changes: COST lowered from 2 to 1 (the reason is in
its row); UNC scored 0 after the independent plan review (the judge had N/A; the model outputs interaction
probabilities), which sets the maximum at 14; the PARAMS count made exact with the item count from the screen
(3,706); the BASE noise figure computed from the screen. Each of the two score changes alone takes the judge's
5 / 12 (42 %, partly elegant) under 40 %: 4 / 12 (33 %) with COST at 1, 5 / 14 (36 %) with UNC at 0; together they
give 4 / 14 (29 %), not elegant. The case is kept for its BASE question and for its lesson, which the verified pass
can move (see the reading rules under Results).

### Scorecard: tuned dot-product matrix factorisation (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | Trained on a proxy: "We minimize the binary logistic loss with L2 regularization" (App. A.1, Eq. 8) over uniformly sampled negatives; judged on HR@10 and NDCG@10 among 101 (in fact 100) candidates (Sec. 3.1); hyperparameters and the stopping epoch chosen on the holdout's ranking metrics (App. A.2). A proxy evaluated on the judged metrics. |
| THEORY | 1 | The dot product as the established inductive bias (Sec. 1, 2) and a learnability argument from a sufficient bound, "O(d⁴/ε²) steps" (Sec. 4, citing Andoni et al. 2014), plus a synthetic test whose labels come from the dot-product family (Sec. 4.1). The low-rank structure of the MovieLens preferences is never checked. |
| PARAMS | 0 | $(6{,}040 + 3{,}706) \times 192 + 1 = 1{,}871{,}233$ parameters at $d = 192$ against 994,169 positive pairs; L2 ($\lambda = 0.005$) and a fixed 256-epoch budget keep them in check (App. A.2). NeuMF at the same $d$ has 1,912,513: the two models differ in structure, barely in size. |
| READ | 0 | Latent factors without domain meaning; the paper reads none of them. The item bias, a popularity offset, is the one readable parameter. |
| BASE | 1 | Table 1: 0.7294 / 0.4523 against NeuMF 0.7093 / 0.4349 (Dacrema's validation-selected rerun), SLIM 0.7162 / 0.4468, iALS 0.7111 / 0.4383; against NCF's own pretrained NeuMF (test-selected) 0.730 / 0.447, HR ties (Fig. 2). The MF value is an 8-run mean without spread (App. A.2), the others single runs, and no comparison has an interval. Over 6,040 users the binomial SE of HR at 0.73 is 0.0057 (screen): the 0.020 gap to NeuMF is 3.5 times that SE, the gap to EASE (0.7192 / 0.4494, Dacrema Table 7), the strongest model outside the dot-product family under this protocol, is 0.010 (1.8 times) and 0.003. A later tuned iALS ties MF (0.730 / 0.453, Rendle 2022 Table 5). |
| COST | 1 | Adjusted from 2. Data public under the GroupLens research terms and code public (Apache-2.0), but the MF script needs the NCF code, which "assumes a Python 2 runtime" (README of `dot_vs_learned_similarity`), unpinned requirements (`keras>=2.3.1`, `numpy>=1.16.4`), manual download and copy steps, and per-example SGD in a pure Python loop ("The code is not optimized for speed", same README): about 9 million Python-level updates per epoch for 256 epochs, hours per run [inference from the loop]. This case's project aims at 2. |
| UNC | 0 | The logistic outputs $\sigma(\phi)$ are interaction probabilities; the source ranks by them and leaves their calibration unchecked. |

Score: 4 / 14 (29 %). Verdict: not elegant. Flags: none.
Red flags: (1) a sampled metric over 100 candidates, which Krichene and Rendle (2020, Table 3) show can reverse the
order of recommenders on this very split; (2) an asymmetric comparison: MF tuned on a holdout and averaged over 8
runs against NCF numbers selected on the test set (Sec. 3.4), conservative for MF, with no NCF arm retrained under
the same budget; (3) no spread over seeds and no interval anywhere; (4) Sec. 3.5 concedes that the MLP setups "could
be further improved"; (5) the synthetic study draws its labels from the dot-product family; (6) its text says "In all
cases, the approximation error is well above" 0.01, while its own Figure 3 shows 0.0050 to 0.0087 for $d = 16$ with
the two wider MLPs and at least 32,000 users (vector values under Results). Red flags (1) and (3) touch BASE, which
stays 1 because tuned iALS ties MF; (5) touches THEORY, which stays 1; (2), (4) and (6) lower no score.
Open checks: C3 to C5 and A1 with intervals (BASE), A5 sampled against full ranking, S1, S3, A10 and the low-rank
diagnostics (THEORY), the project's one timed command (COST).

For contrast, NeuMF on the same rubric: GOAL 1 (log loss on sampled negatives, judged on ranking), THEORY 0 (generic
capacity: "a neural architecture that can learn an arbitrary function from data", NCF abstract),
PARAMS 0 (1,912,513 weights, no L2), READ 0, UNC 0 (sigmoid outputs with unchecked calibration), and its published
numbers rest on test-set epoch selection.

### Verified pass (independent judge, 2026-12-17)

An independent judge scored the case after the pod run, from the write-up, `results/`, `src/` and the tests; its
pass replaces the reproducer's earlier verified card, which scored COST 1 (4 / 14) against the pre-set rule. The
pre-set rule governs (Axel's standing decision), so COST is 2 and the judge's 4-thread reading of 1 is recorded as the
alternative. The pass follows, verbatim apart from wording changed for the repository's writing rules.

#### Scorecard: tuned dot-product MF (Rendle's recipe) with NeuMF-pre and EASE as contrast rows (pass: verified, claimed beside it)

I read the README, `results/` (`metrics.json`, `comparisons.json`, `timing.json`), `src/` (`mf.py`, `ncf.py`, `jobs.py`, `evaluate.py`, `bootstrap.py`, `report.py`, `run.py`, `pod/run_on_pod.sh`) and `tests/test_mf.py` and `tests/test_evaluate.py`. I ran nothing.

Numbers I matched to `results/`, all of which agree with the write-up:
- Level targets (`metrics.json`):
  - MF-192 0.727463 / 0.452381, seed SD 0.00127 / 0.00138.
  - MF-128 and MF-64 levels.
  - NeuMF-pre 0.7098 / 0.4339.
  - iALS-192 0.7299 / 0.4528.
  - EASE 0.7192 / 0.4494.
  - ItemPop 0.4535 / 0.2543.
- Ablation levels (`metrics.json`): MF-192-ncfrecipe 0.6959 / 0.4196, NeuMF-A1 0.7049 / 0.4323 (seed SD 0.0088), MF-192-nobias, MF-96, MF-32, MF-16, NeuMF-scratch, MLP-64-w1, MLP-64-w4.
- Parameter counts: 1,871,233 for MF-192, 1,912,513 for NeuMF-pre, 13,730,730 for EASE.
- Key claim C3 (`comparisons.json`): +0.0177 [+0.0110, +0.0244] HR and +0.0185 [+0.0144, +0.0224] NDCG.
- Other comparisons (`comparisons.json`):
  - MF-192 minus A1 NeuMF.
  - MF-192 minus EASE (+0.0083 [+0.0023, +0.0149] HR, +0.0030 [−0.0008, +0.0071] NDCG).
  - C4, C5, C7b.
  - A2: −0.0139 [−0.0214, −0.0069] / −0.0143 [−0.0188, −0.0100], then +0.0316 and the outside-plan +0.0085 [−0.0002, +0.0166].
  - A4.
  - The full-ranking MF-192 minus EASE: −0.0031 [−0.0085, +0.0020].
- Full-ranking HR levels (`metrics.json`): EASE 0.1075, MF-192 0.1044, iALS 0.1041.
- A10 (`comparisons.json`): 8 of 12 cells within 0.002 of the floor, the four d = 64 cells outside.
- Timing (`metrics.json`, `timing.json`): E1 wall time 36.85 min; the jobs' own seconds in `metrics.json` sum to about 260 core-minutes.

#### Verified scorecard: MF-192 with Rendle's recipe (pre-set rules applied)

| Code | Claimed | Verified | Evidence (verified) |
|---|---|---|---|
| GOAL | 1 | 1 | Logistic loss on uniformly drawn negatives (`mf.py`, `sgd_epoch`), judged on sampled HR@10 and NDCG@10, which the holdout selection and the report also use. The plan's rule carries GOAL over, and the runs give no new evidence. |
| THEORY | 1 | 1 | Pre-set rule: condition (i) fails because A10 is within 0.002 of its floor in only 8 of 12 cells; all four d = 64 cells fail (error 0.0059 to 0.0072, `a10` in `comparisons.json`). Condition (ii) holds: MF-192 minus MF-96 is +0.0002 [−0.0036, +0.0039] HR, and no MF-minus-EASE interval lies below 0 (`verified_readings`: `i` false, `ii` true). S1 to S3 match in 24 of 24 cells, but the synthetic labels come from the dot-product family. My reading of the rubric agrees at 1. |
| PARAMS | 0 | 0 | 1,871,233 parameters against 994,169 positive pairs. A2's holdout curve peaks at epoch 3 when L2 is absent, so only L2 and the fixed 256-epoch budget hold p against n. A4 shows HR is flat from d = 96 (+0.0002) and MF-64 sits within 0.003 HR of MF-192, so many of the 192 coordinates earn nothing. The seed SD of 0.0013 gives output stability, and the factors carry no units. |
| READ | 0 | 0 | The item bias is the only readable quantity. A3 shows biases add +0.0023 [+0.0002, +0.0045] NDCG and nothing on HR. ItemPop alone gives 0.4535, so the readable popularity part explains a small share of 0.7275. The factors have rotation freedom, and no post-hoc explanation was produced. |
| BASE | 1 | 1 | Pre-set rule, read from `report.py` lines 247 to 253. The sampled-metric comparison carries the score: C3 is superior on both metrics. MF-192 minus the A1 NeuMF is superior (+0.0226 [+0.0117, +0.0336] / +0.0200 [+0.0154, +0.0247]). MF-192 minus EASE is superior on HR and inconclusive on NDCG, so BASE is 1. iALS ties MF (+0.0024 [−0.0017, +0.0069]). Full ranking leaves C3 to C5 superior and EASE ahead of MF by point estimate, with the interval including 0. No interval is contradicted, so the gate is clear. |
| COST | 1 | 2 (pre-set); my reading 1 | The plan's rule gives 2: `e1_wall_minutes` = 36.85 ≤ 60 in `timing.json`, coded at `report.py` lines 239 to 240 (`readings["COST"]` = 2). The 8 workers ran alone on a 16-vCPU pod with a pinned `uv.lock` and sha256-checked data. My rubric reading is 1: the stand-in is a 4-thread CPU, the 260 core-minutes project to about 65 min there, and nobody ran it. |
| UNC | 0 | 0 | No calibration check of σ(φ) was planned or run, and the pre-set value is 0. |

**Score (pre-set): claimed 4 / 14 (29 %), verified 5 / 14 (36 %). Verdict: not elegant.** The BASE gate is clear and there are no flags. The reproducer's earlier verified card scored COST 1 and totalled 4 / 14, which contradicted its "Readings applied" text and `verified_readings`, both of which give 2; the card now reads COST 2 and 5 / 14, with the 4-thread reading kept as the alternative.

**My alternative readings, stated separately:**
- **COST.** My reading is 1, which gives 4 / 14 (29 %). It stays in not elegant.
- **UNC.** An N/A reading (a ranking task with no uncertainty to report) would give 5 / 12 (42 %, partly elegant) with COST 2. I do not endorse it. The plan review fixed UNC at 0, and the outputs are probabilities whose calibration was never checked.
- **BASE.** I reach 1 on the rubric alone, with no alternative. A BASE of 2 would need EASE's NDCG interval above 0, and full ranking leaves EASE ahead by point estimate.

#### Contrast rows (verified, same method)

| Code | NeuMF-pre-192 | EASE |
|---|---|---|
| GOAL | 1 (BCE on sampled negatives, judged on ranking) | 1 (ridge squared loss in closed form, judged on ranking) |
| THEORY | 0 (generic MLP capacity; pretraining is a heuristic) | 1 (exact minimiser of a constrained ridge problem, verified by a KKT test; the linear item-item assumption is unchecked on the data) |
| PARAMS | 0 (1,912,513 weights, no L2, early-stopped) | 0 (13,730,730 weights against 994,169 positives, only λ tuned) |
| READ | 0 | 1 (score = X_u·B, each B_ij is an item-to-item weight; the case never inspected it) |
| BASE | 0 (loses to MF-192 beyond noise on both metrics, and to the A1-tuned version too, so the gate says simplification) | 0 on the judged sampled protocol (iALS beats it on both metrics, MF on HR). It would be 1 under full ranking, where it leads by point estimate. |
| COST | 2 (about 15 min per seed on 1 thread: 137 + 429 + 334 s) | 2 (3.2 s) |
| UNC | 0 | 0 |
| Score | 3 / 14 (21 %), simplification | 5 / 14 (36 %), simplification because BASE = 0 |

#### What ablation A2 means

A2 trains the same dot product with NCF's recipe: Adam 0.001, 4 negatives, no L2, epoch chosen on the holdout (epoch 3).
- Against NeuMF-pre it scores 0.6959 / 0.4196, below beyond noise (−0.0139 [−0.0214, −0.0069], −0.0143 [−0.0188, −0.0100]).
- Under Rendle's recipe the same model scores +0.0316 [+0.0251, +0.0385] more HR.
- Against NeuMF trained from scratch under the same recipe it ties: +0.0085 [−0.0002, +0.0166] HR and +0.0039 [−0.0016, +0.0091] NDCG, on 2 seeds for NeuMF.
- NeuMF's pretraining is worth +0.0225 (A8).

1. **What the elegant solution is.** It is the dot product together with its training recipe: L2 on every parameter, 8 uniform all-item negatives, per-example SGD for 256 epochs, and λ, η and m tuned on a holdout. The recipe moves HR by 0.032, which is more than the combiner gap of 0.018 to 0.020. At about 165 interactions per user, the recipe weighs more in the comparison than the combiner. The card should say that the elegance is a simple structure plus a recipe that needs tuning. A reader who trains the dot product the NCF way lands below NeuMF-pre.
2. **PARAMS.** It stays 0, and A2 adds evidence. Without L2, 1.87M parameters peak on the holdout at epoch 3, so regularisation alone holds p against n. The recipe's own knobs (d, η, m, λ, epochs) are fixed by a holdout search over at least 12 configurations. They are a cost the p count does not show, and the rubric's trap says to count them.
3. **READ.** A2 does not touch it. The factor space changes with the recipe, so it carries no meaning of its own. READ stays 0.
4. **BASE.** The pre-set BASE stays 1, because A2 enters the plan only as a red flag. The right reading is that BASE judges the pair of dot product and recipe against the strongest alternatives tuned with the same effort. If the solution were the dot product trained NCF-style, BASE would be 0 with the gate "simplification". I reject that definition because both the case and Rendle's paper define MF with its recipe. It does leave two soft spots in BASE:
   - A1's 15-configuration NeuMF search covered learning rate, negatives and epochs, and left out L2 and all-item negatives. A2 shows those are what decide the result for the dot product.
   - A1 uses 2 final seeds, with NeuMF-A1 seed SD 0.0088. The bootstrap resamples only 2 seeds and understates that spread. A1's interval is [+0.0117, +0.0336], and BASE stays at 1 either way.

   A2 itself is one untuned configuration for MF, with its epoch chosen from one holdout run and applied to 4 seeds. It shows that this bundle loses; whether every NCF-style recipe loses stays open.

#### Red flags found

I found no leakage. The split, holdout and tie rule match the tests. The SGD step order has a unit test. Selection by holdout never reads the test curves. The flags that remain:
1. A sampled metric over about 100 candidates reorders the arms: Kendall tau 0.55 for HR and 0.73 for NDCG between the sampled and full orders. EASE leads MF-192 on full ranking by point estimate. This touches BASE and is already reported.
2. A1, A7 and A8 each use 2 final seeds. NeuMF-A1's seed SD is 0.0088, and the bootstrap over 2 seeds understates seed spread. This touches BASE.
3. The NCF arms' search excluded L2, all-item negatives and dimension (the A2 point above). This touches BASE.
4. A2 is a single untuned MF configuration whose epoch comes from one holdout run. This touches the reading of A2.
5. MF's hyperparameters and 256 epochs come from Rendle's published search and were not re-run here. That is an asymmetry in NeuMF's favour, and it is small.
6. The synthetic study draws its labels from the dot-product family. This touches THEORY, which stays 1.
7. A10 fails at d = 64 in 4 of 4 cells, probably an optimisation residual. This touches THEORY.
8. The reproducer's earlier verified card departed from the pre-set COST rule (see above); this pass replaces it.

#### Open checks
- COST: run `run --part base --workers 4` on a rented CPU limited to 4 threads (65 min is a linear projection). A time under 60 min makes the rubric reading 2 as well.
- BASE: add a regularisation grid (L2 and all-item negatives) to the NeuMF, GMF and MLP search, with at least 4 seeds on the A1 arm.
- UNC: reliability bins for σ(φ) on holdout pairs against a tolerance set before the run.
- THEORY: A10 at d = 64 with a longer budget.

#### Verdict lines
- **Verdict:** not elegant, 5 / 14 (36 %) on the pre-set rules (4 / 14 under my COST reading). The dot product with Rendle's tuned recipe matches the strongest alternatives within noise at about 1.9M parameters. Its edge over NeuMF belongs to that recipe, which weighs more than the combiner.
- **Weakest evidence:** COST. The pre-set 2 comes from a pod run with 8 workers, and the 4-thread reading rests on a linear projection of about 65 min that nobody ran.
- **Check that would settle it:** a timed `run --part base --workers 4` on a 4-thread CPU. Under 60 min gives COST 2 under both readings, and over 60 min gives 1 for the rubric reading.

## Results

Runs of 2026-12-17: E1, E2 and A1 to A8 on a rented CPU pod, A9 on the desktop (hardware and times under
Reproduction, Compute budget). Every number below comes from `results/metrics.json`, `results/comparisons.json` and
`results/targets.csv`, written by `run --part report`. Tolerances and reading rules were fixed before any model was
trained.

### Claims

Real data, NCF protocol on MovieLens 1M:
- **C1, level of MF.** MF with Rendle's settings reaches HR@10 0.7294 and NDCG@10 0.4523 at $d = 192$ (Table 1, mean
  of 8 runs), and 0.7284 / 0.4519 at $d = 128$ and 0.7257 / 0.4470 at $d = 64$ (Figure 2, read from its vector paths
  to about ±0.0005; the same reading returns NCF's published MLP and NeuMF values exactly, see Screen).
- **C2, the strong baseline reaches its published level.** NeuMF-pre-192 in Dacrema's configuration scores 0.7093 /
  0.4349 (Dacrema Table 7; other reruns of the same configuration: 0.7120 / 0.4369, Dacrema 2019 Table 6; 0.6952 /
  0.4211, Anelli Table 1). If it falls short, C3 compares MF with a weaker NeuMF than the source's, and the write-up
  says so.
- **C3, key claim.** "with a proper hyperparameter selection, a simple dot product substantially outperforms the
  proposed learned similarities" (abstract): at $d = 192$, MF ranks the held-out item better than NeuMF-pre on both
  judged metrics (Table 1 gaps: +0.0201 HR, +0.0174 NDCG).
- **C4, MF against the MLP.** "the dot product substantially outperforms MLP on all datasets, evaluation metrics and
  embedding dimensions" (Sec. 3.3.1); tested at $d = 128$ (Figure 2 gap: 0.7284 − 0.702 = +0.026 HR, 0.4519 − 0.426
  = +0.026 NDCG).
- **C5, MF against GMF.** "the GMF results reported in [16] are much worse than our MF results" (Sec. 3.3.3); tested at
  $d = 64$ (gap to NCF's GMF at factor 64: about +0.021 HR, +0.017 NDCG).
- **C6, iALS.** Tuned iALS reaches 0.730 / 0.453 at $d = 192$ (Rendle 2022 Table 5, mean of 10 runs) and is "very
  close" to SGD-trained MF (Sec. 4.2).
- **C7, EASE.** EASE with $\lambda = 1{,}320$ reaches 0.7192 / 0.4494 (Dacrema Table 7; Anelli Table 1 identical), and
  tuned iALS "outperforms EASE [27] and SLIM [20] on all metrics" (Rendle 2022 Sec. 4.2; gaps +0.011 HR, +0.004 NDCG).

Synthetic data (Rendle Sec. 4, Figure 3), reduced grid $d \in \{16, 32, 64\}$, users
$M \in \{4000, 8000, 16000, 32000\}$, width multiplier $w \in \{1, 4\}$ (hidden layers $[2dw, dw, dw/2]$):
- **S1, the NCF-width MLP misses the dot product.** With $w = 1$, the approximation error (RMSE of the MLP minus RMSE
  of the dot product, fresh embeddings) stays above 0.01, the paper's "very significant" threshold, in all 12 cells;
  Figure 3 gives 0.0469 to above 0.10 there.
- **S2, levels.** Each cell's error matches the Figure 3 value.
- **S3, scaling.** More data and more width reduce the error, larger $d$ raises it: "the number of samples needed
  scales polynomially with the increasing dimensions and reduced error" (Sec. 4.2).

Figure 3 values used as targets (fresh set, mean of 5 runs, read from the PDF's vector paths; "> 0.10" marks a curve
above the plotted range):

| $d$, $w$ | $M$ = 4000 | 8000 | 16000 | 32000 |
|---|---|---|---|---|
| 16, 1 | 0.0573 | 0.0528 | 0.0484 | 0.0483 |
| 32, 1 | 0.0589 | 0.0545 | 0.0493 | 0.0469 |
| 64, 1 | > 0.10 | 0.0743 | 0.0538 | 0.0503 |
| 16, 4 | 0.0271 | 0.0188 | 0.0133 | 0.0087 |
| 32, 4 | 0.0898 | 0.0526 | 0.0317 | 0.0209 |
| 64, 4 | > 0.10 | > 0.10 | 0.0795 | 0.0418 |

### Statistics and how users and seeds are combined

- **Per-user metrics.** For arm $a$, seed $s$ and user $u$: $h_{a,s,u}$ and $n_{a,s,u}$, the expected HR@10 and
  NDCG@10 of that user under the tie rule (Protocol). An arm's value is $\bar h_a = \frac{1}{S_a}\sum_s
  \frac{1}{6040}\sum_u h_{a,s,u}$: users weighted equally, as NCF averages per user, then the mean over the arm's
  $S_a$ seeds; $\bar n_a$ likewise.
- **Level claims (C1, C2, C6, C7a).** Point estimate $\bar h_a$, $\bar n_a$ against the published value. Same test
  users on both sides, so user resampling plays no part; the tolerance covers seed noise and implementation detail.
  The seed SD is reported beside.
- **Comparisons (C3, C4, C5, C7b and every ablation pair).**
  $\Delta = \frac{1}{6040}\sum_u\big(\frac{1}{S_A}\sum_s h_{A,s,u} - \frac{1}{S_B}\sum_s h_{B,s,u}\big)$, and the same
  for NDCG. Uncertainty: two-way bootstrap (Davison and Hinkley 1997, Sec. 3.8) with $B = 2{,}000$ replicates; in
  replicate $b$, draw 6,040 users with replacement (one draw shared by every arm, so comparisons stay paired) and,
  for each arm independently, $S_a$ seeds with replacement from its seeds; percentile 95 % interval. All draws come
  from `numpy.random.Generator(SeedSequence([2026, 777]))` in a fixed order. Deterministic arms (ItemPop, EASE)
  have one seed.
- **Reading of a comparison**, per metric: *superior* when the interval lies above 0; *contradicted* when it lies
  below 0; *inconclusive* otherwise. C3, C4 and C5 need superiority on both metrics.
- **Power.** Over 6,040 users the binomial SE of one arm's HR at 0.73 is 0.0057 (screen). For a paired difference
  the SE is $\sqrt{q/6040}$ with $q$ the share of users on which the two arms disagree; two arms with HR near 0.71
  and 0.73 whose per-user hits correlate at 0.5 to 0.75 disagree on 0.10 to 0.20 of the users, giving 0.0041 to
  0.0058. Seed noise adds about 0.002 [assumed seed SD 0.003 per run, 8 and 4 seeds]. A true gap of 0.020 (C3, HR) is
  then detected with power 0.9 or more; NDCG gaps of 0.017 have higher power (per-user NDCG SD 0.33 for ItemPop in
  the screen, paired SD lower). C7b's NDCG gap of 0.004 has power near 0.3: the claim is reported, and only its HR
  part carries a tolerance.

### Targets

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| Pipeline | ItemPop HR@10 / NDCG@10 | 0.4535 / 0.2543 (Rendle Table 1) | 0.4535 / 0.2543 (screen and `run --part base`) | within ±0.0005 | yes |
| C1a | MF $d = 192$, 8 seeds, HR / NDCG | 0.7294 / 0.4523 (Rendle Table 1) | 0.7275 / 0.4524 (seed SD 0.0013 / 0.0014) | HR 0.7224 to 0.7364, NDCG 0.4473 to 0.4573 | yes |
| C1b | MF $d = 128$, 4 seeds | 0.7284 / 0.4519 (Fig. 2) | 0.7285 / 0.4512 (seed SD 0.0017 / 0.0011) | ±0.007 HR, ±0.005 NDCG | yes |
| C1c | MF $d = 64$, 4 seeds | 0.7257 / 0.4470 (Fig. 2) | 0.7245 / 0.4479 (seed SD 0.0027 / 0.0010) | ±0.007 HR, ±0.005 NDCG | yes |
| C2 | NeuMF-pre-192, Dacrema configuration, 4 seeds | 0.7093 / 0.4349 (Dacrema Table 7) | 0.7098 / 0.4339 (seed SD 0.0028 / 0.0010) | HR ≥ 0.6893 and NDCG ≥ 0.4169 (one-sided; covers the three published reruns) | yes |
| C3 (key) | $\Delta$ = MF-192 − NeuMF-pre-192, HR and NDCG | +0.0201 / +0.0174 (Rendle Table 1) | HR +0.0177 [+0.0110, +0.0244], NDCG +0.0185 [+0.0144, +0.0224], both superior | both 95 % intervals above 0 | yes |
| C4 | $\Delta$ = MF-128 − MLP-128 | +0.026 / +0.026 (Fig. 2) | +0.0385 [+0.0303, +0.0467] / +0.0368 [+0.0316, +0.0418], superior | both intervals above 0 | yes |
| C5 | $\Delta$ = MF-64 − GMF-64 | about +0.021 / +0.017 (Fig. 2; NCF Fig. 4) | +0.0315 [+0.0244, +0.0387] / +0.0277 [+0.0232, +0.0320], superior | both intervals above 0 | yes |
| C6 | iALS $d = 192$, 10 seeds | 0.730 / 0.453 (Rendle 2022 Table 5) | 0.7299 / 0.4528 (seed SD 0.0009 / 0.0005) | ±0.007 HR, ±0.005 NDCG | yes |
| C6, reported | $\Delta$ = iALS − MF-192 | +0.001 / +0.001 (Table 5) | +0.0024 [−0.0017, +0.0069] / +0.0004 [−0.0026, +0.0034], inconclusive | reported with interval | n/a |
| C7a | EASE, $\lambda = 1{,}320$ | 0.7192 / 0.4494 (Dacrema Table 7) | 0.7192 / 0.4494 | ±0.002 HR, ±0.002 NDCG (deterministic model) | yes |
| C7b | $\Delta$ = iALS − EASE (holdout $\lambda$, which is 1,320) | +0.011 / +0.004 (Rendle 2022 Table 5) | HR +0.0107 [+0.0054, +0.0166] superior; NDCG +0.0034 [+0.0005, +0.0067] superior | HR interval above 0; NDCG reported | yes |
| S1 | approximation error, $w = 1$, 12 cells | 0.0469 to > 0.10 (Fig. 3) | 0.0435 to 0.1142 | above 0.01 in all 12 cells | yes |
| S2 | approximation error, 24 cells | Fig. 3 table above | 24 of 24 cells match (table under Ablation results) | a cell matches when within max(0.01, 25 % of the target), or above 0.08 for a "> 0.10" target; S2 matches when at least 20 of 24 cells do | yes |
| S3 | scaling | Sec. 4.2, Fig. 3 | Spearman −1.00 for each $d$; at 32,000 users and $w = 4$: 0.0422 > 0.0204 > 0.0096; width lowers the error at 32,000 for $d$ = 16 (0.0476 to 0.0096) and 32 (0.0435 to 0.0204) | for $w = 4$, Spearman correlation of error with $M$ at most −0.8 for each $d$; at $M = 32{,}000$, $w = 4$: error($d$ = 64) > error(32) > error(16); at $M = 32{,}000$, error($w$ = 4) < error($w$ = 1) for $d$ = 16 and 32 | yes |

**Verdict: reproduced.** C1a, C2, C3, C4, C5, C6, C7a, S1 and S3 match, and so do C1b, C1c, C7b and S2. Figure
`results/figures/fig2_mf_vs_ncf.png` puts the reproduced MF curve and NCF arms beside Rendle's Figure 2;
`results/figures/fig3_synthetic.png` does the same for Figure 3 with the A10 control.

**Verdict rule.** `reproduced` when C1a, C2, C3, C4, C5, C6, C7a, S1 and S3 match; `partly-reproduced` when C3
matches and another target misses, or when C3 is inconclusive with both point estimates above 0;
`not-reproduced` when C3 is contradicted on either metric, or inconclusive with a point estimate at or below 0.

**Reading for the verified scorecard** (decided now, applied by the verified pass):
- BASE: 2 when C3 is superior on both metrics and both intervals of MF-192 minus the A1 NeuMF and of MF-192 minus
  EASE (holdout $\lambda$) lie above 0; 0 when an interval of MF-192 minus NeuMF-pre, minus the A1 NeuMF, or minus
  EASE lies below 0 (gate: simplification); 1 in every other case (MF matches the strongest alternative within
  noise). iALS counts as the same family (dot product, other loss), so a tie with it leaves BASE unchanged. A
  reversal under full ranking (A5) enters the red flags.
- COST: 2 when `uv run python -m ncf_vs_dot_product.run --part base` completes E1 from the fetched data within 60 minutes on the
  8-core CPU (wall time in `results/timing.json`); 1 otherwise.
- THEORY: 2 when (i) S1 and S3 match and the bilinear control (A10) stays within 0.002 of its least-squares floor in
  every cell, so the MLP's gap is one of structure, and (ii) the low-rank check holds on MovieLens: MF's HR@10 gain from
  $d = 96$ (A4) to $d = 192$ (C1a) has a two-way bootstrap 95 % interval whose upper end lies below 0.005, and no MF
  minus EASE interval lies below 0, so a full-rank item-item model finds no structure the rank-192 model misses;
  1 otherwise.
- GOAL 1, PARAMS 0, READ 0 and UNC 0 carry over unless the runs give new evidence.

**Readings applied** (`results/comparisons.json`, `verified_readings`): BASE 1 (EASE within noise on NDCG); THEORY
1 (condition (i) fails at A10, $d = 64$; condition (ii) holds); COST 2 by the plan's rule, which the pod met on 8
workers in 36.9 min, and 1 by the rubric's current anchor, which asks for a 4-thread run (the verified pass uses the
pre-set 2 and records 1 as the judge's alternative reading).

### Ablation results

Each $\Delta$ is a two-way bootstrap 95 % interval, HR@10 then NDCG@10; levels are seed means.

| # | Result | Reading |
|---|---|---|
| A1 | Holdout search of 15 configurations: GMF Adam 0.001, 4 negatives, 7 epochs; MLP Adam 0.0005, 8 negatives, 14 epochs; NeuMF SGD 0.001, 4 epochs (holdout HR 0.7369). Final pipeline, 2 seeds: NeuMF-A1 0.7049 / 0.4323 (seed SD 0.0088 / 0.0010). MF-192 minus NeuMF-A1: +0.0226 [+0.0117, +0.0336] / +0.0200 [+0.0154, +0.0247] | superior: the claim holds under equal tuning |
| A2 | MF-192 with the NCF recipe: holdout picks 3 epochs; 0.6959 / 0.4196 (4 seeds). Minus NeuMF-pre: −0.0139 [−0.0214, −0.0069] / −0.0143 [−0.0188, −0.0100]. MF-192 with Rendle's recipe minus this arm: +0.0316 [+0.0251, +0.0385] / +0.0328 [+0.0283, +0.0372]. Outside the plan, minus NeuMF from scratch (same recipe, A8): +0.0085 [−0.0002, +0.0166] / +0.0039 [−0.0016, +0.0091] | contradicted: the recipe carries the gain |
| A3 | MF-192 without biases 0.7263 / 0.4501 (8 seeds); MF-192 minus it +0.0012 [−0.0019, +0.0042] / +0.0023 [+0.0002, +0.0045] | biases add a little NDCG, nothing measurable on HR |
| A4 | MF-96 0.7272 / 0.4492, MF-32 0.7124 / 0.4352, MF-16 0.6880 / 0.4120, each within ±0.007 / ±0.005 of Fig. 2 (0.7273 / 0.4500, 0.7135 / 0.4366, 0.6887 / 0.4123); iALS-64 0.7222 / 0.4448 against 0.722 / 0.445. MF-192 minus MF-96: +0.0002 [−0.0036, +0.0039] / +0.0032 [+0.0007, +0.0057]. The pod's timing left MF-64 and MF-128 in E1 | Figure 2's curve reproduces at every $d$; HR is flat from $d = 96$ |
| A5 | Full ranking: C3 +0.0124 [+0.0073, +0.0172] / +0.0054 [+0.0027, +0.0080], C4 +0.0192 [+0.0137, +0.0249] / +0.0102 [+0.0070, +0.0133], C5 +0.0121 [+0.0065, +0.0176] / +0.0056 [+0.0029, +0.0083]. Kendall's tau between the sampled and full orders of the 10 E1 arms: 0.55 (HR), 0.73 (NDCG). Full HR@10: EASE 0.1075, MF-192 0.1044, iALS 0.1041, MF-128 0.1023, MF-64 0.0987, NeuMF-pre 0.0920, GMF 0.0866, MLP 0.0831, ItemPop 0.0414. MF-192 minus EASE −0.0031 [−0.0085, +0.0020] / −0.0020 [−0.0048, +0.0007]; iALS minus EASE −0.0034 [−0.0078, +0.0010] / −0.0019 [−0.0039, +0.0001] | C3 to C5 hold on the full ranking; EASE moves from fifth to first by point estimate (red flag 2) |
| A6 | Best test epoch minus fixed epoch, HR, mean over seeds: GMF-64 0.0070, MLP-128 0.0019, NeuMF-pre-192 0.0021, MF-192 0.0024 (MF logged every 16 epochs) | test-epoch selection explains about a tenth of the 0.020 gap between NCF's 0.730 and this NeuMF-pre |
| A7 | MLP-64 $w = 1$ (holdout 13 epochs) 0.6871 / 0.4135, $w = 4$ (12 epochs) 0.6933 / 0.4204, 2 seeds each. MF-64 minus each: +0.0374 [+0.0293, +0.0456] / +0.0344 [+0.0289, +0.0401] and +0.0312 [+0.0213, +0.0412] / +0.0274 [+0.0220, +0.0330] | superior at both widths; the MLPs use NCF's recipe and MF-64 Rendle's, so the gap mixes combiner and recipe |
| A8 | NeuMF from scratch, holdout 6 epochs: 0.6873 / 0.4156 (2 seeds), below NCF Table 2 without pretraining (0.705 / 0.426) and Anelli (0.695 / 0.421). NeuMF-pre minus it: +0.0225 [+0.0140, +0.0304] / +0.0183 [+0.0131, +0.0233] | pretraining from GMF and MLP is worth about 0.02 |
| A9 | Below the table | mechanism unconfirmed in the planned form |
| A10 | Bilinear model, same optimiser: error 0.0005 to 0.0007 ($d = 16$), 0.0021 to 0.0024 ($d = 32$), 0.0059 to 0.0072 ($d = 64$) over $M$ = 4,000 to 32,000; within 0.002 of the floor $0.85\,d^2/(180M)$ in the 8 cells with $d \le 32$ and in none with $d = 64$ | the MLP's gap is one of structure at $d \le 32$; at $d = 64$ the budget leaves 0.006, far below the MLP's 0.042 to 0.24 |
| A11 | The holdout grid picks $\lambda = 1{,}320$ (holdout HR 0.7396, best of nine), so EASE-holdout equals EASE-1320 | difference 0 |

Reproduced Figure 3 values (fresh set, mean of 2 repeats; targets in the table under Claims):

| $d$, $w$ | $M$ = 4000 | 8000 | 16000 | 32000 |
|---|---|---|---|---|
| 16, 1 | 0.0558 | 0.0562 | 0.0520 | 0.0476 |
| 32, 1 | 0.0578 | 0.0510 | 0.0487 | 0.0435 |
| 64, 1 | 0.1142 | 0.0686 | 0.0573 | 0.0504 |
| 16, 4 | 0.0288 | 0.0195 | 0.0143 | 0.0096 |
| 32, 4 | 0.0896 | 0.0524 | 0.0333 | 0.0204 |
| 64, 4 | 0.2406 | 0.1486 | 0.0765 | 0.0422 |

Reading of the ablations: A1 leaves MF superior and A2 does not, so C3 holds as a statement about the dot product
trained with Rendle's recipe; under one recipe (NCF's, no pretraining) the dot product and NeuMF tie within noise. A5
keeps C3 on the full ranking. A6 attributes a tenth of NCF's published edge to test-epoch selection. E2 and A10
confirm the MLP's data hunger on synthetic data; A9 leaves GMF's broken regularisation unconfirmed in the planned form.

A9 (this desktop, 2 seeds, 128 epochs each; `results/ablations/runs_A9.json`), mechanism unconfirmed in the planned
form. With $\mathbf w$ free, $\lVert\mathbf w\rVert$ rises from 6.8 after epoch 1 to a peak near 49 at
epoch 33 and ends at 40.9 (Spearman with epoch $-0.07$ and $-0.10$), and the mean squared embedding norm rises too,
from 0.61 to 3.21 (Spearman $+1.0$): the data term outweighs the L2 penalty at $\lambda = 0.005$, so the embeddings
grow while $\mathbf w$ grows. This GMF reaches HR@10 0.689 and 0.678 (NDCG 0.416 and 0.413). With $\mathbf w$
penalised per example, the penalty acts 8.95 million times per epoch on a parameter shared by every example and
drives $\lVert\mathbf w\rVert$ from 8 to 0.01 within the first epoch; the embeddings then shrink by a further 25 %
over the last 32 epochs and HR@10 falls to 0.041 and 0.036. Both reading conditions of the plan fail.

## Reproduction

Status: reproduced (2026-12-17). E1, E2 and A1 to A8 ran on a rented CPU pod (`pod/run_on_pod.sh`; Axel's order of
2026-12-17 sends all compute to RunPod because other projects share this PC); A9, the tests and the final `report`
ran on the desktop.

### Data

Four files, fetched by `fetch.py` into `data/` (ignored by git), each checked against its sha256; a mismatch stops
the run. The front-matter hash is the sha256 of the manifest: one line per file, `<sha256>  <file name>\n` (two
spaces, LF), lines sorted by file name in byte order.

| File | URL | Bytes | sha256 | Use |
|---|---|---|---|---|
| `ml-1m.train.rating` | `https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/4aab159e81c44b062c091bdaed0ab54ac632371f/Data/ml-1m.train.rating` | 20,982,911 | `7fb2920a6977c7e6f16517e76ffabebca7b5558a8189436e2c37bbb824532cd7` | training rows |
| `ml-1m.test.rating` | same folder, `ml-1m.test.rating` | 128,039 | `231ae11eb060b643a8c58c063cd17ffc743b54f569afb073d1abb6cf126b88b5` | one held-out row per user |
| `ml-1m.test.negative` | same folder, `ml-1m.test.negative` | 2,891,424 | `127853228a76b7d21c0481e8ef8d00dd009cd5c88670dbdd9e9debfdb9f93de4` | sampled candidates |
| `ml-1m.zip` | `https://files.grouplens.org/datasets/movielens/ml-1m.zip` | 5,917,549 | `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20` | raw ratings, for the split checks in the tests (md5 `c4d9eecfca2ab87c1945afe126590906`, equal to GroupLens' `ml-1m.zip.md5`) |

**Licence.** The ML-1M README (inside the zip and at `https://files.grouplens.org/datasets/movielens/ml-1m-README.txt`)
allows "any research purposes" under four conditions: no statement of endorsement by the University of Minnesota or
GroupLens, acknowledgement of the data set in publications (cite Harper and Konstan 2015), no redistribution without
separate permission, and no commercial or revenue-bearing use without permission. The NCF split files are derived
from ML-1M and hosted in an Apache-2.0 repository; this case downloads them from their source, uses them for research
only, and never commits them. The GroupLens server's certificate chain fails under the Windows certificate store and
under Python's default store (screen); `fetch.py` downloads through `urllib` with the `certifi` CA bundle.

**Loading and cleaning** (in code, each step logged with counts):
- Rating files: tab-separated `user item rating timestamp`, all integers; every row is a positive (rating ignored).
- Negatives: line $k$ starts with `(user,item)` equal to test row $k$, then 99 item ids. Remove the test item from its
  own list where it appears (156 users), leaving 98 negatives there; this matches NCF's `evaluate.py`, which stores
  the candidates as dictionary keys, so the duplicate collapses.
- Universe: 6,040 users (ids 0 to 6039, raw id minus 1) and 3,706 items (ids 0 to 3705). Two test items have no
  training row (user 45, item 1805; user 1811, item 3569); they stay, and every model scores them from its initial
  parameters.
- Nothing else is dropped.

### Screen (run before any model, 2026-12-16)

A throwaway script (deleted afterwards) downloaded the four files, hashed them and looked at them; the only scores
computed were item popularity counts, as a check of the evaluation rule against published numbers.
- **Files**: sizes equal the GitHub listing of the NCF `Data` folder; the zip's md5 equals GroupLens'. Python's
  default certificate store rejects `files.grouplens.org` ("unable to get local issuer certificate"), `curl` under
  Windows schannel too (`SEC_E_UNTRUSTED_ROOT`); `certifi` succeeds.
- **ML-1M**: `ratings.dat` has 1,000,209 rows, 6,040 users, 3,706 movies, ratings 1 to 5, timestamps 2000-04-25 to
  2003-02-28 (UTC); 20 to 2,314 ratings per user (median 96); no duplicate user-movie pair. NCF Table 1 states the
  same counts.
- **Split**: train 994,169 rows, test 6,040 rows (one per user), together the full 1,000,209. Train rows are sorted
  by user, and within every one of the 6,040 users by timestamp, newest first (as the comment in Rendle's
  `create_hold_out.pl` says). NCF user id = raw id − 1 for all 6,040 users (their timestamp and rating multisets
  match); NCF item ids follow the order of first appearance in `ratings.dat` (3,615 of 3,615 items with a unique
  matching key agree).
- **"Last" item**: the test timestamp is later than all of the user's training rows for 3,496 users, equal to the
  latest training timestamp for 2,544 (42 %), earlier for none. 2,483 users have two or more training rows at their
  latest training timestamp, so the holdout's "latest" row is the first such row in file order.
- **Negatives**: 99 per line for all 6,040 lines (NCF's README says 99; the NCF paper, Rendle et al. and Anelli et al.
  describe 100), no duplicates within a line, none among the user's training items, all 3,706 items used; in 156
  lines one negative equals the user's own test item.
- **Items and users**: 2 items appear only in the test file; after the holdout is taken, 3 items have no
  holdout-training row; 293 items have fewer than 5 training rows; the most frequent item has 3,405; density 4.44 %.
  Training rows per user: 19 to 2,313, median 95. Full-ranking candidate sets: 1,393 to 3,687 items per user
  (median 3,611).
- **Evaluation rule against published numbers**: ItemPop (training counts, no fit) gives 0.4535 / 0.2543 with the
  test item removed from its own negatives and ties scored by their expected value, equal to Rendle Table 1; the same
  dedupe with ties counted against the test item (the order of NCF's `evaluate.py` under Python 3) gives 0.4531 /
  0.2541 (Dacrema 2019 Table 6: 0.4531 / 0.2542); ties in its favour give 0.4538 / 0.2545; without the dedupe and
  with ties against it, 0.4520 / 0.2526. 409 users have a popularity tie between their test item and a negative
  after the dedupe (556 before it, the 156 duplicates included). A random ranker's expected HR@10 is 0.1000.
- **Noise scale**: per-user NDCG@10 SD for ItemPop 0.329; binomial SE of HR over 6,040 users 0.0059 at 0.70 and
  0.0057 at 0.73.
- **Published figures read from their vector paths** (PyMuPDF on the arXiv PDFs; the axis calibration uses the
  gridlines): Rendle Figure 2 returns MF 0.6887, 0.7135, 0.7257, 0.7273, 0.7284, 0.7294 (HR) and 0.4123, 0.4366,
  0.4470, 0.4500, 0.4519, 0.4523 (NDCG) at $d$ = 16, 32, 64, 96, 128, 192, and returns NCF's published MLP (0.671,
  0.684, 0.692, 0.702) and NeuMF values (Table 2) to the third decimal, which validates the reading. NCF Figure 4
  returns GMF 0.642, 0.692, 0.712, 0.704 (HR) and 0.371, 0.414, 0.435, 0.430 (NDCG) at factors 8 to 64 with a text-based
  calibration that reads NCF's MLP values 0.001 low. Figure 3 values are in the table under Claims.

### Protocol

Two experiments: E1 on MovieLens (C1 to C7), E2 on synthetic data (S1 to S3).

**Splits.**
- *Test*: the NCF split as published, with the dedupe above.
- *Holdout* (used only by the EASE grid and by ablations A1, A2, A7, A8): the first row of each user in the train file
  (the latest training interaction; the row Rendle's `create_hold_out.pl` takes) is the holdout item, the remaining
  988,129 rows are the holdout-training set, and 99 holdout negatives per user are drawn uniformly without replacement
  from the items absent from the user's train-file rows and different from the holdout item (Rendle's rule, which can
  draw the user's test item; his script drew 100), with `numpy.random.Generator(SeedSequence(2026))`. The holdout
  files go to `data/holdout/` and their hashes to `results/`.

**Evaluation** (one function for every arm and split). For user $u$, with $s_t$ the score of the held-out item and
$N_u$ its negatives: $g_u = \#\{j \in N_u : s_j > s_t\}$, $e_u = \#\{j \in N_u : s_j = s_t\}$, and

$$h_u = \frac{1}{e_u + 1}\sum_{k=0}^{e_u}\mathbb 1\{g_u + k < 10\}, \qquad n_u = \frac{1}{e_u + 1}\sum_{k=0}^{e_u}\frac{\mathbb 1\{g_u + k < 10\}}{\log_2(g_u + k + 2)} .$$

Scores in float64 for ItemPop, MF, iALS and EASE; the torch arms are scored by their logits (pre-sigmoid) cast to
float64. Full ranking (A5): $N_u$ = every item absent from the user's train-file rows other than the held-out item.

**E1 arms** (settings as in The elegant solution and Baselines):

| Arm | Seeds | Epochs or sweeps | Notes |
|---|---|---|---|
| ItemPop | 1 | none | |
| MF-192, MF-128, MF-64 | 8, 4, 4 | 256 | numba kernel; negatives and shuffles drawn in NumPy outside the kernel; float64 |
| iALS-192 | 10 | 12 | NumPy; one $192 \times 192$ solve per user and per item per sweep |
| EASE | 1 per $\lambda$ | closed form | grid on the holdout, selection by holdout HR@10 (NDCG@10 breaks ties), final fit on the full train file; plus $\lambda = 1{,}320$ |
| GMF-64 → MLP-128 → NeuMF-pre-192 | 4 pipelines | 10, 10, 10 | PyTorch; one pipeline per seed gives all three arms; dense gradients |

- Each arm trains once per seed on the full train file and is scored once on the test candidates after its fixed
  number of epochs. For A6 only, the NCF arms and MF also log the test metrics after every epoch (MF every 16 epochs)
  to `results/test_curves/`; no choice reads these files.
- Seeds: arm $a$, seed $s$ uses `SeedSequence([2026, a_id, d, s])` for NumPy draws and its first 32-bit word for
  `torch.manual_seed`, with `a_id` the arm's row in the E1 arms table counted from 0 (ItemPop 0 to the NCF
  pipeline 4) and $d$ the arm's embedding dimension (192 for the NCF pipeline); numba kernels draw nothing.
- Scheduling: one `ProcessPoolExecutor` with 8 single-threaded workers (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS` and `NUMBA_NUM_THREADS` set to 1 before imports, `torch.set_num_threads(1)`), jobs sorted
  longest first: the four NCF pipelines, then MF-192, MF-128, MF-64, iALS seeds and EASE. The fallback under Compute
  budget can give the pipelines 2 threads each.
- Outputs: `results/metrics.json` (per arm and seed: HR, NDCG, training loss, wall time), `results/per_user/`
  (per-user $h$ and $n$ as float32 `.npz`, 48 kB per run), `results/comparisons.json` (each $\Delta$ with its
  interval and reading), `results/figures/fig2_mf_vs_ncf.png` (reproduced points beside Figure 2's), and
  `results/timing.json`.

**E2, synthetic study** (generator and MLP of `approx_dot.py`):
- Generator: label noise $\sigma_{\text{label}} = 0.85$ and $\sigma_{\text{emb}} = \big((1.13^2 - 0.85^2)/d\big)^{1/4}$,
  so that $\mathrm{Var}(y) = \sigma_{\text{label}}^2 + d\,\sigma_{\text{emb}}^4 = 1.13^2$ (the always-0 model's RMSE
  matches Netflix's 1.13) and the dot product's RMSE is 0.85. Users $P \in \mathbb R^{M \times d}$ and items
  $Q \in \mathbb R^{N \times d}$, $N = M$, entries $N(0, \sigma_{\text{emb}}^2)$; $100M$ user-item pairs drawn without
  replacement (`Generator.choice(M*N, 100*M, replace=False)`), $y = \langle\mathbf p, \mathbf q\rangle + \varepsilon$,
  $\varepsilon \sim N(0, 0.85^2)$; 90 % train, 10 % test; a fresh set of 100,000 tuples with embeddings drawn anew
  for every tuple. Pairs are stored as index arrays and embeddings gathered per batch.
- MLP: input the concatenation $[\mathbf p; \mathbf q] \in \mathbb R^{2d}$, dense ReLU layers $[2dw, dw, dw/2]$, linear
  output; Glorot-uniform weights and zero biases (tf.keras defaults); Adam, learning rate 0.001, $\beta_1 = 0.9$,
  $\beta_2 = 0.999$, $\epsilon = 10^{-7}$ (tf.keras defaults); squared loss; batch 256; 32 epochs, shuffled; final
  weights kept.
- Metric: RMSE of the MLP minus RMSE of the exact dot product on the same tuples, on the test set and on the fresh
  set (Figure 3's solid lines are the fresh set; targets use it).
- Grid: $d \in \{16, 32, 64\}$, $M \in \{4000, 8000, 16000, 32000\}$, $w \in \{1, 4\}$: 24 cells, 2 repeats each
  (Rendle: 5), seeds `SeedSequence([2026, 7, d, M, w, r])`; the cell value is the mean of the repeats, the range is
  reported. Outputs: `results/synthetic.json` and `results/figures/fig3_synthetic.png` with Figure 3's values
  overlaid.

**Diagnostics for the verified scorecard** (computed by `run` and `ablations`, thresholds under Results): the MF
dimension curve (C1 and A4), the MF − EASE intervals, the MF-192 minus A1 NeuMF intervals, S1 and S3, the bilinear
control A10, and the wall time of E1.

### Ablations: one per competing explanation of "a tuned dot product beats learned similarities"

Each ablation reports its $\Delta$ against the named arm with the two-way bootstrap, on the NCF protocol unless
stated.

| # | Explanation | Arm | Reading | Time |
|---|---|---|---|---|
| A1 | Unequal tuning: MF's settings came from a larger search than the NCF arms' | Holdout search for the NeuMF pipeline: Adam learning rate {0.0005, 0.001, 0.005} × negatives {4, 8} for the GMF and MLP stages (6 configurations each, epochs chosen on holdout HR@10 up to 20); the best GMF and MLP feed NeuMF, whose SGD learning rate {0.0005, 0.001, 0.005} and epochs (up to 20) are chosen the same way; final pipeline on the full train file, 2 seeds | C3's $\Delta$ against the tuned NeuMF: superior keeps the claim under equal tuning; an interval containing 0 puts MF's edge on tuning | ~3 h |
| A2 | The training recipe (per-example SGD, 256 epochs, L2, 8 uniform negatives) carries the gain | MF-192 trained with the NCF recipe: Adam 0.001, batch 256, 4 negatives absent from the user's rows, $N(0, 0.01^2)$ init, no L2, epochs chosen on the holdout up to 20; 4 seeds | superior to NeuMF-pre: the combiner carries the gain; inconclusive or below: the recipe does | ~1 h |
| A3 | Explicit biases | MF-192 without $b$, $b_u$, $b_i$ (192 factors), Rendle's other settings; 8 seeds | $\Delta$ to MF-192 | ~15 min |
| A4 | Embedding dimension (Figure 2 curve) | MF at $d \in \{16, 32, 96\}$ and iALS at $d = 64$, 4 seeds | MF levels against Fig. 2 (±0.007 / ±0.005); iALS-64 against 0.722 / 0.445 (Rendle 2022 Sec. 4.2); the $d = 96$ value feeds THEORY | ~15 min |
| A5 | The sampled metric favours MF (Krichene and Rendle 2020) | Full-ranking HR@10, NDCG@10 and AUC for every E1 arm and seed, computed inside the E1 jobs | C3 to C5 recomputed; Kendall's tau between the sampled and full orders of the arms; a reversal of C3 is recorded as a red flag | inside E1 |
| A6 | Published NCF numbers are optimistic because epochs were picked on the test set | From the per-epoch test logs: max over epochs minus the fixed-epoch value, per NCF arm and seed | compare the optimism with the 0.021 gap between NCF's 0.730 and Dacrema's 0.7093 | none extra |
| A7 | The NCF MLP is too narrow (Rendle Sec. 4: width matters) | MLP at $d = 64$ with Rendle's widths $w = 1$ ([128, 64, 32]) and $w = 4$ ([512, 256, 128]), NCF recipe, epochs chosen on the holdout up to 20, 2 seeds; against MF-64 | superior MF at both widths: the gap survives a 4× wider MLP at this data size | ~2 h |
| A8 | Pretraining acts as an ensemble (Rendle Sec. 3.3.2) | NeuMF-192 trained from scratch with Adam 0.001, epochs chosen on the holdout up to 20, 2 seeds | level against NCF Table 2 without pretraining (0.705 / 0.426) and Anelli's rerun (0.695 / 0.421); $\Delta$ to NeuMF-pre | ~1.2 h |
| A9 | GMF's free weight vector defeats L2 (Rendle Eq. 7) | GMF-64 trained with MF's SGD settings ($\eta = 0.002$, $m = 8$, 128 epochs) and $\lambda = 0.005$ on $P$, $Q$ only, against the same with $\mathbf w$ penalised too; norms logged every epoch; 2 seeds | mechanism confirmed when, with $\mathbf w$ free, $\lVert\mathbf w\rVert$ rises and the mean squared embedding norm falls over the epochs (Spearman with epoch ≥ 0.9 and ≤ −0.9) while both settle (relative change below 5 % over the last 32 epochs) when $\mathbf w$ is penalised | ~10 min |
| A10 | The MLP's synthetic gap is an optimisation budget | Bilinear model $\hat y = \mathbf p^\top W \mathbf q + c$, $W \in \mathbb R^{d \times d}$, same optimiser, batch and epochs, on the 12 $(d, M)$ cells of E2, 1 repeat | error within 0.002 of the least-squares floor $0.85\,d^2/(180M)$ (noise SD times parameters over twice the training size) in every cell: the gap is one of structure | ~10 min |
| A11 | EASE's regulariser | EASE at the holdout-chosen $\lambda$ against $\lambda = 1{,}320$ | difference reported | seconds |

Reading: C3 stands as a statement about combiners when A1 and A2 leave MF superior; A5 says whether it also holds
on the full ranking; A6 measures how much of the published NCF level came from test-set selection; A7, A9 and A10
test the two mechanisms Rendle et al. offer (MLP data hunger, GMF's broken regularisation).

Run order (Lead decision, 2026-12-17): every ablation is planned; A1, A2, A5 and A10 run first (A1 feeds the
verified BASE, A2 the reading of C3, A5 the red flags, A10 THEORY), then A3, A4, A6, A7, A8, A9 and A11. The four
ablations estimated at an hour or more (A1, A2, A7, A8) run on a rented 16-vCPU Linux pod (RunPod, approved by
Axel, run by the Lead), the others on the 8-core machine of E1.

### Tests (pytest, before the full run)

- **Evaluation, exact values**: a constructed score vector with the held-out item at rank $r$ gives $h = \mathbb
  1\{r \le 10\}$ and $n = 1/\log_2(r + 1)$; with 8 higher negatives and 2 ties, $h = 2/3$ and
  $n = \frac13\big(1/\log_2 10 + 1/\log_2 11\big)$; the dedupe removes a negative equal to the held-out item.
- **Evaluation against published numbers** (skipped when `data/` is absent): ItemPop gives 0.4535 / 0.2543 (Rendle
  Table 1) within $10^{-4}$, and 0.4531 / 0.2541 with ties counted against the held-out item.
- **Split checks** (skipped without data): train, test and the zip agree (user id = raw − 1; the test timestamp is at
  or after every training timestamp of the user); the holdout row is each user's first train-file row; holdout
  negatives avoid the user's train-file items.
- **Sampled-metric law** (Krichene and Rendle Eq. 18, hypergeometric form): for an item at full rank $r$ among
  $n = 3{,}706$, the share of 20,000 draws of 99 negatives without replacement that put it in the top 10 equals the
  hypergeometric CDF within 3 standard errors, for $r \in \{5, 50, 300\}$.
- **MF kernel**: one SGD step on a 3-user, 4-item example equals the hand-computed update of the script's order; with
  $\lambda = 0$ the training loss falls over 5 epochs on a small problem; the same seed gives identical parameters.
- **MF recovery**: 1,000 users and 300 items, true log-odds $\beta_i + \mathbf p_u^\top \mathbf q_i$ with rank 4,
  $\beta_i \sim N(-2, 0.5^2)$, factors $N(0, 0.7^2)$ (personal part SD 0.98 against 0.5 for popularity), each pair
  positive with probability $\sigma(\cdot)$; MF ($d = 8$, $m = 8$, 64 epochs, Rendle's other settings) ranks each
  user's unobserved items with a mean per-user Spearman correlation of at least 0.7 against the true log-odds, and at
  least 0.15 above the ranking by $\beta_i$ alone.
- **iALS**: one user's solve equals the minimiser of its quadratic found by `scipy.optimize.minimize` within
  $10^{-8}$; the loss $L$ (with $\nu = 1$) never rises over 5 sweeps.
- **EASE**: $\mathrm{diag}\,\hat B = 0$; on a 60-user, 40-item matrix, $\hat B$ equals the solution of Steck's
  constrained problem (Eq. 2, 3) from a generic KKT solve within $10^{-8}$; $\hat B_{ij} = -\hat P_{ij}/\hat P_{jj}$
  off the diagonal (Eq. 8).
- **NCF modules**: parameter counts on 6,040 × 3,706 (GMF-64 623,809; MLP-128 1,288,705; NeuMF-pre-192 1,912,513);
  after pretrained initialisation, the NeuMF logit equals $0.5(\text{GMF logit} + \text{MLP logit})$ within $10^{-6}$
  on random pairs.
- **GMF scaling** (Rendle Eq. 7): outputs unchanged under $(P/a, Q/a, a^2\mathbf w)$, penalty scaled by $1/a^2$.
- **Synthetic generator**: over 100,000 tuples, $\mathrm{Var}(y)$ within 3 SE of $1.13^2$ and the dot product's RMSE
  within 3 SE of 0.85, at $d = 16$ and 64; fresh tuples share no embedding row with $P$ or $Q$.
- **Bilinear recovery**: on the generator with $d = 8$, $M = 2{,}000$, the bilinear model recovers
  $\lVert W - \mathbb I\rVert_F / \lVert\mathbb I\rVert_F < 0.05$ (truth $W = \mathbb I$, $c = 0$).
- **Recommender simulator, outside the dot-product family**: 800 users, 500 items on a circle; item angle
  $\theta_i \sim U(0, 2\pi)$, popularity $\pi_i \sim \mathrm{LogNormal}(0, 1)$; user angle $\varphi_u \sim U(0,
  2\pi)$; each user draws $40 + \mathrm{Poisson}(20)$ distinct items without replacement with weights
  $\pi_i\,e^{2.5\,\mathbb 1\{\text{circular distance}(\varphi_u, \theta_i) < 0.5\}}$, in an order that defines time;
  the last item is held out with 99 uniform negatives. The window kernel has a slowly decaying Fourier series, so no
  small rank reproduces it. The oracle scores are the true log-weights. Every arm (MF $d = 16$, iALS, EASE, GMF, MLP,
  NeuMF, small and short) scores at most the oracle's HR@10 plus 3 SE (a leakage detector), and MF, iALS and EASE
  each beat ItemPop's HR@10 by at least 0.05.
- **No look-ahead**: changing the test files leaves every trained model of a fixed seed unchanged (2-epoch runs).
- **Two-way bootstrap**: on simulated per-user, per-seed differences with true mean 0 (user effects SD 0.3, seed
  effects SD 0.003, 4 and 8 seeds, 6,040 users), the 95 % interval covers 0 in 93 % to 97 % of 400 replications.
- **Synthetic smoke**: $d = 2$, $M = 2{,}000$, $w = 4$, 16 epochs gives an approximation error below 0.03.

Run on 2026-12-17: all 23 tests pass (`uv run pytest`, single-threaded, 2 min 18 s on the loaded desktop; the
bootstrap coverage test alone takes 99 s). The MF recovery test trains 256 epochs: at the planned 64 epochs, SGD
at $\eta = 0.002$ stops at a mean per-user Spearman correlation of 0.52 (256 epochs: 0.87, popularity alone 0.44).

### Project and commands

A uv project in this folder (Python 3.12), package `ncf_vs_dot_product`, pinned in `uv.lock`: numpy 2.5.5, scipy
1.18.1, numba 0.68.1, torch 2.15.0 (CPU build: the PyPI wheel on Windows, the PyTorch CPU index on Linux, set in
`pyproject.toml`), certifi 2026.11.20, matplotlib 3.11.2; dev: pytest 9.2.0. Modules: `fetch`, `data` (loading,
dedupe, holdout), `evaluate` (sampled and full ranking, tie rule), `mf` (numba SGD, GMF variant for A9), `ials`,
`ease`, `ncf` (GMF, MLP, NeuMF and MF in torch, holdout epoch selection), `synth` (generator, MLP, bilinear),
`bootstrap`, `jobs` (one trained model per worker call), `run` (one `--part` per command), `report` (targets,
comparisons, verdict, figures).

```bash
uv sync
uv run python -m ncf_vs_dot_product.fetch                     # four files into data/, sha256 checked
uv run python -m ncf_vs_dot_product.run --part base           # E1 with A5 (full ranking) and A6 (test curves)
uv run python -m ncf_vs_dot_product.run --part synthetic      # E2 and the bilinear control A10
uv run python -m ncf_vs_dot_product.run --part A9             # likewise A1, A2, A3, A4, A7, A8
uv run python -m ncf_vs_dot_product.run --part report         # targets, comparisons, verdict, figures
uv run pytest
```

Every part takes `--workers N` (default 8) and `--smoke` (tiny epochs, a check that the code runs). Outputs:
`results/runs_base.json`, `results/ablations/runs_<part>.json`, `results/synthetic.json`, `results/timing.json`,
per-user values in `results/per_user/<arm>_s<seed>.npz` (float32 HR and NDCG, sampled and full ranking), per-epoch
test logs in `results/test_curves/`, and from `report`: `results/metrics.json` (per arm), `results/targets.csv`,
`results/comparisons.json`, `results/figures/`. The pod script writes its status files and logs to `out/`; those of
the run of 2026-12-17 are kept in `results/pod/` (with `env.txt`, the pod's hardware).

### Compute budget

CPU only, 8 cores, estimates before any run; per-step costs are assumptions, and the first action of `run` is a
one-epoch timing of each job type with all 8 workers busy, logged to `results/timing.json`.

| Step | Estimate |
|---|---|
| Loading, dedupe, holdout, ItemPop | < 1 min |
| EASE: 9-value grid on the holdout, final fits | ~1 min |
| iALS-192, 12 sweeps × 10 seeds | ~10 core-minutes |
| MF-192 × 8, MF-128 × 4, MF-64 × 4, 256 epochs of 8.95 million updates each (numba, ~150 ns per update at $d = 192$) | ~90 core-minutes |
| NCF pipeline, 30 epochs of 19,400 batches, ~3 to 6 ms per batch single-threaded (dense Adam over up to 1.9 million weights) | ~45 to 50 min per seed, 4 seeds |
| Sampled evaluation, per-user arrays, bootstrap | ~2 min |
| E1 wall time on 8 workers (the NCF pipelines are the critical path) | ~55 min |
| E2, 24 cells × 2 repeats plus the A10 control | ~35 min |
| Ablations A1 to A11 | ~8 h; A1 (~3 h) and A7 (~2 h) the largest; A1, A2, A7 and A8 on rented CPU (order under Ablations) |

Fallback, decided now: the first action of `run` times one epoch of each job type with all 8 workers busy; if one
NCF pipeline projects above 60 minutes, the pipelines get 2 threads each (`torch.set_num_threads(2)`) and run first,
with MF and iALS on the cores left; if E1 still projects above 75 minutes, MF-64 and MF-128 move to A4 (C4 and C5
then read those runs). Hyperparameters never change for time.

**Measured on this desktop** (Ryzen 7 7700, 8 cores without SMT, 32 GB, Windows 11; shared with other agents all
day, so every figure is a loaded-machine upper bound):
- MF-192, one epoch of 8.95 million per-example updates: 4.6 to 7.5 s in one process (about 500 to 800 ns per
  update) and 19.5 s with 8 workers busy. The float64 update reads and writes two rows of 1.5 kB at random, so 8
  concurrent MF runs share the memory bandwidth; the plan assumed 150 ns per update. 256 epochs take 20 to 80 min
  per run.
- NCF, one epoch (19,400 batches) with 8 workers busy, at 10:00: GMF-64 72 s, MLP-128 133 s, NeuMF-pre-192 (SGD)
  135 s; a NeuMF step alone takes 3.7 ms with fused Adam. At 11:40, with every case agent running, `run --part base`
  timed the same epochs at about seven times longer and projected a pipeline at 390 min; the fallback set 2 threads
  for the pipelines and moved MF-64 and MF-128 to A4. That run was stopped after its timing step
  (`results/logs/base_local_stopped.log`).
- A9 (4 jobs of 128 GMF epochs on 4 workers): 9.6 min wall.

**Measured on the pod** (RunPod cpu5c: 16 vCPU allowed to the container on an AMD EPYC 9575F host with 128 logical
CPUs; Ubuntu 24.04, Linux 6.8, Python 3.12.3, torch 2.15.0+cpu; 166 min in total, 1.55 USD; `results/pod/`). Every
part exited 0. Only `base` ran alone, so only its time is a clean timing; A1, A2, A7 and A8 shared the 16 vCPU (16
workers), A3 and A4 likewise.

| Part | Workers | Wall time | Notes |
|---|---|---|---|
| base (E1 with A5 and A6) | 8, one thread each | 36.9 min (2,214 s) | `timing.json`: E1 36.85 min, projected 37.3 min; one epoch with 8 workers busy: MF-192 2.7 s, GMF-64 11 s, MLP-128 40 s, NeuMF-pre-192 38 s, one iALS sweep 3.9 s; the fallback did not trigger; the jobs sum to 260 core-minutes |
| A1 | 10 | 82.0 min | beside A2, A7, A8 |
| A2 | 2 | 44.3 min | beside A1, A7, A8 |
| A7 | 2 | 75.4 min | beside A1, A2, A8 |
| A8 | 2 | 50.1 min | beside A1, A2, A7 |
| A3 | 8 | 17.1 min | beside A4 |
| A4 | 8 | 16.7 min | beside A3 |
| synthetic (E2 with A10) | 16 | 29.3 min | alone |
| report | 1 | 4 s | rerun on the desktop on 2 threads in 5 s after two comparisons were added (Limits) |

The same per-example MF epoch takes 2.7 s on the pod and 19.5 s on the loaded desktop, both with 8 jobs running:
the kernel is bound by memory traffic, and the desktop shared its memory bandwidth with other jobs.

### Risks

- **Fidelity of the NCF rebuild.** The originals ran on Keras 1.0.7 with Theano; initialisers, Adam details and loss
  clipping differ slightly in PyTorch. C2 checks the level; a miss weakens C3, and the write-up must then say that
  the comparison is with a weaker NeuMF.
- **NCF compute.** Dacrema et al. report 4.18 hours to train NeuMF on ML-1M (additional material, Table 57). Dense
  Adam over every embedding row is the cost; lazy (sparse) Adam would be faster and would change the optimiser, so
  it is excluded from the main comparison.
- **Architecture semantics.** The NCF paper describes MLP-3 at factor 8 as "32 → 16 → 8" with embeddings of 16, the
  README example uses `[64,32,16,8]`, and Rendle's synthetic MLP uses three hidden layers $[2d, d, d/2]$. The case
  follows Dacrema's NeuMF configuration (`[256,128,64]`, embeddings 128) for the real-data arms and `approx_dot.py`
  for E2; A7 covers wider MLPs.
- **Evaluation details.** Published popularity values differ by up to 0.0004 with the tie and duplicate rules
  (screen); for trained models with continuous scores ties are rare, and the dedupe is fixed.
- **Sampled metric.** 100 candidates compress differences; A5 reports full ranking. Krichene and Rendle found the
  sampled order reversed for three recommenders on this split (Table 3), with other models and settings.
- **Seed variance.** Rendle reports 8-run means without spread; NCF, Dacrema and Anelli single runs. Level
  tolerances (±0.007 HR, ±0.005 NDCG) are two to four times Anelli's deviation from Rendle's MF (+0.0016, +0.0022).
- **Holdout differences.** Rendle's holdout negatives came from an unseeded Perl `rand`, Dacrema's validation split
  differs again; this case uses published configurations in E1 and its own holdout only for EASE and the ablations.
- **Ties in time.** 42 % of test items share their second with the user's latest training row; the "last" item is
  partly arbitrary within a second, the same for every arm.
- **Hidden capacity.** EASE carries 13.7 million weights; parameter counts are reported beside every arm.
- **Data access.** GroupLens' TLS chain needs the `certifi` bundle; a change of the hosted files would break the
  hashes, and the fetch stops on a mismatch.

### Plan changes after independent review (before any run)

Independent plan review of 2026-12-17 (reviewer `ReviewPlans4`, section 3), applied with the review's replacement
text. No finding offered a choice between readings. The tolerances of the Targets table are unchanged.
- Finding 1: the verified BASE rule reads MF-192 minus the A1 NeuMF beside NeuMF-pre and EASE; the diagnostics
  list and the claimed card's open checks name A1.
- Finding 2: UNC scored 0 (interaction probabilities with unchecked calibration) in the claimed card, the verified
  reading and the NeuMF contrast; claimed score 4 / 14 (29 %), verdict not elegant as before (Lead decision: it
  stands because the rubric gives it); front matter and the note above the card updated.
- Finding 3: fallback rewritten for the critical path (timing with all 8 workers busy, 2 threads per NCF pipeline
  above 60 minutes, MF-64 and MF-128 to A4 above 75 minutes); the NCF arms keep 4 seeds; the scheduling bullet
  points to the fallback.
- Finding 4: the torch arms are scored by their logits cast to float64 (a float32 sigmoid rounds to 1.0 from a
  logit of about 16.6, checked here).
- Finding 5: THEORY (ii) compares the upper end of the bootstrap 95 % interval of MF's $d = 96$ to $d = 192$ HR@10
  gain with 0.005 (previously the point gain with 0.003).
- Finding 6: the red flags name the criterion each touches.
- Finding 7: popularity ties counted after the dedupe, 409 users (556 before it), both recomputed here from
  `data/`.
- Finding 8: the count of duplicate negatives in the opening paragraph reworded (156 users).
- Finding 9: `a_id` defined, and $d$ of the seed sequence with it.
- Finding 10: the Baselines table states the GMF factor-64 reading (0.704 / 0.430) and its +0.001 HR correction.
- Finding 11: the index row (4 / 14) is applied by the Lead.
- Lead decision: every ablation stays planned, A1, A2, A5 and A10 run first, and A1, A2, A7 and A8 run on rented
  CPU (Ablations, Compute budget). Axel approved the rental (a RunPod 16-vCPU Linux pod within his budget cap); the
  Lead runs it.
- Lead decision, A5: each E1 job scores its trained model on the full ranking right after the sampled scoring and
  saves the per-user full-ranking HR@10 and NDCG@10 beside the sampled ones (AUC as a per-run mean), so A5 needs no
  retraining.

Changes during implementation (before any result of E1, E2 or A1 to A8):
- Commands: one module `run` with `--part base | synthetic | A1 ... A9 | report` replaces the planned modules `run`,
  `synthetic` and `ablations`; the COST rule names `run --part base`.
- Compute: E1, E2 and A1 to A8 run on a rented pod (Axel's order); E1 there runs alone on 8 workers, A1 to A4, A7,
  A8 and E2 use the worker counts in the script header. Worker counts change scheduling only: every job draws from
  its own seed sequence.
- MF kernel: the dot product of the numba kernel may reassociate its sum (`fastmath` flags `reassoc` and `contract`);
  the update order is the script's, and the script's `np.dot` also sums in a BLAS order.
- MF recovery test: 256 epochs in place of 64 (reason under Tests); its thresholds are unchanged.
- Seeds: ablation arms use `a_id` 5 (A2), 6 (A3), 7 (A7), 8 (A8), 9 (A9), 10 (A1); runs that choose epochs or
  configurations on the holdout use seed index $100 + k$ for configuration $k$; A10 uses $w = 0$ in the E2 seed tuple.
- Specifications the plan left open: the NeuMF stage of A1 samples 4 negatives; A9 starts $\mathbf w$ at the vector
  of ones (GMF equals a bias-free dot product at the start) and penalises it per example like MF's global bias; the
  bilinear $W$ of A10 starts Glorot-uniform; A1 to A8 select the epoch with the best holdout HR@10 (NDCG@10 breaks
  ties).

## Lessons

From the screen and the reproduction of 2026-12-17:
- The NCF test file holds 99 negatives per user, and for 156 users one of them is the user's own test item; evaluation
  code that keeps the duplicate and code that collapses it, combined with the tie rule, move the popularity
  baseline's HR@10 between 0.4520 and 0.4538. Rendle's 0.4535 / 0.2543 corresponds to collapsing the duplicate and
  scoring ties by their expectation.
- In 42 % of users the held-out "latest" interaction shares its timestamp with the latest training interaction, so
  leave-last-out on MovieLens 1M is partly a random hold-out within a second.
- At equal embedding dimension the dot-product model and NeuMF differ by 2 % in parameter count (1,871,233 against
  1,912,513 at $d = 192$): the comparison isolates the combiner.
- Rendle's own Figure 3 shows the NCF-width MLP ($w = 1$) at 0.042 or more RMSE above the dot product at every
  dimension and data size up to 128,000 users, while the two wider MLPs ($[4d, 2d, d]$ and $[8d, 4d, 2d]$) reach
  0.0050 to 0.0087 at $d = 16$ from 32,000 users: at small $d$ width matters more than data, and at $d = 128$ every
  width stays above 0.027.
- The NCF code keeps the epoch with the best test HR; Dacrema's rerun with validation-chosen epochs lies 0.021 HR
  below NCF's published 0.730 for the same configuration.
- The NCF arms reproduce their reruns' level (NeuMF-pre 0.7098 against Dacrema's 0.7093) and stay 0.012 to 0.020
  HR below NCF's published values; test-epoch selection accounts for 0.002 to 0.007 of that (A6), and the rest of the
  gap has no explanation in this case.
- The elegant solution is the dot product together with Rendle's recipe: L2 on every parameter, 8 negatives drawn
  over all items, per-example SGD for 256 epochs, settings tuned on a holdout. The recipe moves HR@10 by 0.032, more
  than the combiner gap of 0.018 to 0.020. Trained with one untuned NCF-style configuration (A2: Adam, 4 negatives,
  no L2, early stopping at epoch 3 from one holdout run) the same model falls below NeuMF-pre, whose pretraining from
  GMF and MLP adds 0.022 (A8). A claim that one combiner beats another holds for the recipe it was trained with.
- A holdout search for NeuMF as large as MF's (A1, 15 configurations) gains nothing on the test users over Dacrema's
  configuration (0.705 against 0.710, seed SD 0.009 over 2 seeds).
- MF's dimension curve reproduces Figure 2 within 0.002 HR at every $d$ and flattens above $d = 96$ (+0.0002 HR from
  96 to 192): at this data size, extra rank adds nothing measurable to the top-10 hit rate.
- Sampled metrics with 100 candidates reorder the top arms: under full ranking EASE leads every dot-product model by
  point estimate, while the sampled HR puts it 0.008 to 0.011 behind MF and iALS beyond noise. The gaps between the
  dot product and the NCF arms survive the full ranking. Report full-ranking metrics beside sampled ones before
  ranking close models.
- On synthetic dot-product data an NCF-width MLP keeps 0.0435 to 0.114 RMSE above the dot product up to 32,000 users,
  as Figure 3 shows (24 of 24 cells within tolerance); a bilinear model with the same optimiser comes within 0.002 of
  its floor at $d \le 32$, so the MLP's gap there is one of structure.
- GMF trained with MF's SGD (A9) grows both its weight vector and its embeddings when the vector is free; a
  per-example L2 on the shared vector collapses it within one epoch. Penalising a parameter shared by every example
  needs a penalty scaled to one application per epoch.
- Per-example float64 SGD over 1.9 million parameters is memory-bound: its wall time depends on what else shares the
  memory bus (2.7 s per epoch on an idle EPYC pod, 19.5 s on a loaded desktop, both with 8 jobs).
- Problem features that call for this pattern: collaborative filtering from ids alone, interactions close to low-rank
  structure, moderate data (about 165 interactions per user here), and a choice of how to combine two embeddings,
  with a training recipe tuned on a holdout. The pattern is expected to lose ground with rich side features, much
  larger data, or small dimensions where an MLP can learn the product.

## Limits and open checks

- The source also evaluates Pinterest; this case covers MovieLens 1M only.
- The NCF arms are rebuilt in PyTorch from the Keras code; the original pretrained weight files are unused.
- The published NCF references (NeuMF 0.730, MLP 0.702, GMF 0.705) were selected on the test set; they are context,
  and only the retrained arms enter the bootstrap.
- Equal tuning effort is tested in A1 only; E1 uses each side's published configuration.
- Full-ranking results have no published targets for these arms; Krichene and Rendle's ML-1M exact Recall@10 (7.60 %
  to 9.42 %, Table 3) comes from other models and settings. Their corrected sampled metrics are left out.
- The synthetic study runs at reduced size ($d \le 64$, $M \le 32{,}000$, 2 repeats, against $d \le 128$,
  $M \le 128{,}000$, 5 repeats).
- SLIM and the other Dacrema baselines enter as published numbers.
- A1, the check that could have moved the verdict most, left MF superior; A2, the recipe check, changed the lesson
  (Lessons).
- Hardware: E1, E2 and A1 to A8 ran on a rented 16-vCPU AMD EPYC 9575F pod, A9 on the loaded 8-core desktop. COST's
  timing comes from `base` alone on 8 workers of the pod (36.9 min): it meets the plan's rule (8 cores, 60 min) and
  falls outside the rubric's laptop stand-in, a rented CPU limited to 4 threads, which this case has yet to run. The
  wall times of A1, A2, A7 and A8 (run side by side) and of A3 and A4 (side by side) are upper bounds.
- The tolerance of A10 (within 0.002 of the floor in every cell) fails at $d = 64$ in all four cells; it stays as
  set, and THEORY reads 1. The error there is flat in $M$ (0.0059 to 0.0072), the mark of an optimisation residual of
  32 Adam epochs over 4,097 weights.
- A7 compares MLPs trained with NCF's recipe against MF-64 trained with Rendle's, so its gap mixes combiner and
  recipe; A2 separates them at $d = 192$ only.
- A1, A7 and A8 use 2 final seeds, A2 uses 4; NeuMF-A1's seed SD (0.0088 HR) is the largest of any arm.
- A2 is one untuned NCF-style configuration for MF, its epoch chosen from one holdout run and applied to 4 seeds; it
  shows that this bundle loses to NeuMF-pre, and other NCF-style recipes stay untested. A1's search for the NCF arms
  covered learning rate, negatives and epochs, and left out L2, all-item negatives and dimension.
- Comparisons added after the runs: in A5, MF-192 minus EASE and iALS minus EASE on the full ranking (A5 covers every
  E1 arm); outside the plan, MF-192 with the NCF recipe minus NeuMF from scratch. They are appended after the planned
  comparisons, whose intervals stay identical to the pod's report (checked), and they decide no target.
- Holdout files: the pod and the desktop wrote the same holdout (equal sha256 once the desktop's CRLF line endings
  are removed); the code now writes LF on every platform.
- A9's penalised control applies $\lambda$ per example to a shared vector, which collapses it; a penalty scaled to
  one application per epoch would test Rendle's Eq. 7 argument more directly. Open check, outside the plan.
- Open checks for the verified pass: a timed `run --part base --workers 4` on a rented CPU limited to 4 threads
  (COST); a regularisation grid (L2 and all-item negatives) in the NeuMF, GMF and MLP search, with at least 4 seeds on
  the A1 arm (BASE); reliability bins for $\sigma(\phi)$ on holdout pairs against a tolerance set before the run
  (UNC); A10 at $d = 64$ with a longer budget (THEORY).

## Sources

1. Rendle, S., Krichene, W., Zhang, L., Anderson, J. (2020). Neural Collaborative Filtering vs. Matrix Factorization
   Revisited. RecSys 2020, [arXiv:2005.09683](https://arxiv.org/abs/2005.09683),
   [doi:10.1145/3383313.3412488](https://doi.org/10.1145/3383313.3412488). Taken: Eq. 1 to 7, the protocol (Sec.
   3.1), Figure 2 (MF values read from the PDF's vector paths), Table 1, Sec. 3.3 to 3.5, Sec. 4 and Figure 3 (values
   read from the vector paths), Sec. 5, Appendix A (loss, updates, search, final settings, 8 repeats).
2. Google Research, `dot_vs_learned_similarity` (`mf_simple.py`, `approx_dot.py`, `create_hold_out.pl`, README),
   [github.com/google-research/google-research](https://github.com/google-research/google-research/tree/master/dot_vs_learned_similarity),
   Apache-2.0. Taken: the exact SGD updates and their order, $d - 1$ factors, bias penalties, uniform negatives with
   positives allowed, the synthetic generator and MLP (widths, Adam 0.001, 32 epochs, batch 256), the holdout rule,
   the Python 2 requirement and the speed note.
3. He, X., Liao, L., Zhang, H., Nie, L., Hu, X., Chua, T.-S. (2017). Neural Collaborative Filtering. WWW 2017,
   [arXiv:1708.05031](https://arxiv.org/abs/1708.05031),
   [doi:10.1145/3038912.3052569](https://doi.org/10.1145/3038912.3052569). Taken: GMF, MLP and NeuMF (Eq. 8 to 13),
   the protocol and settings (Sec. 4.1), Table 1, Table 2 (NeuMF with and without pretraining), Tables 3 and 4 (MLP),
   Figure 4 (GMF, read from its vector paths), the NeuMF claim of Sec. 4.2.
4. He, X. et al., `neural_collaborative_filtering` repository at commit
   [`4aab159`](https://github.com/hexiangnan/neural_collaborative_filtering/tree/4aab159e81c44b062c091bdaed0ab54ac632371f),
   Apache-2.0. Taken: the three split files, `Dataset.py`, `evaluate.py` (dictionary of candidates, `heapq.nlargest`),
   `GMF.py`, `MLP.py`, `NeuMF.py` (initialisers, negative sampling, pretrained fusion, best test epoch), README (99
   negatives, run commands, Keras 1.0.7 and Theano 0.8.0).
5. Ferrari Dacrema, M., Boglio, S., Cremonesi, P., Jannach, D. (2021). A Troubling Analysis of Reproducibility and
   Progress in Recommender Systems Research. ACM TOIS 39(2), [arXiv:1911.07698](https://arxiv.org/abs/1911.07698),
   [doi:10.1145/3434185](https://doi.org/10.1145/3434185), and its additional material
   ([PDF](https://github.com/MaurizioFD/RecSys2019_DeepLearning_Evaluation/blob/master/DL_Evaluation_TOIS_Additional_material.pdf)).
   Taken: Table 7 (NCF protocol on ML-1M: NeuMF 0.7093 / 0.4349, EASE 0.7192 / 0.4494, SLIM 0.7162 / 0.4468, iALS
   0.7109 / 0.4382, TopPopular 0.4533 / 0.2542), the early-stopping and tuning procedure (Sec. 3.1, 3.3), and from the
   additional material Table 55 (random ranker 0.0985 / 0.0454), Table 57 (NeuMF 4.18 h, EASE 5 s), Table 59 (EASE
   $\lambda = 1{,}320$), Table 60 (NeuMF configuration).
6. Ferrari Dacrema, M., Cremonesi, P., Jannach, D. (2019). Are We Really Making Much Progress? A Worrying Analysis of
   Recent Neural Recommendation Approaches. RecSys 2019, [arXiv:1907.06902](https://arxiv.org/abs/1907.06902),
   [doi:10.1145/3298689.3347058](https://doi.org/10.1145/3298689.3347058). Taken: Table 6 (NeuMF 0.7120 / 0.4369,
   SLIM 0.7161 / 0.4470, TopPopular 0.4531 / 0.2542) and the finding that NCF's epochs were chosen on the test set.
7. Rendle, S., Krichene, W., Zhang, L., Koren, Y. (2022). Revisiting the Performance of iALS on Item Recommendation
   Benchmarks. RecSys 2022, [arXiv:2110.14037](https://arxiv.org/abs/2110.14037),
   [doi:10.1145/3523227.3548486](https://doi.org/10.1145/3523227.3548486), code in
   [`ials/ncf_benchmarks`](https://github.com/google-research/google-research/tree/master/ials) (Apache-2.0). Taken:
   the loss (Eq. 1 to 5, 13), Table 2 (ML-1M settings), Table 5 (iALS 0.730 / 0.453, SGD-MF 0.729 / 0.452, EASE
   0.719 / 0.449), Sec. 4.2 (comparisons; $d = 64$ gives 0.722 / 0.445), and the solver of `ials.py`.
8. Steck, H. (2019). Embarrassingly Shallow Autoencoders for Sparse Data. WWW 2019,
   [arXiv:1905.03375](https://arxiv.org/abs/1905.03375),
   [doi:10.1145/3308558.3313710](https://doi.org/10.1145/3308558.3313710). Taken: the model and closed form (Eq. 1
   to 8).
9. Anelli, V. W., Bellogín, A., Di Noia, T., Pomo, C. (2021). Reenvisioning the comparison between Neural
   Collaborative Filtering and Matrix Factorization. RecSys 2021, [arXiv:2107.13472](https://arxiv.org/abs/2107.13472),
   [doi:10.1145/3460231.3475944](https://doi.org/10.1145/3460231.3475944). Taken: Table 1 (reruns: MF 0.7310 /
   0.4545, NeuMF 0.6952 / 0.4211, EASE 0.7192 / 0.4494, iALS 0.7123 / 0.4385, MostPop 0.4535 / 0.2542), Table 2
   (NeuMF without pretraining), their description of 100 negatives.
10. Krichene, W., Rendle, S. (2020). On Sampled Metrics for Item Recommendation. KDD 2020,
    [doi:10.1145/3394486.3403226](https://doi.org/10.1145/3394486.3403226),
    [PDF](http://walid.krichene.net/papers/KDD-sampled-metrics.pdf). Taken: Definition 1 (consistency), Eq. 15 to 18,
    Sec. 6 and Table 3 (exact against sampled metrics on this split).
11. Harper, F. M., Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM TiiS 5(4), Article 19,
    [doi:10.1145/2827872](https://doi.org/10.1145/2827872); GroupLens,
    [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) and its README. Taken: the data, its counts and the
    licence terms; the citation the licence requires.
12. Hu, Y., Koren, Y., Volinsky, C. (2008). Collaborative Filtering for Implicit Feedback Datasets. ICDM 2008,
    [doi:10.1109/ICDM.2008.22](https://doi.org/10.1109/ICDM.2008.22). The iALS algorithm.
13. Andoni, A., Panigrahy, R., Valiant, G., Zhang, L. (2014). Learning Polynomials with Neural Networks. ICML 2014,
    PMLR 32(2), 1908-1916. The $O(d^4/\varepsilon^2)$ bound, cited through source 1.
14. Collins, M., Dasgupta, S., Schapire, R. E. (2001). A Generalization of Principal Components Analysis to the
    Exponential Family. NIPS 2001. The low-rank logistic model.
15. Cybenko, G. (1989). Approximation by Superpositions of a Sigmoidal Function. Mathematics of Control, Signals and
    Systems 2(4), 303-314; Hornik, K., Stinchcombe, M., White, H. (1989). Multilayer Feedforward Networks are
    Universal Approximators. Neural Networks 2(5), 359-366. Cited through source 1.
16. Shrivastava, A., Li, P. (2014). Asymmetric LSH (ALSH) for Sublinear Time Maximum Inner Product Search. NIPS 2014.
    Cited through source 1, Sec. 5.
17. Ning, X., Karypis, G. (2011). SLIM: Sparse Linear Methods for Top-N Recommender Systems. ICDM 2011,
    [doi:10.1109/ICDM.2011.134](https://doi.org/10.1109/ICDM.2011.134). SLIM, a fixed reference.
18. Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR 2015,
    [arXiv:1412.6980](https://arxiv.org/abs/1412.6980); Glorot, X., Bengio, Y. (2010). Understanding the difficulty of
    training deep feedforward neural networks. AISTATS 2010. The NCF optimiser and initialiser.
19. Davison, A. C., Hinkley, D. V. (1997). Bootstrap Methods and their Application. Cambridge University Press,
    Sec. 3.8. The two-way bootstrap.
20. Rendle, S., Zhang, L., Koren, Y. (2019). On the Difficulty of Evaluating Baselines: A Study on Recommender Systems,
    [arXiv:1905.01395](https://arxiv.org/abs/1905.01395). Background for the tuning argument of source 1.
