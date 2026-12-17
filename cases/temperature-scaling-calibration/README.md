---
title: "Temperature scaling: one fitted scalar against binning and matrix calibrators for deep image classifiers"
slug: temperature-scaling-calibration
status: planned
domain: probabilistic classification (post-hoc calibration)
problem: "calibrated class probabilities from a trained image classifier, judged on 15-bin expected calibration error and NLL on held-out images, with accuracy unchanged"
sources:
  - arXiv:1706.04599 (Guo, Pleiss, Sun, Weinberger 2017, On Calibration of Modern Neural Networks)
  - arXiv:1910.12656 (Kull et al. 2019, Dirichlet calibration; tables computed on the same logits as this case)
  - https://github.com/markus93/NN_calibration (logits of Guo's architectures and split, MIT)
  - arXiv:2107.08353 (Gupta, Ramdas 2022, multiclass-to-binary histogram binning)
  - https://github.com/chenyaofo/pytorch-cifar-models (CPU-sized pretrained CIFAR ResNets, BSD-3-Clause)
data:
  name: NN_calibration logits, 11 networks (Guo's architectures, 45k/5k/10k split)
  url: https://media.githubusercontent.com/media/markus93/NN_calibration/e123739b05575c1807aa1967c5a39581a097d578/logits/
  licence: MIT (repository); the images underneath are CIFAR-10/100 (no licence stated, citation requested) and SVHN (non-commercial use)
  sha256: 12cea18e37d6f6ade39e503f1e4955a96332ff285e774a457fe3245ec78c7cda  # manifest of the 11 files, defined under Reproduction > Data
score_claimed: 9/14
score_verified: n/a
updated: 2026-12-17
---

# Temperature scaling: one fitted scalar against binning and matrix calibrators for deep image classifiers

## In one paragraph

Deep image classifiers trained to near-zero training loss report confidences well above their accuracy. Guo et al.
(2017) fix this after training by dividing the logits by one temperature $T$ fitted by likelihood on held-out
images, and report that this single parameter gives the lowest expected calibration error (ECE) on the vision tasks
they test, ahead of histogram binning, isotonic regression, Bayesian binning, vector scaling and matrix scaling,
with accuracy untouched. The reproduction reruns all six methods on public logits of the same eleven architectures
and split, adds the two strongest calibrators published since (regularised matrix scaling and confidence histogram
binning), checks the result on eight independently trained CPU-sized ResNets, and decides each claim with paired
bootstrap intervals fixed below before any run. The lesson the case tests: when a network's miscalibration is one
global overconfidence, one parameter fitted by a proper score captures nearly all of what larger maps can learn from
5,000 images, and the judged metric (ECE or NLL) decides which method wins.

## The problem

- **Prediction**: for each test image, a probability vector $\hat{\mathbf q}_i \in \Delta_K$ over $K$ classes
  ($K = 10$ or $100$), computed from the trained network's logits $\mathbf z_i \in \mathbb R^K$ by a calibration map
  fitted on a held-out labelled calibration set. The network is frozen. The class decision is
  $\hat y_i = \arg\max_k \hat q_{ik}$ and its confidence $\hat c_i = \max_k \hat q_{ik}$.
- **Judged metric 1 (primary, Guo Sec. 2, Eq. 3)**: 15-bin expected calibration error on the test set,
  $$\mathrm{ECE}_{15} = \sum_{m=1}^{15} \frac{|B_m|}{n}\,\big|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\big|,\qquad B_m = \Big\{i : \hat c_i \in \big(\tfrac{m-1}{15}, \tfrac{m}{15}\big]\Big\},$$
  with $\mathrm{acc}(B_m) = |B_m|^{-1}\sum_{i \in B_m} \mathbb 1\{\hat y_i = y_i\}$ the bin's accuracy,
  $\mathrm{conf}(B_m) = |B_m|^{-1}\sum_{i \in B_m} \hat c_i$ its mean confidence, $n$ the number of test images. ECE is
  a probability; tables report it in percent ("points").
- **Judged metric 2 (Guo Sec. 2, Eq. 6; Table S3)**: negative log-likelihood per test image, in nats,
  $\mathrm{NLL} = -\frac1n \sum_{i=1}^{n} \log \hat q_{i, y_i}$.
- **Accuracy constraint**: accuracy unchanged. A method that changes $\hat y$ is reported with its accuracy change.
- **Data**: real logits of 11 networks trained by Kängsepp following Guo's protocol (CIFAR-10, CIFAR-100, SVHN; 5,000
  or 6,000 held-out training images for calibration, the official test set for evaluation); real images and CPU
  inference for 8 pretrained ResNets (chenyaofo); real shifted images (CIFAR-10.1 v6) for one ablation. Simulated data
  appear only in the tests, with the generating processes stated there.
- **Constraints**: calibration sets of 5,000 images (6,000 for SVHN); no retraining; CPU only.

## The elegant solution

Temperature scaling (Guo Sec. 4.2, Eq. 9) maps logits to probabilities by

$$\hat{\mathbf q}_i = \sigma(\mathbf z_i / T), \qquad \sigma(\mathbf u)_k = \frac{e^{u_k}}{\sum_{j=1}^{K} e^{u_j}},$$

with one unitless parameter $T > 0$, fitted by maximum likelihood on the calibration set $\mathcal C$:

$$\hat\beta = \arg\min_{\beta > 0} f(\beta), \qquad f(\beta) = \sum_{i \in \mathcal C}\Big[\log \sum_{k=1}^{K} e^{\beta z_{ik}} - \beta z_{i y_i}\Big], \qquad \hat T = 1/\hat\beta .$$

- **Estimation**: $f$ is convex in $\beta$: $f''(\beta) = \sum_{i \in \mathcal C} \mathrm{Var}_{k \sim \sigma(\beta \mathbf z_i)}(z_{ik}) \ge 0$,
  strictly positive unless every logit vector is constant, so the optimum is unique and a bounded scalar search or a
  few Newton steps find it. The observed information $f''(\hat\beta)$ gives a standard error
  $\mathrm{se}(\hat\beta) \approx f''(\hat\beta)^{-1/2}$ and $\mathrm{se}(\hat T) \approx \mathrm{se}(\hat\beta)/\hat\beta^2$.
- **First-order condition**: $f'(\hat\beta) = 0$ reads
  $\sum_{i} z_{i y_i} = \sum_i \sum_k \hat q_{ik} z_{ik}$: the mean logit of the true class equals its expectation
  under the calibrated model. Guo Sec. S2 (Claim 1) shows the same condition makes $\sigma(\mathbf z/T)$ the maximum
  entropy distribution under this logit constraint (Jaynes 1957).
- **Reading**: $T > 1$ softens the softmax, $T \to \infty$ gives the uniform $1/K$, $T = 1$ returns the network's own
  probabilities. Dividing all logits by the same positive number keeps their order, so $\hat y$ and the full class
  ranking are unchanged.
- **Family**: temperature scaling is Platt scaling (Platt 1999) with slope $1/T$ and no intercept, extended to $K$
  classes; it is the special case $W = I/T$, $\mathbf b = 0$ of vector and matrix scaling and lies inside the
  Dirichlet calibration family (Kull et al. 2019, Prop. 1).
- **Assumptions**: (A1) calibration, test and deployment images come from one distribution (stated by Guo Sec. 4,
  p. 4, unchecked there); (A2) the canonical calibration map of the network lies close to the one-parameter family,
  which Guo phrases as "network miscalibration is intrinsically low dimensional" (Sec. 5, p. 7); (A3) the calibration
  images were never used to train the network.

## Baselines

All methods see the same calibration set and nothing else; hyperparameters, where a method has any, are chosen by
5-fold cross-validation inside the calibration set. Inputs are the logits (scaling methods) or the softmax
probabilities $\mathbf s_i = \sigma(\mathbf z_i)$ (binning methods).

| Arm | Map | Parameters | Why it is here |
|---|---|---|---|
| Uncal | $\sigma(\mathbf z)$ | 0 | the miscalibration to fix (Guo Table 1, first column) |
| HB | one-vs-all histogram binning (Zadrozny, Elkan 2001), 15 equal-width bins per class on $s_{ik}$, outputs renormalised (Guo Sec. 4.2) | $15K$ | Guo's binning baseline |
| Iso | one-vs-all isotonic regression (Zadrozny, Elkan 2002), renormalised | data-dependent | "arguably the most common non-parametric calibration method" (Guo Sec. 4.1) |
| BBQ | one-vs-all Bayesian binning into quantiles (Naeini et al. 2015), renormalised | model average | Guo's Bayesian binning baseline |
| VS | vector scaling $\sigma(\mathbf w \odot \mathbf z + \mathbf b)$ | $2K$ | strictly more general than TS (Guo Sec. 4.2) |
| MS | matrix scaling $\sigma(W\mathbf z + \mathbf b)$, unregularised | $K^2 + K$ | Guo's most general parametric map |
| MS-ODIR | matrix scaling with off-diagonal and intercept regularisation (Kull et al. 2019, Sec. 3) | $K^2 + K$, 2 hyperparameters | the strongest published alternative on NLL: lower NLL than TS on 10 of 11 of this case's networks (Kull Table 13) |
| conf-HB | histogram binning of the confidence $\hat c$ against correctness, 15 equal-mass bins, prediction kept (Gupta, Ramdas 2022, Alg. 1) | 15 | the binning reduction that targets the judged ECE directly and keeps accuracy; it comes with a distribution-free calibration guarantee |

Dirichlet calibration with ODIR is left out: in Kull's deep-network study MS-ODIR has the lower log-loss of the two on
11 of 14 networks (Sec. 4.2), and both share the ODIR penalty. Matrix scaling is kept unregularised to reproduce
Guo's arm; MS-ODIR is the tuned version of the same family.

## Why it is elegant

Claimed scorecard, from the sources alone. It was scored by an independent judge (pass claimed, 10/14) and re-checked
here against the rubric's anchors; one score changed (COST, 2 to 1), with the reason in its row.

### Scorecard: temperature scaling (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | Fits NLL ("T is optimized with respect to NLL on the validation set", Sec. 4.2, p. 6). Judged first on ECE ("We use ECE as the primary empirical metric", Sec. 2, p. 3), then on NLL (Table S3). NLL is a proper score ("minimized if and only if $\hat\pi(Y\mid X)$ recovers the ground truth", Sec. 2, p. 3); its link to ECE is an argument without proof. |
| THEORY | 1 | Derived as a maximum-entropy solution under a logit constraint (Sec. S2, Claim 1, p. 11). Assumption A1 is stated ("training, validation, and test sets are drawn from the same distribution", Sec. 4, p. 4) and never checked; A2 is an observation (Sec. 5, p. 7). |
| PARAMS | 1 | One unitless scalar with a meaning (it "softens" the softmax "with T > 1", Sec. 4.2, p. 6). The fitted $T$ appears only as a curve over training epochs for one CIFAR-100 network (Fig. S1); no per-network value and no spread across resamples. |
| READ | 2 | "As T → ∞, the probability q̂i approaches 1/K ... With T = 1, we recover the original probability p̂i" and "temperature scaling does not affect the model's accuracy" (Sec. 4.2, p. 6). |
| BASE | 1 | Table 1 (p. 6): lower ECE than HB, Iso, BBQ and MS on most vision rows; level with VS (mean over the 11 rows this case reruns: 1.01 against 1.08 points); beaten on 4 of those 11 rows (CIFAR-10 ResNet-110 by HB, Iso, BBQ; CIFAR-100 ResNet-110 SD and DenseNet-40 by VS; SVHN by HB). One network and one split per row, no interval. On this case's logits, Kull et al. (Table 13) report lower NLL for MS-ODIR than for TS on 10 of 11 networks. |
| COST | 1 | Adjusted from 2. Fitting $T$ takes "a fraction of a second" (Sec. 5, p. 8) and logits of the same architectures are public (NN_calibration, MIT), but the sources ship no pinned one-command path (NN_calibration pins Python 3.6 and Keras 2.1.4), and Guo's own networks were trained on GPUs and are unreleased. The reproduction aims at 2. |
| UNC | 2 | The output is a probability; calibration is checked on held-out test sets with ECE, MCE, NLL and reliability diagrams (Table 1, Tables S1 and S3, Fig. 4). |

Score: 9 / 14 (64 %). Verdict: elegant. Flags: none.
Red flags: one split and no interval per row (Table 1); a biased ECE estimator (Kumar, Liang, Ma 2019 find scaling
methods "less calibrated than reported"; Roelofs et al. 2022 find equal-width bins more biased than equal-mass bins);
baselines in weak forms, matrix scaling unregularised and binning through one-vs-all renormalisation (Kull et al.
2019 Sec. 3; Gupta and Ramdas 2022 Sec. 4: "With the right M2B wrapper, HB beats TS, VS, and DS").
Open checks: C4 and C7 to C9 with intervals (BASE); bootstrap interval of $\hat T$ (PARAMS); the out-of-sample
moment condition, C5 and ablation 6 (THEORY); one timed command (COST).

For contrast, unregularised matrix scaling on 100 classes fits 10,100 parameters on 5,000 images (PARAMS 0), and Guo
reports it worse than no calibration on every CIFAR-100 row (Table 1).

## Results

Targets and tolerances, fixed before any run. Two kinds of source numbers serve as targets. Guo's Table 1 and Tables
S2 and S3 come from Guo's own networks, which are unreleased: the networks here share architecture, training
protocol and split but come from another training run, so Guo's magnitudes are compared by direction and range.
Kull et al. computed their Tables 13, 15 and 18 on the very files this case downloads, so those numbers are matched
tightly.

### Claims

- **C1, overconfidence** (Guo Sec. 1 and Table 1; Kull Tables 13, 15, 18): uncalibrated networks on CIFAR-100 report
  confidence above accuracy. Statistic: ECE-15, NLL and error of $\sigma(\mathbf z)$ on the full test set, and the gap
  mean confidence minus accuracy.
- **C2, temperature scaling calibrates** (Guo Table 1 and Table S3; Kull Tables 13, 15): ECE-15 and NLL after
  temperature scaling fitted on the held-out calibration set.
- **C3, accuracy**: (a) temperature scaling changes no prediction (Guo Sec. 4.2; Table S2: "Error with temperature
  scaling is exactly the same as uncalibrated"); (b) one-vs-all histogram binning raises the error on CIFAR-100 ("tend
  to change class predictions which hurts accuracy", Sec. 5, p. 8; Table S2: +6.3 to +9.1 points). Statistic: number
  of changed predictions; HB error minus uncalibrated error.
- **C4, key claim**: "Temperature scaling outperforms all other methods on the vision tasks" (Guo Sec. 5, p. 7), on
  ECE-15 against HB, Iso, BBQ, VS and MS. Statistic, per competitor $m$:
  $\bar D_m = \frac{1}{11}\sum_{r=1}^{11}\big[\mathrm{ECE}_r(m) - \mathrm{ECE}_r(\mathrm{TS})\big]$ in ECE points
  over the 11 networks $r$ of arm G, each network weighted equally as a row of Guo's table. Guo's own 11 matching
  rows give $\bar D$ = +0.93 (HB), +1.50 (Iso), +1.44 (BBQ), +0.07 (VS), +8.93 (MS).
- **C5, low-dimensional miscalibration** (Guo Sec. 5: vector scaling "recovers essentially the same solution as
  temperature scaling"): statistic, per network, the share of the best attainable NLL gain that the single parameter
  captures,
  $$S = \frac{\mathrm{NLL}(\mathrm{Uncal}) - \mathrm{NLL}(\mathrm{TS})}{\mathrm{NLL}(\mathrm{Uncal}) - \min\{\mathrm{NLL}(\mathrm{VS}), \mathrm{NLL}(\text{MS-ODIR})\}} ,$$
  with the coefficient of variation of VS's weights $\mathbf w$ beside it. Kull's Table 13 values on the same logits
  give $S$ = 0.951 to 0.993 on the eight non-LeNet CIFAR networks (C5a) and 0.28 and 0.45 on the two LeNet-5 networks
  (C5b).
- **C6, unregularised matrix scaling overfits 100 classes** (Guo Sec. 5, p. 8: "Any calibration model with tens of
  thousands (or more) parameters will overfit to a small validation set, even when applying regularization"; Table 1:
  13.24 to 25.49 % ECE; Table S3: NLL 1.82 to 2.56 on CIFAR-100). Statistic: ECE(MS) − ECE(TS) and NLL(MS) − NLL(TS)
  per CIFAR-100 network.
- **C7, regularised matrix scaling has lower NLL** (Kull Sec. 4.2 and Table 13: MS-ODIR below TS on 10 of 11 of these
  networks, mean difference +0.026 nats, +0.008 without the two LeNets). Statistic: mean over the 11 G networks of
  NLL(TS) − NLL(MS-ODIR). This claim speaks against TS on the second judged metric. It also tests Guo's "even when
  applying regularization" (Sec. 5, p. 8).
- **C8, confidence binning against TS on ECE** (added baseline; on four other CIFAR-10 networks, Gupta and Ramdas
  Sec. 2.1, p. 5, report top-label HB with lower confidence-ECE than TS on three): statistic, mean over the 11 G
  networks of ECE(TS) − ECE(conf-HB).
- **C9, independent networks** (Guo abstract: "on most datasets, temperature scaling ... is surprisingly effective"):
  C4's statistic over the 8 networks of arm Z.

### Uncertainty and combination

- **Paired bootstrap**, $B = 200$ replicates. In replicate $b$, draw one set of calibration indices and one set of
  test indices per image set (G: CIFAR-10, CIFAR-100, SVHN; Z: the CIFAR-10 and CIFAR-100 halves), each with
  replacement from that set's calibration and test images (arm Z: its calibration and evaluation halves), and apply
  them to every network that shares it, so the covariance between networks scored on the same images enters every
  mean over networks; refit every method on the resampled calibration set (MS-ODIR keeps the $(\lambda, \mu)$ chosen
  on the original calibration set and starts from its full-sample solution); evaluate every method on the same
  resampled test set. Seeds: `numpy.random.SeedSequence([2026, b, d])` for image set $d$, numbered 0 to 4 in the
  order listed.
- **Point estimates** come from the original calibration and test sets. **Intervals** are the 5th and 95th
  percentiles of the replicate values (90 %), for per-network values and for means over networks (each replicate's
  mean uses that replicate's per-network values).
- **Combination**: unweighted means over networks; counts of networks where an interval lies above or below 0. The
  key-claim reading is repeated without the two LeNet-5 networks as a sensitivity, with no tolerance.
- Each comparison uses its own 90 % interval (the BASE reading below sets its own level for the ECE alternatives);
  the key claim needs all five comparisons to hold.

### Targets

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1 | Uncal ECE-15, NLL, error; 11 G networks | Guo Table 1: 10.37 to 16.53 % on the four non-LeNet CIFAR-100 networks; Kull Tables 15, 13, 18 on the same files (c100_resnet110: 18.480 %, 1.69371, 28.52 %) | pending | every G network within 0.02 ECE points, 0.0002 nats and 0.01 error points of Kull, computed in Kull's arithmetic (Protocol, Metrics); on the four non-LeNet CIFAR-100 networks ECE ≥ 10 % and the confidence-minus-accuracy interval above 0 | pending |
| C2 | TS ECE-15 and NLL; 11 G networks | Guo Table 1: 0.96 to 2.32 % on the four non-LeNet CIFAR-100 networks; Kull Tables 15 and 13, TempS (c100_resnet110: 2.380 %, 1.09169) | pending | every G network within 0.2 ECE points and 0.002 nats of Kull; ECE < 3 % on the four non-LeNet CIFAR-100 networks | pending |
| C3a | changed predictions under TS; 19 networks | Guo Sec. 4.2, Table S2 | pending | 0 on every network | pending |
| C3b | HB error minus Uncal error; 5 G CIFAR-100 networks | Guo Table S2: +6.29 to +9.14 points | pending | interval above 0 on at least 4 of 5 | pending |
| C4 (key) | $\bar D_m$ over 11 G networks, $m \in$ {HB, Iso, BBQ, VS, MS} | Guo Sec. 5 and Table 1: +0.93, +1.50, +1.44, +0.07, +8.93 points | pending | interval above 0 for HB, Iso, BBQ and MS; above 0 or containing 0 for VS | pending |
| C5a | $S$; 8 non-LeNet CIFAR G networks | Guo Sec. 5; Kull Table 13 implies 0.951 to 0.993 | pending | point estimate ≥ 0.90 on each of the 8 | pending |
| C5b | $S$; 2 LeNet-5 networks | Kull Table 13 implies 0.28 and 0.45 | pending | point estimate < 0.70 on both | pending |
| C6 | ECE and NLL of MS minus TS; 5 G CIFAR-100 networks | Guo Tables 1 and S3 | pending | both intervals above 0 on all 5 | pending |
| C7 | mean NLL(TS) − NLL(MS-ODIR); 11 G networks | Kull Table 13: +0.026 nats, lower on 10 of 11 | pending | interval above 0 | pending |
| C8 | mean ECE(TS) − ECE(conf-HB); 11 G networks | Gupta and Ramdas Sec. 2.1 (direction, other networks) | pending | interval above 0 | pending |
| C9 | $\bar D_m$ over 8 Z networks | Guo abstract (direction) | pending | as C4 | pending |

**Key claim C4.** Reproduced when its tolerance holds. Contradicted when any competitor's interval lies below 0 (that
method beats TS on average beyond noise). Otherwise not established.

**Reading for the verified scorecard** (decided now, applied by the verified pass): BASE compares TS with the
strongest alternative on each judged metric, the best of VS, MS-ODIR and conf-HB on ECE (by $\bar D$) and MS-ODIR on
NLL (C7). BASE 2 when TS beats the strongest ECE alternative beyond noise and its NLL interval against MS-ODIR
contains 0 or lies in its favour; 0 when TS loses beyond noise on both judged metrics, to one alternative or to two
different ones, with intervals at level $1 - 0.10/3$ for the three ECE alternatives; 1 otherwise. "Beyond noise" on
ECE means this $1 - 0.10/3$ interval (the 1.67th and 98.33rd percentiles of the replicates) in both branches; on NLL
it means C7's 90 % interval.
PARAMS reaches 2 when the 90 % bootstrap interval of $\hat T$ has a half-width within 5 % of $\hat T$ on every
network. THEORY reaches 2 when C5a matches and the out-of-sample moment residual
$r = \frac1n\sum_{i}\big(z_{iy_i} - \sum_k \hat q_{ik} z_{ik}\big)$ on the test set has an interval containing 0 on
at least 9 of 11 G networks; ablation 6's result goes with THEORY's evidence as the check of assumption A1.

## Reproduction

Status: planned. The code is the next pass (skill `reproduce-case`, agent `case-reproducer`).

### Data

Every file is downloaded by `fetch.py` into `data/` (ignored by git) and checked against the sha256 below; a mismatch
stops the run.

**Arm G, logits** (Kängsepp, NN_calibration, MIT). URL pattern
`https://media.githubusercontent.com/media/markus93/NN_calibration/e123739b05575c1807aa1967c5a39581a097d578/logits/probs_<name>_logits.p`
(Git LFS objects, pinned to commit `e123739`). Each file is a pickle of `((logits_val, y_val), (logits_test, y_test))`.
The front-matter hash is the sha256 of the manifest: one line per file, `<sha256>  probs_<name>_logits.p\n` (two
spaces, LF), lines sorted by full file name in byte order.

| `<name>` | Bytes | sha256 |
|---|---|---|
| densenet40_c100 | 6,120,341 | `1af41c11e73417d4c9d30209863cbf025ea94057b520c45056e645ba2c27cd91` |
| densenet40_c10 | 720,341 | `4d23b6ba266f62fc3dddb702dc74b7d629f7a6615b9e304904cee93a6992c1d5` |
| lenet5_c100 | 6,120,341 | `56092c244c07fc1277f0cfaa5119014f26f198e5ded2629d88afb86243a428a9` |
| lenet5_c10 | 720,341 | `02fafb7c9f39bd0a67088397fc3ebe9a8dab1c55c68c332cbdec366f1a2ea999` |
| resnet110_SD_c100 | 6,120,341 | `d5180c857c34a13a9bc313e57c1e25ddbc9e94e07c198720df7b6ba9984c057e` |
| resnet110_SD_c10 | 720,341 | `fcf918831f14e717d15ea9b6734e942568eb1b3ad018f3781feb8c4d785a8d86` |
| resnet110_c100 | 6,100,384 | `e71843159b034e659ed6fb77ae852dce3fd3cc3ac63d3a6c9e25a400e25f8673` |
| resnet110_c10 | 685,390 | `507807023684f463ceea252f8760ece30643b64e5da89152f9950f7e98e9ea3e` |
| resnet152_SD_SVHN | 1,537,877 | `07885c00646efcc1bc9b6f486806d8c50c3213a70f3cf7b58d658fc1b2c0ed35` |
| resnet_wide32_c100 | 6,120,341 | `dfbc5525227cf89ab2f0c34d6b52f16a6f7a89bf1403b4a25078796d1ab8621c` |
| resnet_wide32_c10 | 720,341 | `1d3732dbd8480ee8dc1e5ce7e1ae9a3d47afa26e96071c286ae4e26818bd330a` |

**Arm Z, pretrained ResNets** (chenyaofo/pytorch-cifar-models, BSD-3-Clause). Weights from
`https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/<file>`; the architecture (`CifarResNet`,
`BasicBlock`) is copied from `pytorch_cifar_models/resnet.py` at commit `786c16252c0fc58ee9adac063f8337cc4a7a497a`
with its BSD notice, and weights load with `torch.load(..., weights_only=True)`, so no code is fetched at run time.
The training logs were read in the screen
(`https://raw.githubusercontent.com/chenyaofo/pytorch-cifar-models/8ec775d2b526fbb3009202a24988e6f1074185a4/logs/<dataset>/<arch>/default.log`);
the accuracy gate uses the values recorded under Screen, so the run needs no log.

| `<file>` | Bytes | sha256 |
|---|---|---|
| cifar10_resnet20-4118986f.pt | 1,139,055 | `4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8` |
| cifar10_resnet32-ef93fc4d.pt | 1,944,567 | `ef93fc4d3ea83c08d75bfd6fc31af56047cfa241608c9ba3a1f6dc11cca20dd9` |
| cifar10_resnet44-2a3cabcb.pt | 2,750,015 | `2a3cabcbd9a591071cab99c0bcb6aa4f9baf3f73a43e6c2f67aa3ac18342388d` |
| cifar10_resnet56-187c023a.pt | 3,555,463 | `187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b` |
| cifar100_resnet20-23dac2f1.pt | 1,162,479 | `23dac2f1bc53fd65b9fd0bd30a46f91ab39fa16505430cc7999662237598209d` |
| cifar100_resnet32-84213ce6.pt | 1,967,991 | `84213ce69c556d1e3b983dc13d154a92d4132113592eae55215a656f62bfb896` |
| cifar100_resnet44-ffe32858.pt | 2,773,439 | `ffe32858c8e3c3b92ab8cb7b928dc7145f904991734f25f3718c9e080f06f2dc` |
| cifar100_resnet56-f2eff4c8.pt | 3,578,887 | `f2eff4c8461ca1e0d39af83a65f7243bf7d29ec421efee3064bcee93a3caaa73` |

**Images** for arm Z and ablation 6:

| File | URL | Bytes | sha256 | Licence |
|---|---|---|---|---|
| cifar-10-python.tar.gz | `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz` (redirects to cave.cs.toronto.edu; md5 `c58f30108f718f92721af3b95e74349a` as on the page) | 170,498,071 | `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` | none stated; cite Krizhevsky 2009 |
| cifar-100-python.tar.gz | `https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz` (md5 `eb9058c3a382ffc7106e4002c42a8d85`) | 169,001,437 | `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7` | as above |
| cifar10.1_v6_data.npy | `https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/d9982abb0bfc4846b8d13a11e66b887d946205d0/datasets/cifar10.1_v6_data.npy` | 6,144,128 | `2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6` | MIT |
| cifar10.1_v6_labels.npy | same folder | 8,128 | `ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448` | MIT |

Files land in `data/logits/`, `data/zoo/`, `data/cifar/` and `data/cifar10_1/`.

**Loading and cleaning**:

- The logit pickles come from a third-party repository, so they are read with a restricted `pickle.Unpickler` that
  accepts only `numpy.core.multiarray._reconstruct`, `numpy.ndarray` and `numpy.dtype` (mapped to `numpy._core` under
  NumPy 2) and refuses anything else. Labels are flattened to `int64`; logits are cast to float64 before any fit
  (the C1 values compared with Kull keep float32, see Metrics).
- Arm Z images: the test batch of each tarball (CIFAR-10 `test_batch` key `labels`; CIFAR-100 `test` key
  `fine_labels`); each row of 3,072 bytes holds the red, green and blue 32×32 planes in that order; scale to [0, 1],
  normalise per channel with the training config of the logs (CIFAR-10 mean 0.4914, 0.4822, 0.4465, std 0.2023,
  0.1994, 0.201; CIFAR-100 mean 0.507, 0.4865, 0.4409, std 0.2673, 0.2564, 0.2761); no crop, no flip. CIFAR-10.1 is
  stored NHWC and is transposed. Inference in float32, `model.eval()`, `torch.inference_mode()`, batch 500; logits
  cached in `data/zoo_logits/<dataset>_<arch>.npz` with the sha256 of the weights that produced them.
- Nothing is dropped. The SVHN calibration set keeps its duplicate logit rows (see Screen).

### Screen (run before any model, 2026-12-16)

A throwaway script downloaded every file above, hashed it and looked at shapes, labels and logs; no network was run
and no calibrator was fitted.

- **Logits**: 11 files, 35,686,379 bytes. Each file's sha256 equals the `oid` of its Git LFS pointer in the
  repository. The pickles reference only the three NumPy globals above. Logits are float32 and finite everywhere.
  Calibration sets: 5,000 × K (SVHN 6,000 × 10); test sets 10,000 × K (SVHN 26,032 × 10).
- **The calibration images were never trained on**: in all 10 CIFAR files the test labels equal the official test
  labels in order, and the calibration labels equal the official training labels at the indices
  `numpy.random.RandomState(333).permutation(50000)[:5000]`, which is what
  `sklearn.model_selection.train_test_split(test_size=0.1, random_state=333)` holds out in NN_calibration's training
  scripts. The ResNet-110 script trains on the other 45,000 images and saves the final epoch; the repository also
  holds `_best` checkpoints for the stochastic-depth networks, so for those the calibration set may have chosen the
  epoch (see Risks).
- **Class balance**: CIFAR-100 calibration 34 to 63 images per class, test 100 per class; CIFAR-10 calibration 476
  to 527, test 1,000. SVHN calibration 600 per class, with 135 groups of identical logit rows (273 rows); SVHN test
  1,595 to 5,099 per class.
- **Zoo weights**: 8 files, 18,871,896 bytes; each sha256 starts with the 8-character tag in its file name. The
  checkpoints are zip archives whose pickle references only `OrderedDict` and torch tensor rebuilds.
- **Zoo training (logs)**: batch 256 and 196 iterations per epoch, so all 50,000 training images were used for
  training; 40 evaluation iterations per epoch, so the 10,000 test images were scored after every epoch; SGD with
  Nesterov momentum, learning rate 0.1, weight decay 5e-4, cosine schedule, 200 epochs. The README accuracies are the
  best test epochs (epochs 183 to 199); the final epoch is 0 to 0.35 points lower. The test set therefore served for
  checkpoint selection, and arm Z's calibration set must be carved from the test set.
- **Zoo accuracy gate values** (README best epoch / epoch 200): CIFAR-100 ResNet-20 68.83 / 68.48, ResNet-32 70.16 /
  70.00, ResNet-44 71.63 / 71.63, ResNet-56 72.63 / 72.37; CIFAR-10 ResNet-20 92.60 / 92.56, ResNet-32 93.53 / 93.41,
  ResNet-44 94.01 / 93.85, ResNet-56 94.37 / 94.21. Final-epoch training accuracy: CIFAR-100 91.9, 97.8, 99.4 and
  99.7 % for depths 20 to 56; CIFAR-10 99.87 to 99.98 %.
- **CIFAR tarballs**: md5 equal the page's; 50,000 training and 10,000 test labels each; test sets balanced (1,000 or
  100 per class). **CIFAR-10.1 v6**: 2,000 images (uint8, 32×32×3), 200 per class.
- **Licences**: logits MIT; zoo code and weights BSD-3-Clause; CIFAR-10.1 MIT; the CIFAR page states no licence and
  asks for a citation of Krizhevsky (2009); SVHN images are "for non-commercial use only" and enter only through
  derived logits. Every download is anonymous.

### Protocol

- **Arm G (replication)**: 11 networks (ResNet-110, ResNet-110 SD, Wide ResNet-32, DenseNet-40 and LeNet-5 on
  CIFAR-10 and CIFAR-100; ResNet-152 SD on SVHN). Calibrate on the file's calibration set, evaluate on its test set:
  Guo's 45,000/5,000/10,000 protocol (Sec. 5, p. 7).
- **Arm Z (independent networks)**: ResNet-20, 32, 44 and 56 on CIFAR-10 and CIFAR-100, inference on CPU. Split each
  test set once, stratified by class with one `numpy.random.default_rng(0)` per dataset (for each class in
  increasing label order, `rng.permutation` of its test indices, first half to calibration), into a calibration half
  (5,000) and an evaluation half (5,000); the split is shared by the four networks of a dataset.
- **Gates, before any calibrator runs**: (1) C1's match against Kull for every G network, in Kull's arithmetic
  (Metrics); (2) every zoo network's test accuracy within 0.05 points of its README or epoch-200 value (record which,
  as it tells whether the released weights are the test-selected epoch). A failed gate (1) stops the run; a failed
  gate (2) stops arm Z (C3a's Z rows, C9, ablations 5 and 6) and is reported.
- **Methods** (float64 throughout; $\mathbf s = \sigma(\mathbf z)$; ties in $\arg\max$ go to the lowest class index,
  as `numpy.argmax`; a renormalised vector with zero sum becomes uniform):
  - *TS*: minimise $f(\beta)$ by `scipy.optimize.minimize_scalar(method="bounded")` on $\beta \in [0.01, 10]$ with
    `xatol=1e-10`, and check $|f'(\hat\beta)| < 10^{-6} n$; report $\hat T$, $\mathrm{se}(\hat T)$ and the moment
    residual.
  - *VS*: minimise the mean calibration NLL per image (the scale of MS-ODIR's objective) of
    $\sigma(\mathbf w \odot \mathbf z + \mathbf b)$ with L-BFGS-B (analytic gradient), start at
    $\mathbf w = \hat\beta \mathbf 1$, $\mathbf b = 0$, `gtol=1e-8`, `maxiter=5000`. The problem is convex;
    $\mathbf b$ is defined up to a common shift.
  - *MS*: the same for $\sigma(W\mathbf z + \mathbf b)$, start at $W = \hat\beta I$, $\mathbf b = 0$, `gtol=1e-6`,
    `maxiter=500`. Without regularisation the optimum can lie at infinity, so the result is conditional on this
    stopping rule; log the iterations used and the final calibration NLL.
  - *MS-ODIR*: minimise
    $\frac1n\sum_i -\log\sigma(W\mathbf z_i + \mathbf b)_{y_i} + \frac{\lambda}{K(K-1)}\sum_{j\ne k} w_{jk}^2 + \frac{\mu}{K}\sum_k b_k^2$
    (Kull Sec. 3, written on logits), L-BFGS-B from $W = \hat\beta I$, $\mathbf b = 0$, `gtol=1e-7`,
    `maxiter=2000`. Hyperparameters by 5-fold cross-validation on calibration NLL (`KFold(shuffle=True,
    random_state=0)`) over $G = \{10^{-4}, 10^{-3}, \dots, 10^{6}\}$: stage 1 with $\lambda = \mu \in G$, stage 2 with
    $\lambda$ fixed at the stage-1 winner and $\mu \in G$; then refit on the whole calibration set. Kull averages
    the five fold models; this case refits once, a stated difference.
  - *HB* (Guo): per class $k$, 15 equal-width bins on $s_{ik}$ with intervals $((m-1)/15, m/15]$ (the first closed
    at 0); $\theta_{km}$ = share of $y = k$ among calibration images in bin $m$; an empty bin gets its midpoint
    $(m - \frac12)/15$; output $\theta_{k,m(s_k)}$, renormalised over classes.
  - *Iso* (Guo): per class, `sklearn.isotonic.IsotonicRegression(y_min=0, y_max=1, increasing=True,
    out_of_bounds="clip")` on $(s_{ik}, \mathbb 1\{y_i = k\})$; renormalised.
  - *BBQ* (Naeini et al. 2015, one-vs-all as in Guo): per class, with $N$ calibration scores, binning models with
    $B \in \{\lceil N^{1/3}/10\rceil, \dots, \lfloor 10 N^{1/3}\rfloor\}$ equal-frequency bins ($N = 5{,}000$: 2 to
    170); bin $b$ holds sorted positions $\lfloor (b-1)N/B\rfloor$ to $\lfloor bN/B\rfloor - 1$, boundaries at the
    midpoint of the two scores either side, outer edges 0 and 1, right-closed intervals; $p_b$ the midpoint of the
    bin's interval, $\alpha_b = \frac{N'}{B}p_b$, $\beta_b = \frac{N'}{B}(1-p_b)$, $N' = 2$;
    $$\log P(D\mid M) = \sum_{b=1}^{B}\Big[\log\Gamma\big(\tfrac{N'}{B}\big) - \log\Gamma\big(N_b + \tfrac{N'}{B}\big) + \log\Gamma(m_b + \alpha_b) - \log\Gamma(\alpha_b) + \log\Gamma(n_b + \beta_b) - \log\Gamma(\beta_b)\Big],$$
    with $N_b$, $m_b$, $n_b$ the counts of all, positive and negative calibration images in bin $b$; uniform prior
    over models; prediction $\sum_M w_M \frac{m_b + \alpha_b}{N_b + \alpha_b + \beta_b}$ with
    $w_M \propto P(D \mid M)$. Models with $w_M < 10^{-8}\max_M w_M$ are dropped (a numerical cut; Naeini's
    score-gap pruning is omitted). Renormalised over classes.
  - *conf-HB* (Gupta, Ramdas Alg. 1): bins at the empirical $j/15$ quantiles ($j = 1, \dots, 14$) of the calibration
    confidences, outer edges 0 and 1, right-closed intervals; $\theta_b$ = accuracy of the calibration images in bin
    $b$; output confidence $h = \theta_{b(\hat c)}$ with $\hat y$ unchanged. For NLL and Brier the vector is
    completed as $q_{\hat y} = h$, $q_k = (1-h)\exp(z_k - z_{\hat y})/\sum_{j \ne \hat y}\exp(z_j - z_{\hat y})$ for
    $k \ne \hat y$, computed from the logits (the largest top-two gap in the files is 70.8, so the sum stays
    positive).
  - *BBQ and conf-HB, ties*: calibration counts ($N_b$, $m_b$, $n_b$; $\theta_b$) use the same right-closed
    intervals as test images, applied once the boundaries are set, so a run of equal scores stays in one bin; bins
    emptied by coinciding edges drop out.
- **Metrics**, all on the test set: ECE-15 and NLL (judged); error and changed predictions; proxy metrics: Brier
  $\frac1n\sum_i\sum_k(\hat q_{ik} - \mathbb 1\{y_i = k\})^2$ (Kull's tables divide by $K$), MCE-15 (Guo Eq. 5),
  classwise-ECE with 15 equal-width bins (Kull Eq. 4), equal-mass ECE-15, ECE-sweep (equal-mass bins, the largest
  bin count that keeps bin accuracies non-decreasing, Roelofs et al. 2022, with the $\ell_1$ gap as in Guo), and the
  debiased $\ell_2$ calibration error on 15 equal-mass bins (Kumar et al. 2019, Sec. 5):
  $\big[\sum_b \frac{n_b}{n}\{(\bar c_b - \bar y_b)^2 - \frac{\bar y_b(1-\bar y_b)}{n_b - 1}\}\big]_+^{1/2}$. NLL
  clips probabilities below at $10^{-15}$ and renormalises. For conf-HB, ECE uses $(h, \hat y)$. The C1 values
  compared with Kull use Kull's arithmetic: float32 logits, softmax after subtracting the matrix-wide maximum, row
  normalisation, clipping at $10^{-15}$ and renormalisation (2.0174 on densenet40_c100 against 2.01666 in float64);
  every method comparison uses float64 row-wise log-softmax.
- **Outputs**: `results/metrics.json` (point values and intervals per network and method), `results/claims.json`
  (each claim's statistic, interval, tolerance and match), `results/temperatures.csv` ($\hat T$, se, interval),
  `results/run_info.json` (hardware, library versions, $B$, timings), reliability diagrams for c100_resnet110 and
  c100 ResNet-56 per method in `results/figures/`.

### Ablations: one per explanation of "TS wins on ECE"

| # | Explanation | Arm | Time |
|---|---|---|---|
| 0 | Noise of one split of one network | the paired bootstrap itself: per-network intervals and C4's interval | in the main run |
| 1 | Variance: the larger maps overfit 5,000 images, so TS wins only at this calibration size | arm G learning curves: one stratified split of each test set (seed 0, the procedure of arm Z's split) into half A and half B; calibration sets of $n \in$ {250, 500, 1000, 2500, 5000, 10000} drawn without replacement, stratified by class, from the calibration images plus half A, 20 draws per $n$ (seeded); on the CIFAR networks, whose pool holds 10,000 images, $n = 10{,}000$ uses the whole pool once; evaluation on half B; all eight methods, MS-ODIR re-tuned per $(n,$ network$)$ on the first draw; report ECE-15 and NLL curves and the smallest $n$ (if any) where a method's mean falls below TS's beyond the draws' 90 % spread | hours |
| 2 | Bias: Guo's mechanism, a one-dimensional miscalibration | C5's $S$, the coefficient of variation of VS's $\mathbf w$, the off-diagonal norm of MS-ODIR's $W$, and MS-ODIR-zero (off-diagonals set to 0, Kull Table 21) | in the main run |
| 3 | Estimator artefact: equal-width ECE-15 favours continuous outputs and under-reports scaling methods' error | C4's statistic recomputed with equal-mass ECE-15, ECE-sweep, debiased $\ell_2$ error, equal-mass ECE with 30 and 100 bins, classwise-ECE and Brier; the ranking is robust where each interval keeps its sign | in the main run |
| 4 | Weak forms of the binning baselines (one-vs-all renormalisation, changed predictions) | variants: HB with equal-mass bins; one-vs-all HB, Iso and BBQ with the original prediction kept (only the predicted class's renormalised probability used as confidence); top-label HB (Gupta, Ramdas Alg. 2, 15 bins per predicted class); confidence isotonic; conf-HB with 5, 10, 20 and 30 bins | about 5 min |
| 5 | Network population: Guo-era networks with weight decay 1e-4 and step schedules | arm Z (C9): ResNets trained with weight decay 5e-4 and a cosine schedule; uncalibrated ECE against depth reported | in the main run |
| 6 | Assumption A1, one distribution | arm Z CIFAR-10 networks: calibrators fitted on the calibration half, evaluated on CIFAR-10.1 v6 (Recht et al. 2018) and on the evaluation half; ECE-15, NLL, accuracy and TS's rank on each | about 2 min |

The variance reading is supported if a larger map overtakes TS as $n$ grows (ablation 1); the mechanism reading if
$S$ stays near 1 and VS's weights near constant on the modern networks while TS stays ahead at every $n$; the
estimator reading if TS's lead disappears under the equal-mass and debiased estimators.

### Tests (pytest, before the full run)

Simulations drawn from the temperature family favour TS by construction; these tests check correctness and power,
and leave the comparison to the real logits.

- **ECE-15**: a hand-built example of 6 points, two on bin edges ($1/15$ and $1$), matches Guo's Eq. 3 with the
  right-closed convention; perfectly calibrated synthetic confidences ($c \sim \mathrm{Beta}(5, 2)$, correctness
  $\sim \mathrm{Bernoulli}(c)$, $n = 10^6$) give ECE-15 below 0.002; confidences overstated by 0.1 (correctness
  $\sim \mathrm{Bernoulli}(c - 0.1)$, $c \in [0.1, 1]$) give 0.100 ± 0.002. The debiased $\ell_2$ estimator averages
  within 0.003 of 0 over 200 calibrated samples of $n = 2{,}000$ while the plug-in stays above it.
- **TS recovers a known temperature**: latent class $c_i$ uniform on $K \in \{10, 100\}$ classes, true logits
  $\mathbf u_i = 3\,\mathbf e_{c_i} + \boldsymbol\varepsilon_i$ with $\boldsymbol\varepsilon_i \sim N(0, I_K)$,
  labels $y_i \sim \mathrm{Categorical}(\sigma(\mathbf u_i))$, network logits $\mathbf z_i = T^*\mathbf u_i$ with
  $T^* = 2.5$; on $n = 5{,}000$, $\hat T$ lies within 3 standard errors of $T^*$; on a fresh $2\times10^5$ sample the
  ECE-15 of $\sigma(\mathbf z/\hat T)$ is below 0.005; with $T^* = 1$, $\hat T \in [0.95, 1.05]$; the bounded search
  and an L-BFGS fit agree to $10^{-6}$ in $\beta$.
- **Power check**: with class-dependent truth $\mathbf z_i = D\mathbf u_i$, $D = \mathrm{diag}(d)$, $d_k$
  alternating 1.5 and 3.0 ($K = 10$, $n = 20{,}000$), VS recovers each $1/d_k$ within 10 % and beats TS on held-out
  NLL with a paired bootstrap interval above 0; with scalar truth ($d_k = 2.5$) the held-out NLL of VS and TS differ
  by less than 0.005. MS-ODIR with $\lambda = \mu = 10^{6}$ matches VS and with $\lambda = \mu = 0$ matches MS, both
  within 0.001 nats.
- **Binning**: binary scores $s \sim \mathrm{Beta}(2, 2)$ with $P(Y = 1 \mid s) = s^2$, $n = 20{,}000$: HB, Iso, BBQ
  and conf-HB bring ECE-15 on a fresh $10^6$ sample below 0.01. BBQ's log marginal likelihood of a 2-bin model equals
  a direct Beta-binomial computation (`scipy.special.betaln`) to $10^{-9}$, and its weights sum to 1.
- **Invariance**: TS and conf-HB leave $\arg\max$ unchanged on 1,000 random logit matrices.
- **Bootstrap**: a method compared with itself gives the interval [0, 0]; two runs with the same seeds give identical
  outputs.
- **Loading**: the restricted unpickler loads a tuple of NumPy arrays and refuses a pickle that references
  `os.system`; `fetch` refuses a file whose sha256 differs.

### Project and commands

A uv project in this folder (Python 3.12), package `temperature_scaling_calibration`, dependencies checked on PyPI on
2026-12-16: numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, joblib 1.6.0, torch 2.15.0 (CPU wheels from
`https://download.pytorch.org/whl/cpu`, declared as an explicit `[[tool.uv.index]]` with a `[tool.uv.sources]` entry
for torch; it serves cp312 wheels for Windows and Linux x86-64), matplotlib 3.11.2; dev: pytest 9.2.0. Modules:
`fetch`, `data` (restricted loading, zoo inference), `zoo_resnet` (vendored architecture), `calibrators`, `metrics`,
`bootstrap`, `run`, `ablations`.

```bash
uv sync
uv run python -m temperature_scaling_calibration.fetch       # downloads data/, checks every sha256
uv run python -m temperature_scaling_calibration.run         # gates, arms G and Z, ablations 0, 2, 3, 5; writes results/
uv run python -m temperature_scaling_calibration.ablations   # ablations 1, 4, 6; writes results/ablations.json
uv run pytest
```

### Compute budget

CPU only, parallel over bootstrap replicates with joblib (one BLAS thread per worker). Measured single-thread fit
times on c100_resnet110 (by the plan review): MS 4 s; MS-ODIR 1.6 s ($\lambda = \mu = 10^4$) to 24 s ($10^{-4}$,
iteration limit). Estimates for an 8-core desktop derived from them, to be replaced by measured times: zoo inference
about 2 min; MS-ODIR tuning about 15 CPU-minutes per 100-class network (about 17 min on 8 cores for the nine);
MS-ODIR refits at a small $\lambda$ up to about 90 min of the main run at $B = 200$; ablation 1 takes hours. The
pilot times one full MS-ODIR tuning and 20 replicates of the slowest network; bootstrap refits of MS-ODIR start from
the full-sample solution (unique optimum for $\lambda, \mu > 0$). If the projected main run exceeds 60 min on the
machine at hand, $B$ drops to 100 for every method and network. The pilot measures time only and its metrics are
discarded.

### Risks

- Arm G's networks come from Kängsepp's Keras training, a different run from Guo's: uncalibrated ECE differs (CIFAR-100
  ResNet-110: 18.48 % against 16.53 %), and the LeNet-5 networks differ most (CIFAR-100 error 66.41 % in Kull Table 18
  against 44.92 % in Guo Table S2). Guo's magnitudes are therefore compared by direction.
- Checkpoint selection: NN_calibration holds `_best` files for the stochastic-depth networks, so their calibration
  set may have picked the epoch; arm Z's released weights may be the best test epoch. Either makes the held-out data
  slightly familiar to the network; the zoo gate records which weights were released.
- ECE-15 differences between good calibrators are a few tenths of a point, close to the estimator's bias on
  10,000 images; ablation 3 shows how much the verdict depends on the estimator.
- Unregularised MS has no finite optimum in general; its numbers hold for the stated stopping rule only.
- Implementation details absent from the sources (empty HB bins, BBQ boundaries and pruning, tie-breaking, NLL
  clipping, MS start) are fixed above; other choices could move the binning arms by tenths of a point.
- MS-ODIR keeps its tuned $(\lambda, \mu)$ across bootstrap replicates, so its interval omits tuning variance.
- SVHN's ECE is below 1 % before calibration, near the estimator's floor; its calibration set holds duplicates.
- Hosting: Git LFS bandwidth limits on media.githubusercontent.com can block downloads; NN_calibration also links a
  public Google Drive folder, a manual fallback.
- The BASE reading's $1 - 0.10/3$ intervals rest on the outer 1.67 % of the replicates in each tail: about 3
  replicates at $B = 200$ and under 2 at $B = 100$, so their end points are noisy.

### Plan changes after independent review (before any run)

Applied on 2026-12-17 from the independent plan review; no tolerance changed.

- Finding 1 (blocker): C1's comparison with Kull, and so gate (1), uses Kull's float32 arithmetic with the matrix-wide maximum (Metrics, Loading, gate, C1 row), which removes the 0.00074-nat gap on densenet40_c100; method comparisons stay in float64.
- Finding 2: bootstrap indices are drawn once per image set (G: CIFAR-10, CIFAR-100, SVHN; Z: CIFAR-10, CIFAR-100 halves) and shared by every network on it; seeds `SeedSequence([2026, b, d])`.
- Finding 3: BASE 0 when TS loses beyond noise on both judged metrics, to one alternative or to two, with ECE intervals at level $1 - 0.10/3$; the review sets that level in the 0 branch, and the stricter reading applies it to the 2 branch as well.
- Finding 4: conf-HB's completed vector is computed from the logits, which stays finite where $s_{\hat y}$ rounds to 1.
- Finding 5: BBQ and conf-HB count calibration images with the test-time right-closed intervals, so tied scores share one bin.
- Finding 6: VS and MS minimise the mean NLL per image, the scale of MS-ODIR's objective.
- Finding 7: Compute budget rewritten from measured fit times; the pilot times one MS-ODIR tuning and 20 replicates of the slowest network; MS-ODIR bootstrap refits start from the full-sample solution; ablation 1's time is hours.
- Finding 8: ablation 1 draws without replacement, stratified by class; on CIFAR, $n = 10{,}000$ is the whole pool once.
- Finding 9: a failed gate (2) stops arm Z only (C3a's Z rows, C9, ablations 5 and 6) and is reported.
- Finding 10: the cases index row is applied by the Lead, who keeps `cases/README.md`.
- Finding 11: the c10_lenet5 share $S$ is 0.28 (C5, C5b row, Lessons).
- Finding 12: the manifest line names the full file, `probs_<name>_logits.p`.
- Finding 13: C6 quotes Guo's sentence in full; C7 also tests "even when applying regularization".
- Finding 14: PARAMS and READ quote Guo verbatim; PARAMS cites Fig. S1.
- Finding 15: arm Z's stratified split procedure is stated; ablation 1's halves use the same procedure.
- Consequence of finding 3: one new risk line on the noisy tails of the $1 - 0.10/3$ intervals.

## Lessons

To be confirmed by the reproduction; derived facts so far:

- On the eight non-LeNet CIFAR networks of arm G, one temperature captures 95 to 99 % of the NLL gain of the best of
  vector scaling and MS-ODIR, and 28 to 45 % on the two LeNet-5 networks (computed from Kull Table 13). Deep,
  batch-normalised networks trained to near-zero training loss are overconfident by a common factor; a weak network's
  errors are class-specific, and there the extra parameters pay.
- The judged metric picks the winner: on the same logits, temperature scaling has the lowest mean ECE among Kull's
  six arms (1.20 points over the 11 networks, against 1.24 for VS and 1.51 for MS-ODIR, Table 15), while MS-ODIR has
  lower NLL than TS on 10 of 11 (Table 13).
- A map that rescales every logit by one positive number keeps the classifier's decisions by construction; one-vs-all
  binning changes them (Guo Table S2: error +6.3 to +9.1 points on CIFAR-100).
- Problem features that call for this pattern: a high-capacity model whose training loss fell far below its test
  loss, a few thousand held-out labels, decisions that must keep the model's ranking, and probabilities consumed
  downstream. It fails when miscalibration differs by class (weak models) and when deployment data shift away from
  the calibration data (ablation 6; Ovadia et al. 2019).

## Limits and open checks

- Guo's Birds, Cars and ImageNet rows and the four NLP rows are outside the case: the Birds and ImageNet ResNet-152
  logits were removed from the GitHub repository in July 2021 (commits `814e673`, `c50beb1`), no Cars logits are
  listed, ImageNet images need a licence, and the NLP networks are unreleased.
- One trained network per architecture: training-run variance is unmeasured; the bootstrap covers calibration and
  test sampling only.
- Later calibrators are left out: Dirichlet-ODIR, ensemble temperature scaling (Zhang et al. 2020), spline
  calibration (Gupta et al. 2021), scaling-binning (Kumar et al. 2019), I-Max binning (Patel et al. 2021).
- Shift is tested on one dataset (CIFAR-10.1); corrupted-image benchmarks (CIFAR-10-C, 2.9 GB) would extend
  ablation 6.
- The check that would change the verdict: C8 or C7 holding while C4 holds would mean TS wins Guo's comparison yet
  loses to a stronger alternative on one judged metric, which caps BASE at 1.

## Sources

1. Guo, Pleiss, Sun, Weinberger, On Calibration of Modern Neural Networks, ICML 2017, [arXiv:1706.04599](https://arxiv.org/abs/1706.04599): ECE and NLL definitions (Sec. 2, Eqs. 3 and 6, p. 3), the methods (Sec. 4, pp. 4 to 6, Eq. 9), Table 1 (p. 6), the claims of Sec. 5 (pp. 7 and 8), Claim 1 (Sec. S2, p. 11), Tables S2 and S3 (p. 13).
2. Kull, Perello-Nieto, Kängsepp, Silva Filho, Song, Flach, Beyond temperature scaling: Dirichlet calibration, NeurIPS 2019, [arXiv:1910.12656](https://arxiv.org/abs/1910.12656): the ODIR loss (Sec. 3), the deep-network protocol (Sec. 4.2), Tables 13 (log-loss), 15 (confidence-ECE), 18 (error) and 21 on the same logits.
3. Kängsepp, [markus93/NN_calibration](https://github.com/markus93/NN_calibration) (MIT): the 11 logit files, the training scripts (`train_test_split(test_size=0.1, random_state=333)`, final epoch saved), and notebook outputs whose uncalibrated 15-bin ECE equals Kull's Table 15.
4. [dirichletcal/experiments_dnn](https://github.com/dirichletcal/experiments_dnn) (MIT): Kull's temperature scaling (BFGS on log-loss from $T = 1$, 50 iterations), the 15-bin ECE (`scripts/utility/evaluation.py`) and the ODIR grid (`scripts/tune_cal_odir.py`).
5. Gupta, Ramdas, Top-label calibration and multiclass-to-binary reductions, ICLR 2022, [arXiv:2107.08353](https://arxiv.org/abs/2107.08353): Algorithms 1 and 2, Remark 1, Sec. 2.1, Table 2.
6. Naeini, Cooper, Hauskrecht, Obtaining Well Calibrated Probabilities Using Bayesian Binning, AAAI 2015, [PMC4410090](https://pmc.ncbi.nlm.nih.gov/articles/PMC4410090/): the BBQ score, $N' = 2$, the bin range with $C = 10$.
7. Zadrozny, Elkan, Obtaining calibrated probability estimates from decision trees and naive Bayesian classifiers, ICML 2001 (histogram binning); Transforming classifier scores into accurate multiclass probability estimates, KDD 2002 (isotonic regression, one-vs-all renormalisation).
8. Platt, Probabilistic outputs for support vector machines, Advances in Large Margin Classifiers, 1999.
9. Kumar, Liang, Ma, Verified Uncertainty Calibration, NeurIPS 2019, [arXiv:1909.10155](https://arxiv.org/abs/1909.10155): scaling methods "less calibrated than reported", the debiased estimator.
10. Roelofs, Cain, Shlens, Mozer, Mitigating Bias in Calibration Error Estimation, AISTATS 2022, [arXiv:2012.08668](https://arxiv.org/abs/2012.08668): equal-mass bins, ECE-sweep.
11. Minderer et al., Revisiting the Calibration of Modern Neural Networks, NeurIPS 2021, [arXiv:2106.07998](https://arxiv.org/abs/2106.07998): recent non-convolutional models are among the best calibrated.
12. Ovadia et al., Can You Trust Your Model's Uncertainty?, NeurIPS 2019, [arXiv:1906.02530](https://arxiv.org/abs/1906.02530): post-hoc calibration falls short under shift.
13. Recht, Roelofs, Schmidt, Shankar, Do CIFAR-10 Classifiers Generalize to CIFAR-10?, 2018, [arXiv:1806.00451](https://arxiv.org/abs/1806.00451), and [modestyachts/CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1) (MIT): CIFAR-10.1 v6.
14. Chen, [chenyaofo/pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models) (BSD-3-Clause): ResNet weights, accuracies and training logs.
15. Krizhevsky, Learning Multiple Layers of Features from Tiny Images, tech report 2009; [CIFAR page](https://www.cs.toronto.edu/~kriz/cifar.html) with the md5 sums.
16. Netzer et al., Reading Digits in Natural Images with Unsupervised Feature Learning, NIPS workshop 2011; [SVHN page](http://ufldl.stanford.edu/housenumbers/): "for non-commercial use only".
17. Gneiting, Raftery, Strictly Proper Scoring Rules, Prediction, and Estimation, JASA 2007: NLL and Brier as proper scores.
18. Jaynes, Information Theory and Statistical Mechanics, Physical Review 1957: the maximum-entropy principle behind Guo's Claim 1.
