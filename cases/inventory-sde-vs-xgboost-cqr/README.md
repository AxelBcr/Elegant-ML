---
title: "Forecast accuracy versus decision cost: XGBoost + CQR against a seasonal OU SDE"
slug: inventory-sde-vs-xgboost-cqr
status: not-reproduced
domain: inventory control
problem: daily replenishment of retail SKUs under uncertain demand and supply, judged on total inventory cost over a held-out period
sources:
  - Axel's founding example (2026-12-16), quoted in the section "The claim"
  - arXiv:1905.03222 (conformalized quantile regression)
  - arXiv:1703.04529 (task-based end-to-end learning)
  - doi:10.1016/j.ijpe.2019.107597 (forecasting models fitted for inventory cost)
data:
  name: UCI Online Retail II
  url: https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
  licence: CC BY 4.0
  sha256: 572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb
score_claimed: 6/14
score_verified: 7/14
rubric: 0.1.1
updated: 2026-12-17
---

# Forecast accuracy versus decision cost: XGBoost + CQR against a seasonal OU SDE

## At a glance

- **Verdict**: not-reproduced (simplification by the BASE gate)
- **Score**: verified 7/14; claimed 6/14; rubric 0.1.1
- **Deciding choice**: B is a Gaussian seasonal OU model of log1p demand, and C2 is read from the 90 % interval of J(A) minus J(B) above 0; flips if B's demand model matched the data's multi-day totals (argued); modelling zero-demand days apart removes 81 % of B's extra cost and still leaves B-hurdle 0.94 M above A (interval [0.36, 1.49]), so the verdict holds (tested by rerun).
- **Regime**: 50 UCI Online Retail II SKUs with simulated supply (h=1, b=19, K=0), 161 test days and 20 supply seeds; the base run took 35 min on an 8-thread CPU.
- **Main failure**: C2: J(A) minus J(B) is -4.98 M [-7.65 M, -3.01 M] and B costs 1.86 times A; C3b reaches 32 of 50 SKUs against its 80 % bar.
- **Checks**: script lint 0 errors (2026-12-20); judge 2026-12-17

## In one paragraph

Two pipelines decide daily replenishment orders with the same Bellman step and differ only in how they describe the
future: a gradient-boosted quantile model with conformal calibration (A), or a seasonal Ornstein-Uhlenbeck SDE fitted
on history (B). The founding example reports that A forecasts better while B costs less. The candidate elegant
solution is B: a mechanism with readable parameters that wins on the metric that matters. The reproduction tests the
claim on public daily sales with simulated supply, and its ablations separate the possible causes: path dependence
of the scenarios, the quantile level the decision needs, tails, calibration, supply coupling, the SDE scheme and
scenario noise. A cost-tuned base-stock policy supplies the end-to-end arm the original comparison lacks.

Outcome of the reproduction (2026-12-17, `results/metrics.json`): not reproduced. A has the lower forecast loss
(C1 holds) and also the lower total cost: B costs 1.86 times A in geometric mean over SKUs, and the 90 % interval of
$\sum_{\text{SKU}} [J(A) - J(B)]$ lies below 0, so the key claim C2 is contradicted on this data. B's per-step
intervals are calibrated, while its log-normal paths put too much mass in the upper tail of lead-time demand, so it
overstocks. The cost-tuned base-stock arm is the cheapest arm; its lead over A is within noise.

Arms added after the results at Axel's request (2026-12-17, `results/added.json`; verdict, targets and tolerances
unchanged): an SDE that models zero-demand days apart (B-hurdle) cuts B's cost by 4.04 M and still costs 0.94 M more
than A (90 % interval [0.36, 1.49]), so C2 stays contradicted for the fairer SDE too; the base-stock arm on a grid 107
times larger, tuned once or refit monthly, stays level with A. The independent judge verified 7/14 for B (verdict
simplification), 7/14 for A and 9/14 for the cost-tuned base-stock.

## The claim

Axel's founding example, verbatim (2026-12-16, two typos fixed):

> There is a common misconception that accurate forecasts lead to good decisions. That is not always true.
>
> I trained an XGBoost with pinball loss on historical data and paired it with Conformalized Quantile Regression
> (CQR), then separately optimized the optimal decision using the Bellman equation based on samples obtained through
> inverse sampling of the estimated quantiles. The state is evolved through a transition function to obtain the
> update supply and inventory.
>
> Another approach to predict the future is to learn the stochastic dynamics described by a differential equations,
> and solve it. To do so, I constructed a seasonal Ornstein-Uhlenbeck process to model the coupled stochastic
> dynamics between inventory, demand, and supply. This SDE has got (unknown) parameters which we can estimate through
> historical data. Forecasting with this SDE model involves solving it with the Euler-Maruyama method (Euler's method
> for SDEs). You can see multiple forecast trajectories due to the stochastic nature of the diffusion component.
> Finally, we can find the optimal decisions by solving the Bellman equation, done in the same way as the XGBoost +
> CQR.
>
> Interestingly, XGBoost achieves lower forecast loss, yet, the total costs is lower for the SDE model! This suggests
> that end-to-end decision optimization is the main driver to the reduced costs. Optimizing for forecast accuracy
> followed by a separate decision optimization works, but is suboptimal.
>
> I also find SDEs particularly interesting because it is easier to understand what is going on than a black box ML
> model while achieving comparable loss performance. That makes it useful when you have got a small dataset (not
> suited for statistical learning), but then you can use domain knowledge to supply with additional structure for
> the SDE!

Three claims follow, and the reproduction tests each: (C1) A has the lower forecast loss; (C2) B has the lower total
cost; (C3) B's parameters are estimable and readable. C2 is the key claim. The reading "end-to-end decision
optimisation is the main driver" is a hypothesis about why: as described, both pipelines forecast first and then
decide with the same separate Bellman step, so neither is end-to-end. The plan adds an end-to-end arm to test that
reading.

## The problem

- **Decision**: each trading day $t$, for each SKU, the order quantity $q_t \ge 0$; it arrives $L = 3$ trading days
  later, reduced by a random yield.
- **Timing within day $t$**: receive $\rho_t\,q_{t-L}$; place $q_t$; serve $d_t$ from stock and backorder the rest;
  charge holding and backorder cost on the end-of-day net inventory $I_t$.
- **Judged metric**: total cost over the scored test days,
  $$J = \sum_t \Big( h\,[I_t]^+ + b\,[I_t]^- + K\,\mathbb{1}\{q_t > 0\} \Big),$$
  with $I_t$ the net inventory (negative when backordered), $h$ the holding cost per unit per day, $b$ the backorder
  cost per unit per day, $K$ the fixed cost per order. Base setting: $h = 1$, $b = 19$, $K = 0$, so the critical
  fractile is $\tau^* = b/(b+h) = 0.95$. Variants: $b \in \{4, 99\}$ ($\tau^* = 0.8, 0.99$) and $K \in \{10, 50\}$,
  in units of $h$.
- **Data**: daily unit sales per SKU from UCI Online Retail II (a UK online wholesaler-retailer, 2009-12-01 to
  2011-12-09, CC BY 4.0). Demand is real; supply and inventory are simulated (below), because no public dataset found
  holds sales, inventory and supply together.
- **Constraints**: backorders, daily review, lead time 3, random yield.

### The simulated environment

- **Inventory** follows the accounting identity (the transition function) and the timing above. The exact state is
  the net inventory, the $L$ orders in transit and the yield regime.
- **Supply**: one two-state Markov chain shared by all SKUs, stepped every trading day. Normal regime:
  $\rho \sim \mathrm{Beta}(38, 2)$ (mean 0.95); disrupted: $\rho \sim \mathrm{Beta}(5, 5)$ (mean 0.5). An order
  arriving on day $t$ is filled at $\rho_t$; the unfilled part is lost. Transitions:
  $$P(\text{normal} \to \text{disrupted}) = 0.01 + 0.04\,s(t) + 0.02\,\mathbb{1}\{D^{(5)}_t > \bar D^{(5)}(t)\}, \qquad P(\text{disrupted} \to \text{normal}) = 0.2,$$
  with $s(t)$ rising linearly from 0 on 1 October to 1 on 1 December, equal to 1 until 31 December and 0 otherwise;
  $D^{(5)}_t$ the demand of the 50 selected SKUs over the last 5 trading days and $\bar D^{(5)}(t)$ its seasonal mean
  from the training period. $\rho_t$ is observed every trading day.
- **Why this generator**: a regime-switching process from a different family than the OU, so the simulation does not
  favour B by construction. Supply depends on the calendar (peak-season disruptions) and on recent demand, a dynamic
  coupling that B's off-diagonal terms can pick up and that ablation 5 removes.
- **Seeds**: 20 supply seeds, shared by every arm (common random numbers). A sensitivity run uses a constant yield of
  1, where B models demand only.

## The elegant solution (B)

A seasonal Ornstein-Uhlenbeck process on $X_t = \big(\log(1 + d_t),\ \mathrm{logit}\,\rho_t\big)$, written for the
deviation from a seasonal mean (the form of Benth and Saltyte-Benth 2005):

$$X_t = \mu(t) + Y_t, \qquad dY_t = -\Theta\,Y_t\,dt + \Sigma\,dW_t,$$

with $\mu(t)$ a seasonal mean per component (annual Fourier harmonics, two by default, plus trading-weekday effects),
$\Theta$ a $2\times 2$ mean-reversion matrix (eigenvalues: reversion speeds; off-diagonal terms: demand-supply
coupling) and $\Sigma$ a lower-triangular diffusion. $\mu(t)$ is the seasonal mean of $X$, and every parameter has
units: half-lives $\ln 2/\lambda_i$ in trading days ($\lambda_i$ the eigenvalues of $\Theta$), seasonal amplitudes in
log units, noise scales per day. About 25 parameters per SKU.

- **Estimation**: fit $\mu$ by least squares on the training period. The exact one-day discretisation of $Y$ is a
  VAR(1), $Y_{t+1} = A\,Y_t + \eta_t$, $\eta_t \sim N(0, Q)$, with $A = e^{-\Theta}$ and
  $Q = \int_0^1 e^{-\Theta u}\Sigma\Sigma^\top e^{-\Theta^\top u}\,du$. Fit $A$ and $Q$ by Gaussian maximum
  likelihood; then $\Theta = -\log A$ (principal logarithm, real when no eigenvalue of $A$ lies on $(-\infty, 0]$),
  and $\Sigma\Sigma^\top$ solves $\Sigma\Sigma^\top - A\,\Sigma\Sigma^\top A^\top = \Theta Q + Q\Theta^\top$, $\Sigma$
  its Cholesky factor. When $A$ has no real logarithm, B forecasts that SKU with the fitted VAR(1) $(A, Q)$ and C3
  counts it as a miss. Mean reversion is biased fast in small samples (Wang, Phillips, Yu 2011): report a
  parametric-bootstrap bias correction and intervals.
- **Design choices, with the same budget as A**: the number of harmonics (1, 2 or 3) and weekday effects (on or off),
  chosen by the time-ordered cross-validation that tunes A, on the same mean pinball loss.
- **Forecast**: $S$ paths of $Y$ by Euler-Maruyama, as in the original, with step
  $h_{\mathrm{EM}} = \min\big(1/20,\ 0.1/\lambda_{\max}(\hat\Theta)\big)$ trading days, which keeps the
  stationary-variance inflation $1/(1 - \lambda h_{\mathrm{EM}}/2)$ below 5.3 %; then $X = \mu(t) + Y$ on each
  trading day, demand $d = \max(e^{X_1} - 1, 0)$, yield $\rho = \mathrm{logit}^{-1} X_2$; $H + L$ trading days per
  path.
- **Theory it rests on**: mean reversion around a seasonal mean; the OU's Gaussian transition; Euler-Maruyama's weak
  order 1 (Kloeden and Platen 1992; Higham 2001).
- **Choice made here**: inventory is the controlled state, so it evolves by the transition function inside the
  decision step. The original models inventory, demand and supply jointly in the SDE; with simulated history, the
  inventory path only reflects the historical ordering policy, so a three-component fit learns that policy. The
  three-component version is ablation B3: $X = \big(\log(1+d),\ \mathrm{logit}\,\rho,\ I/\bar m\big)$, with $I$ the
  simulated signed net inventory and $\bar m$ the training mean daily demand, fitted on a training history simulated
  under the seasonal-naive policy; in the decision step B3 supplies demand and yield paths only.

## Pipeline A and the shared decision step

- **A, forecast**: one global XGBoost per refit (version 3.4, `reg:quantileerror`) over the 50 SKUs, SKU id as a
  categorical feature, target in units, horizons 1 to $H + L$ with the horizon as a feature. `quantile_alpha` = 0.01,
  0.025, 0.05, 0.10, ..., 0.90, 0.95, 0.975, 0.99 (23 levels), so every decision fractile lies inside the grid.
  Features: lags and rolling means of demand, day of week, month, days to Christmas, and the SKU's last unit price
  observed at or before the forecast origin (the target day's price is unknown at the origin, and unit price falls
  with order size in this data). `max_depth`, `learning_rate`, `n_estimators` and `min_child_weight` are tuned once by
  time-ordered cross-validation on mean pinball inside the training period, 30 trials.
- **A, supply**: yield drawn independently from the empirical training distribution, as in the original.
- **A, calibration**: CQR (Romano, Patterson, Candes 2019, arXiv:1905.03222) with a one-sided correction per level
  (their Theorem 2). At each monthly origin $T$ and for each horizon, XGBoost is fitted on targets dated up to
  $T - 60$ trading days; conformity scores come from its forecasts of the targets in the 60 trading days before $T$,
  divided by each SKU's training mean demand and pooled across SKUs (about 3,000 per horizon and level); the
  calibrated model is used unrefitted until the next origin. Monotone rearrangement (sorting) then removes crossings
  (Chernozhukov, Fernandez-Val, Galichon, arXiv:0704.3649).
- **A, scenarios**: inverse transform sampling from the calibrated grid per horizon step, linear interpolation inside
  the grid, demand clamped at 0 below, an exponential tail above the 0.99 level (Pinson et al. 2009); steps sampled
  independently, as in the original.
- **Scenarios**: a scenario $s$ is a path $\big(d(s, j), \rho(s, j)\big)$ for $j = t, \dots, t + H + L - 1$. Each
  pipeline supplies its own: A independent steps, B Euler-Maruyama paths. $S = 1000$, with common random numbers
  across arms.
- **Shared decision step**: each day, a finite-horizon recursion on the inventory position $x$ (net inventory plus
  orders in transit, each counted at the pipeline's expected yield at arrival $\hat\rho$). The decision is the target
  position $y \ge x$, with order $q = (y - x)/\hat\rho_{k+L}$:
  $$C_k(x) = \min_{y \ge x}\Big\{ K\,\mathbb{1}\{y > x\} + G_k(y) \Big\}, \qquad G_k(y) = \frac{1}{S}\sum_{s=1}^{S}\Big[\ell_s(y) + C_{k+1}\big(y - d(s, k)\big)\Big], \qquad C_H \equiv 0,$$
  with $\ell_s(y) = h\,[I_s]^+ + b\,[I_s]^-$ the cost on the day the order lands and
  $I_s = y + \varepsilon_s - \sum_{j=k}^{k+L} d(s, j)$. At stage 0, $\varepsilon_s$ is the scenario's yield surprise
  on the orders in transit and on the new order, $\sum \big(\rho(s, \cdot) - \hat\rho\big)\,q$; at later stages
  $\varepsilon_s = 0$. $H = 10$, only the first order is placed (rolling horizon), and expectations are sample
  averages (sample average approximation). $G_k$ is evaluated on a grid of 200 positions with linear interpolation of
  $C_{k+1}$, and $\min_{y \ge x}$ uses a suffix minimum, so a stage costs grid size times $S$. With $K = 0$ the first
  order equals the myopic order-up-to level whenever the myopic levels do not fall within the horizon (Veinott 1965).
- **Shared approximations**: the scalar position stands for the exact state (transit orders and yield regime), and
  yield surprises enter at stage 0 only. Both pipelines use the same step.

## Baselines

Every order-up-to arm orders $q_t = (S_t - x_t)^+ / \bar\rho$, with $\bar\rho$ the arm's expected yield at arrival.

| Arm | What it is | Why it is here |
|---|---|---|
| Seasonal naive | $S_t$ = the empirical $\tau^*$ quantile (linear interpolation) of the 8 sums of demand over the $L+1$ trading days starting on the same weekday in each of the last 8 weeks; $\bar\rho$ = training mean yield | it won the only public backtest found on this dataset (weekly total net revenue against naive, moving average and damped Holt; collapseindex/online-retail-forecast); it is also the cost-ratio denominator and B3's history policy |
| Cost-tuned base-stock | $S_t = a + c\,\hat m_t$ ($\hat m_t$ the seasonal-naive mean of $(L+1)$-day demand), $(a, c)$ chosen per SKU among 30 candidate pairs by simulated training-period cost | the end-to-end arm: it optimises the judged cost directly (as in Kourentzes, Trapero, Barrow 2020; Ban and Rudin 2019) |
| Quantile at $\tau^*$ | XGBoost trained at the $\tau^*$ quantile of $(L+1)$-day cumulative demand; $S_t$ = its forecast | the newsvendor identity: one-period cost equals $(b+h)$ times the pinball loss at $\tau^*$ |
| A+Y | A's demand scenarios with B's fitted yield component, through the shared decision step | separates the demand forecaster from the supply information each side receives |
| Oracle ($K > 0$ only) | Wagner-Whitin on realised demand and yield | the cost floor; with $K = 0$ perfect foresight costs 0 after the first $L$ days |

## Why it is elegant

Scorecard of B from the source alone (Axel's qualitative description, with private data and code):

### Scorecard: seasonal OU SDE + Bellman (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | Forecast then decide with a separate Bellman step; evaluated on total cost ("the total costs is lower for the SDE model") |
| THEORY | 1 | Named model family (seasonal OU, Euler-Maruyama); its assumptions (mean reversion, Gaussian noise on the modelled scale) are unchecked in the source |
| PARAMS | 1 | Each parameter has a meaning (reversion speeds, coupling, seasonal mean, noise); stability of the estimates is unreported |
| READ | 2 | Parameters read as domain quantities; the source: "it is easier to understand what is going on than a black box ML model" |
| BASE | 0 | Lower cost than XGBoost + CQR is claimed without numbers or intervals, and the strongest decision baseline (a cost-tuned policy) is absent |
| COST | 0 | Data and code are private |
| UNC | 1 | Multiple trajectories, calibration unchecked |

Score: 6 / 14 (43 %). Verdict: unverified (claimed pass; BASE is 0 for want of located numbers). Red flags: none
found; the source is too short to check splits or tuning. Open checks: C2 with a confidence interval, the cost-tuned
base-stock arm (BASE), parameter intervals (PARAMS), residual diagnostics (THEORY), coverage of the trajectories
(UNC).

For contrast, A on the same rubric would score 0 on PARAMS (hundreds of trees) and 0 on READ (the source reports no
explanations; post-hoc ones would raise it to 1); its conformal step aims at UNC, though exchangeability fails on
seasonal series.

### Verified pass (independent judge, 2026-12-17)

An independent judge scored the case as committed in `3a7bb22`, before the arms added after the results (next
sections); the base-stock evidence below refers to the 30-pair grid tuned once. The three scorecards, verbatim:

**Problem:** daily replenishment of 50 UCI Online Retail II SKUs with real demand. Supply and inventory are simulated: lead time 3 days, random yield, h=1, b=19, K=0, so the critical fractile is 0.95. The test period is 2011-06-01 to 2011-12-09 (161 days), refit monthly.
**Optimised:** B is fitted by Gaussian likelihood. A is fitted by pinball loss averaged over 19 to 23 levels. Base-stock is tuned on simulated training-period cost.
**Judged:** total cost J over the test days, summed over SKUs, with 90 % paired block-bootstrap intervals.

#### Scorecard: B, seasonal OU SDE + Bellman (pass: verified, claimed row beside it)

| Code | Claimed | Verified | Evidence (verified) |
|---|---|---|---|
| GOAL | 1 | 1 | The loss is likelihood, and the design choices use mean pinball over the 19 levels of the C1 statistic (`arms.py:b_cv_job`); both are proxies. Evaluated on J. |
| THEORY | 1 | 1 | Benth form, exact VAR(1) with Lyapunov inversion, Euler-Maruyama; parameter recovery is tested on simulated data only (`test_sde.py`). On the real data the Gaussian-on-log1p assumption fails (PIT of 4-day sums, top decile 3.9 % against 10 %). The smaller eigenvalue is 0.15 (half-life 0.37 days), so the OU dynamics add almost nothing beyond a seasonal model. |
| PARAMS | 1 | 1 | About 23 per SKU (8 seasonal and 4 for A per component, 3 for Q) on 440 days, each with units. Estimates are not stable: the eigenvalue interval lies inside (0,1) for 32/50 SKUs (C3b, `metrics.json` `base.claims.C3b`), and the smaller eigenvalue's interval reaches 0 for 18 SKUs. |
| READ | 2 | 1 | Half-lives and amplitudes are readable, and the seasonal amplitude is solid (C3a 44/50). The dynamics parameters are weakly identified, so half of the mechanism cannot be read reliably. |
| BASE | 0 | 0 | B loses to A, to base-stock and to seasonal naive. J(A)-J(B) = -4.98 M [-7.65, -3.01]; gm ratio 1.864 [1.647, 2.179]; all 20 seeds negative; every variant also contradicts C2. |
| COST | 0 | 2 | Public data with sha256, `uv.lock`, one command. `run --part base` took 35 min on an 8-thread CPU; the seed-3 rerun was bit for bit. The full run took 2 h 43 min. |
| UNC | 1 | 1 | Per-step coverage is near nominal (0.805 and 0.897). The check exposed a miscalibrated lead-time sum (top decile 3.9 %, bottom 12.8 %), and that sum is what the decision uses. |

Score: claimed 6 / 14 (43 %), verified 7 / 14 (50 %). Verdict: claimed "unverified"; verified **simplification** (BASE gate). Flags: none for proxy-optimised (GOAL is 1).
Open checks: B with a hurdle or zero-inflated demand component; a bias-corrected mean on the log scale; a laptop timing.

#### Scorecard: A, XGBoost + CQR + shared Bellman (pass: verified)

The claimed row exists only partly in the write-up: PARAMS 0, READ 0, and UNC "aimed at". The other four criteria were not scored.

| Code | Claimed | Verified | Evidence (verified) |
|---|---|---|---|
| GOAL | not scored | 1 | Mean pinball over many levels (generic scoring rule), then a separate decision; evaluated on J. |
| THEORY | not scored | 1 | CQR Theorem 2, rearrangement, SAA. Exchangeability fails on seasonal data; ablation 4 shows cost is insensitive (no CQR +0.07 M [-0.11, +0.33]). |
| PARAMS | 0 | 0 | Depth 4, 220 rounds, 23 levels, about 5,060 trees, only min_child_weight 141 as the brake. The write-up never counts leaves or degrees of freedom. |
| READ | 0 | 0 | No explanation produced. |
| BASE | not scored | 1 | Within noise of the cost-tuned base-stock (+0.36 M [-0.16, +0.76]) and of seasonal naive (+0.37 M [-0.10, +1.27]). Beats B beyond noise. |
| COST | not scored | 2 | Same command; 24 min of the 35 min base run is XGBoost tuning. |
| UNC | not scored | 2 | Coverage 0.781 and 0.888 on held-out data; CRPS and ES reported against B; ACI ablation. Top-decile PIT 8.5 %. The bottom decile is 17.2 %, so the sums are slightly under-dispersed. |

Score: 7 / 14 (50 %). Verdict: **partly elegant**. Flags: none.
Open checks: count leaves or effective degrees of freedom; run a time-series conformal variant as the main arm.

#### Scorecard: cost-tuned base-stock, S = a + c·m̂ (pass: verified)

The write-up has no claimed row for it; the source is silent.

| Code | Verified | Evidence |
|---|---|---|
| GOAL | 2 | (a,c) are chosen by simulated training-period cost J, the judged metric (`baselines.py:tune_base_stock`). |
| THEORY | 1 | Base-stock optimality (Arrow-Harris-Marschak, Veinott) assumes i.i.d. demand and K=0. The 4-day variance ratio of 1.21 shows weak dependence. Optimality under random yield and K>0 is unchecked. |
| PARAMS | 1 | 2 per SKU with meaning, from a 30-pair grid. The grid hits an edge: a at the upper edge for 25 SKUs, c at the lower edge for 12 (`base.base_stock_seed0`). Stability is unreported. |
| READ | 2 | Safety stock and a slope on the seasonal-naive mean. |
| BASE | 1 | Cheapest arm at 5.83 M, but within noise of A (gm ratio 0.948 [0.923, 1.001]). It beats B beyond noise and beats seasonal naive on the sum (+0.72 M [+0.25, +1.43]); that gm interval [0.871, 1.030] includes 1. |
| COST | 2 | Seconds of compute inside the same one-command run. |
| UNC | 0 | A point order-up-to level; the problem has demand and supply uncertainty to report. |

Score: 9 / 14 (64 %). Verdict: **elegant**. Flags: none.
Open checks: widen the (a,c) grid; refit monthly like A and B; run a second test period.

## Results

Targets and tolerances, fixed before any run. The source gives directions without magnitudes, so the tolerances are
directional, with 90 % paired moving-block bootstrap intervals (blocks of 20 trading days and SKUs resampled within
each supply seed, seeds pooled).

- **C1 statistic**: mean pinball loss over SKUs, origins, horizons 1 to $H$ and the original 19 levels (0.05 to
  0.95), each SKU's loss divided by its training mean daily demand.
- **C2 statistic**: $\sum_{\text{SKU}} \big[J(A) - J(B)\big]$ in units of $h$, base setting, with the geometric-mean
  cost ratio beside it.
- **C3**: (a) seasonality estimable: the 90 % interval of the amplitude of demand's first annual harmonic excludes 0;
  (b) dynamics estimable: the bias-corrected 90 % interval of each eigenvalue of $A$ (modulus for a complex pair) lies
  inside $(0, 1)$, so each half-life is bounded on both sides. Each part matches when it holds for at least 80 % of
  SKUs; an SKU whose $A$ has no real logarithm counts as a miss for (b).
- **Key claim**: C2. An interval containing 0 leaves it not established; an interval below 0 contradicts it.

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1 | scaled mean pinball loss, test period | A lower than B | loss(A) 0.2960, loss(B) 0.3168; loss(B) minus loss(A) 0.0208, 90 % interval [0.0148, 0.0278] | interval of loss(B) minus loss(A) above 0 | yes |
| C2 | total cost $J$, base setting | B lower than A | $J$(A) 6.19 M, $J$(B) 11.17 M; $J$(A) minus $J$(B) -4.98 M, 90 % interval [-7.65 M, -3.01 M]; geometric-mean ratio $J$(B)/$J$(A) 1.86 [1.65, 2.18] | interval of $J$(A) minus $J$(B) above 0 | no: contradicted (interval below 0) |
| C3a | amplitude of demand's first annual harmonic | estimable and readable | interval excludes 0 for 88 % of SKUs (44 of 50) | interval excludes 0 for at least 80 % of SKUs | yes |
| C3b | eigenvalues of $A$ (half-lives) | estimable and readable | interval inside $(0, 1)$ for 64 % of SKUs (32 of 50) | interval inside $(0, 1)$ for at least 80 % of SKUs | no |

Source of every number in this table: `results/metrics.json`, key `base.claims`, written by
`uv run python -m inventory_sde_vs_xgboost_cqr.run --part base`; C3 per SKU in `results/c3_per_sku.csv`. $J$ is in
units of $h$, summed over the 50 SKUs and the 161 scored test days and averaged over the 20 supply seeds; M stands for
millions.

**Verdict: not-reproduced.** The key claim C2 is contradicted: the interval lies below 0, and all 20 supply seeds
give a negative difference (from -5.14 M to -4.59 M; `results/metrics.json`, key `ablations.0`). C1 and C3a match;
C3b falls short of its 80 % threshold. The end-to-end reading needs the base-stock arm to beat both A and B beyond
noise: it beats B beyond noise and A within noise. The structure reading needs an advantage of B to survive the
ablations; B has none to keep.

### Base comparison

Base setting ($h = 1$, $b = 19$, $K = 0$), 20 supply seeds, $S = 1000$ scenarios. Forecast metrics are averaged over
SKUs, origins and horizons 1 to $H$, each SKU scaled by its training mean daily demand; lower is better except
coverage. Source: `results/metrics.json`, key `base.arms` (the same numbers in `results/base_arms.csv`); $J$ per SKU in
`results/base_cost_per_sku.csv`; coverage per horizon in `results/coverage_by_horizon.csv`; the figure
`results/base_summary.png` shows the cost ratios, the smaller eigenvalue of $\hat A$ per SKU and the PIT histograms.

| Arm | $J$ (sum over SKUs) | gm ratio to seasonal naive | C1 loss | pinball at $\tau^*$, per step | pinball at $\tau^*$, $(L+1)$-day sum | CRPS | energy score | coverage 80 % | coverage 90 % |
|---|---|---|---|---|---|---|---|---|---|
| seasonal naive | 6.56 M | 1.000 |  |  |  |  |  |  |  |
| base-stock | 5.83 M | 0.933 |  |  |  |  |  |  |  |
| quantile at $\tau^*$ | 6.10 M | 0.968 |  |  |  |  |  |  |  |
| A | 6.19 M | 0.983 | 0.2960 | 0.260 | 0.551 | 0.569 | 2.927 | 0.781 | 0.888 |
| B | 11.17 M | 1.833 | 0.3168 | 0.342 | 0.922 | 0.613 | 3.358 | 0.805 | 0.897 |
| A+Y | 6.17 M | 0.980 |  |  |  |  |  |  |  |

Paired differences, source `results/metrics.json`, key `base.pairs`; a positive difference means the second arm is
cheaper, and the ratio is the geometric mean over SKUs of $J$(second) / $J$(first).

| Difference | Sum over SKUs, 90 % interval | gm ratio, 90 % interval |
|---|---|---|
| $J$(A) - $J$(base-stock) | +0.36 M [-0.16, +0.76] | 0.948 [0.923, 1.001] |
| $J$(B) - $J$(base-stock) | +5.34 M [+3.52, +7.69] | 0.509 [0.442, 0.581] |
| $J$(A) - $J$(A+Y) | +0.02 M [-0.00, +0.04] | 0.997 [0.994, 0.999] |
| $J$(A+Y) - $J$(B) | -5.00 M [-7.67, -3.04] | 1.870 [1.651, 2.189] |
| $J$(A) - $J$(quantile at $\tau^*$) | +0.09 M [-0.22, +0.27] | 0.984 [0.962, 1.024] |
| $J$(B) - $J$(quantile at $\tau^*$) | +5.07 M [+3.06, +7.59] | 0.528 [0.452, 0.607] |
| $J$(seasonal naive) - $J$(A) | +0.37 M [-0.10, +1.27] | 0.983 [0.890, 1.090] |
| $J$(seasonal naive) - $J$(B) | -4.61 M [-7.19, -2.41] | 1.833 [1.538, 2.253] |
| $J$(seasonal naive) - $J$(base-stock) | +0.72 M [+0.25, +1.43] | 0.933 [0.871, 1.030] |

Why B costs more (same sources): B's per-step central intervals cover 0.805 and 0.897 of outcomes, close to 0.8 and
0.9, and its C1 loss is 7 % above A's; its pinball loss at $\tau^*$ of the $(L+1)$-day sum is 0.922 against 0.551
(67 % above), and only 3.9 % of realised 4-day sums fall in the top decile of B's scenario sums, where 10 % are
expected (A: 8.5 %; `base.arms.<arm>.pit_cum_hist`). B's upper quantiles of lead-time demand are too high, so its
target positions are too high. Likely cause, supported by these diagnostics only: $\log(1+d)$ has a point mass at 0
(zero-demand days) and bulk orders far above the median; a Gaussian on that scale gets a large variance, and its
exponential fattens the right tail of the sums. The supply side plays no part: A with B's yield model (A+Y) costs the
same as A.

### C3: estimability and readability

B's design chosen by the cross-validation that tunes A: one annual harmonic with weekday effects (CV loss 0.3041,
against 0.3083 to 0.3140 for the five other choices; `results/metrics.json`, key `tuning.B`). Training fit on seed 0,
200 parametric-bootstrap replicates per SKU (`results/c3_per_sku.csv`):

- Amplitude of demand's first annual harmonic: median 0.47 log units (range 0.10 to 1.43); its 90 % interval excludes
  0 for 44 SKUs.
- Eigenvalues of $\hat A$: the larger has median 0.33 (half-life 0.63 trading days), with every bias-corrected interval
  inside $(0, 1)$; the smaller has median 0.15 (half-life 0.37 trading days), and its interval reaches 0 or below for
  18 SKUs. One SKU has an eigenvalue of $\hat A$ on $(-\infty, 0]$ at the first refit (no real logarithm; one or two
  SKUs at later refits, `base.b_fits_seed0`); $\Sigma\Sigma^\top$ was positive definite wherever $\Theta$ existed
  (seed 0, every refit).
- So the seasonal level is estimable and readable for most SKUs, while the day-to-day dynamics are fast enough that B
  behaves as a seasonal model with nearly independent daily noise, as the screen anticipated.

### Ablations

Each arm runs on the 20 seeds with the base setting. "Own" is the pipeline the arm modifies; "A side minus B side" is
$J$(A arm) - $J$(B arm) with the modified arm in place of its pipeline. Energy score difference: arm minus own
(negative is better). Source: `results/metrics.json`, key `ablations.<#>.arms.<arm>` (also
`results/ablation<#>.csv`).

| # | Arm | $J$ | $J$(own) - $J$(arm) | A side minus B side | gm $J$(arm) / $J$(own) | energy score, arm minus own |
|---|---|---|---|---|---|---|
| 1 | A copula | 6.19 M | -0.00 M [-0.07, +0.10] | -4.98 M [-7.63, -3.07] | 1.016 [1.006, 1.029] | -0.005 [-0.010, +0.001] |
| 1 | A Schaake | 6.17 M | +0.02 M [-0.11, +0.17] | -5.00 M [-7.62, -3.08] | 1.021 [1.002, 1.043] | -0.001 [-0.009, +0.006] |
| 1 | B shuffled | 10.72 M | +0.45 M [+0.28, +0.68] | -4.53 M [-7.10, -2.63] | 0.961 [0.947, 0.974] | +0.053 [+0.023, +0.091] |
| 1 | A path decision | 6.24 M | -0.05 M [-0.09, -0.01] | -4.93 M [-7.59, -2.97] | 1.008 [1.003, 1.014] | 0 |
| 1 | B path decision | 12.41 M | -1.24 M [-2.00, -0.77] | -6.22 M [-9.49, -3.90] | 1.091 [1.073, 1.113] | 0 |
| 3 | A 9 levels | 6.74 M | -0.55 M [-1.26, -0.04] | -4.43 M [-7.26, -2.05] | 0.969 [0.891, 1.043] | +0.023 [-0.002, +0.058] |
| 3 | A 99 levels | 6.19 M | +0.00 M [-0.03, +0.03] | -4.98 M [-7.66, -3.00] | 0.995 [0.990, 0.999] | -0.004 [-0.008, +0.000] |
| 3 | A clamped tail | 6.19 M | +0.00 M [-0.13, +0.10] | -4.98 M [-7.72, -2.93] | 0.975 [0.958, 0.991] | -0.000 [-0.004, +0.006] |
| 3 | A no rearrangement | 6.19 M | -0.00 M [-0.00, +0.00] | -4.98 M [-7.65, -3.01] | 1.000 [1.000, 1.000] | -0.000 [-0.000, +0.000] |
| 4 | A no CQR | 6.12 M | +0.07 M [-0.11, +0.33] | -5.05 M [-7.70, -3.17] | 1.019 [0.995, 1.053] | +0.021 [+0.008, +0.036] |
| 4 | A two-sided CQR | 6.12 M | +0.07 M [-0.11, +0.33] | -5.05 M [-7.70, -3.17] | 1.019 [0.996, 1.053] | +0.021 [+0.008, +0.036] |
| 4 | A ACI | 6.16 M | +0.03 M [-0.05, +0.10] | -5.01 M [-7.66, -3.02] | 0.991 [0.973, 1.010] | -0.003 [-0.010, +0.005] |
| 5 | B diagonal | 11.15 M | +0.02 M [-0.03, +0.07] | -4.96 M [-7.67, -2.99] | 0.998 [0.995, 1.001] | -0.001 [-0.002, +0.001] |
| 5 | B3 | 11.00 M | +0.17 M [-0.59, +0.70] | -4.81 M [-7.67, -2.75] | 0.951 [0.915, 0.989] | -0.032 [-0.071, +0.024] |
| 6 | B with $h = 1$ | 1.7e38 | diverges | diverges | | |
| 6 | B exact transition | 10.51 M | +0.66 M [+0.37, +1.07] | -4.32 M [-6.63, -2.59] | 0.944 [0.936, 0.954] | -0.054 [-0.069, -0.039] |
| 6 | A scaled | 10.90 M | -4.71 M [-5.99, -3.19] | -0.27 M [-2.61, +1.36] | 1.980 [1.742, 2.254] | +0.817 [+0.630, +0.974] |
| 7 | A, $S = 100$ | 6.29 M | -0.10 M [-0.21, +0.06] | -4.88 M [-7.58, -2.95] | 1.029 [1.011, 1.047] | +0.002 [-0.003, +0.007] |
| 7 | A, $S = 10000$ | 6.16 M | +0.03 M [-0.01, +0.06] | -5.01 M [-7.69, -3.04] | 0.995 [0.990, 0.999] | +0.000 [-0.001, +0.001] |
| 7 | B, $S = 100$ | 12.55 M | -1.38 M [-2.14, -0.87] | -6.36 M [-9.69, -4.11] | 1.111 [1.093, 1.137] | +0.005 [-0.004, +0.013] |
| 7 | B, $S = 10000$ | 10.98 M | +0.19 M [+0.09, +0.36] | -4.79 M [-7.34, -2.89] | 0.986 [0.981, 0.991] | -0.000 [-0.003, +0.003] |

Reading, one line per explanation (same sources):

- **0, noise**: the C2 interval excludes 0 and every seed agrees (above); the effect is real and favours A.
- **1, path dependence**: a copula or the Schaake shuffle moves A's cost within noise, as the 4-day variance ratio of
  1.21 suggested. Shuffling B's steps lowers B's cost by 0.45 M: B's serial correlation widens its lead-time sums
  further. Ordering up to the $\tau^*$ quantile of the scenario sums costs more than the recursion for both pipelines.
- **2, loss at the wrong level**: pinball at $\tau^*$ per step is 0.260 for A and 0.342 for B (difference 0.081
  [0.054, 0.108]); for the $(L+1)$-day sum 0.551 and 0.922 (difference 0.372 [0.265, 0.491]); `ablations.2`. The
  quantile-at-$\tau^*$ arm costs as much as A (+0.09 M [-0.22, +0.27]) and 5.07 M less than B. The cost follows the
  loss at the critical fractile of cumulative demand.
- **3, grid and tails**: with the top level at 0.9 ($\tau^* = 0.95$ outside the grid) the sum of costs rises by
  0.55 M; 99 levels, the clamped tail and rearrangement change nothing beyond noise.
- **4, calibration**: without CQR, with two-sided CQR or with ACI the cost moves within noise; CQR improves the energy
  score (by 0.021) and the 80 % coverage (0.760 without it, 0.781 with it; `ablations.4.arms.<arm>.cov80`).
- **5, supply coupling**: A+Y, B with diagonal $\Theta$ and $\Sigma$, and B3 (inventory in the SDE) all stay within
  noise of their pipeline.
- **6, the SDE scheme**: with $h = 1$, 34 of 50 SKUs have a one-day transition with an eigenvalue of modulus at least 1
  in some refit or seed, and the paths explode; on the 16 other SKUs B with $h = 1$ costs 46 times B (gm, interval
  [13, 172]; `ablations.6.arms.B h=1`). The exact transition lowers B's cost by 0.66 M (likely through the variance
  inflation of $h_{\mathrm{EM}}$, at most 5.3 %, at $b = 19$) and leaves it 4.32 M above A. Scaling A's deviations by
  the $h = 1$ inflation factor raises A's cost to B's level (-0.27 M [-2.61, +1.36]): excess spread alone reproduces
  B's cost.
- **7, SAA noise**: $S = 100$ costs B 1.38 M more than $S = 1000$; $S = 10000$ saves B 0.19 M and A 0.03 M. The A-B
  gap of about 5 M is far larger.

### Variants

All arms on the 20 seeds per setting; the oracle is Wagner-Whitin with backorders on realised demand. Source:
`results/metrics.json`, key `variants.settings.<setting>` (also `results/variants.csv`).

| Setting | $J$(A) | $J$(B) | $J$(A) - $J$(B), 90 % interval | gm $J$(B)/$J$(A), 90 % interval | gm ratio to seasonal naive: base-stock / quantile at $\tau^*$ / A / B | $J$(A) - $J$(base-stock) | oracle |
|---|---|---|---|---|---|---|---|
| $b = 4$ ($\tau^* = 0.8$) | 2.81 M | 4.05 M | -1.24 M [-1.89, -0.78] | 1.46 [1.32, 1.65] | 1.004 / 0.998 / 1.001 / 1.462 | -0.03 M [-0.14, +0.04] | n/a |
| $b = 99$ ($\tau^* = 0.99$) | 10.93 M | 31.72 M | -20.79 M [-31.78, -13.11] | 2.91 [2.57, 3.54] | 0.577 / 0.682 / 0.628 / 1.826 | -0.25 M [-4.51, +1.71] | n/a |
| $K = 10$ | 6.23 M | 11.20 M | -4.97 M [-7.62, -2.99] | 1.85 [1.64, 2.16] | 0.935 / 0.972 / 0.982 / 1.819 | +0.35 M [-0.17, +0.76] | 0.28 M |
| $K = 50$ | 6.30 M | 11.25 M | -4.95 M [-7.59, -3.00] | 1.83 [1.62, 2.13] | 0.944 / 0.988 / 0.957 / 1.753 | +0.21 M [-0.30, +0.61] | 0.46 M |
| constant yield 1 | 6.05 M | 11.08 M | -5.02 M [-7.70, -3.08] | 1.89 [1.67, 2.20] | 0.943 / 0.987 / 1.004 / 1.894 | +0.36 M [-0.13, +0.69] | n/a |

C2 is contradicted in every variant. B's gap grows with the critical fractile (1.46 at $\tau^* = 0.8$, 2.91 at
$\tau^* = 0.99$), as an upper-tail error predicts. With a constant yield, where B models demand only, the gap is the
same, so it comes from the demand model. $K = 10$ and $K = 50$ add little at these volumes ($J$(A) 6.23 M and
6.30 M against 6.19 M at $K = 0$), and the perfect-foresight floor is 0.28 M and 0.46 M. Base-stock stays level with A
in every setting.

## Arms added after the results (Axel's request, 2026-12-17)

Three arms added at Axel's request after the results above were committed (`3a7bb22`) and scored by the independent
judge. The targets, the tolerances, the verdict and the claimed scorecard stay as they were, and
`results/metrics.json` is unchanged. Base setting, the 20 supply seeds, $S = 1000$, and the common random numbers and
bootstrap draws of the base comparison. Command: `uv run python -m inventory_sde_vs_xgboost_cqr.run --part added`
(under the machine-wide CPU lock; 606 s once the lock was free), which reuses the cached base arms and writes
`results/added.json` (every number below, key `arms.<arm>`) and `results/added_arms.csv`.

- **Base-stock, wide grid**: the cost-tuned base-stock arm with $a \in \{-1, -0.75, \dots, 7\}$ times the training
  mean $(L+1)$-day demand and $c \in \{-8, -7.875, \dots, 4\}$, 3,201 pairs (the original: 30). A negative $c$ lowers
  the level after weeks of high demand. Two arms: tuned once on the training period, as the original, and refit at
  each of the 7 month origins on the simulated cost of all days before it, like A and B. The expected yield stays
  the training mean. A first run with $c \ge -4$ left two SKUs on that edge, so the grid was widened to $-8$ and the
  part rerun; in the run reported here no pick lies on an edge of the grid: 0 of 1,000 picks (20 seeds, 50 SKUs) for
  the arm tuned once and 0 of 7,000 for the monthly arm (`edge_picks`). Picks: $a$ median 2.0 (5th to 95th
  percentile 0.5 to 4.0), $c$ median 0.625 (-1.51 to 2.25); $c < 0$ in 257 of 1,000 and 1,494 of 7,000 picks.
- **B-hurdle**: an SDE for zero-inflated demand, in answer to the judge's open check. Per SKU, a sale happens on day
  $t$ when $m_1(t) + Y_{1,t} > 0$ (a probit link on a latent OU propensity with unit stationary variance), and the
  quantity sold is $\exp\big(m_2(t) + Y_{2,t}\big)$, a log-normal size driven by its own OU; the logit of the yield is a
  third OU. $m_1, m_2, m_3$ use B's seasonal design (one annual harmonic and weekday effects); transitions are exact,
  $Y_{t+k} \mid Y_t \sim N\big(\phi^k Y_t,\ v(1 - \phi^{2k})\big)$ with $\phi = e^{-\theta} \in [0.001, 0.99]$; the
  components are uncoupled, since B's coupling made no difference (ablation 5). Estimation on the history before each
  month origin, so the first fit uses the training period alone: $m_1$ by probit maximum likelihood, $\phi_1$ by the
  pairwise likelihood of consecutive sale indicators, $m_2$ by least squares on sale days, $(\phi_2, v_2)$ by Gaussian
  maximum likelihood over consecutive sale days with their gaps, the yield as B's VAR(1) in one dimension. $Y_1$ at
  the origin comes from a fully adapted particle filter on the sale history, one particle per scenario. Same decision
  step, seeds and statistics as B; C1 uses its exact daily law (a point mass at 0 and a log-normal size).
  Implementation: `hurdle.py`; tests below.

Cost, paired differences with 90 % intervals; a positive difference means the added arm is cheaper, and the ratio is
the geometric mean over SKUs of $J$(arm) / $J$(reference).

| Arm | $J$ | gm ratio to seasonal naive | $J$(A) - $J$(arm) | $J$(B) - $J$(arm) | $J$(base-stock) - $J$(arm) |
|---|---|---|---|---|---|
| base-stock, wide grid | 6.00 M | 0.975 | +0.19 M [-0.33, +0.67]; gm 0.991 [0.958, 1.045] | +5.17 M [+3.39, +7.50]; gm 0.532 [0.462, 0.604] | -0.17 M [-0.33, +0.05]; gm 1.045 [1.015, 1.071] |
| base-stock, wide grid, monthly | 5.96 M | 0.946 | +0.23 M [-0.26, +0.61]; gm 0.962 [0.930, 1.012] | +5.21 M [+3.40, +7.55]; gm 0.516 [0.449, 0.593] | -0.12 M [-0.27, +0.04]; gm 1.014 [0.985, 1.039] |
| B-hurdle | 7.13 M | 1.200 | -0.94 M [-1.49, -0.36]; gm 1.220 [1.136, 1.336] | +4.04 M [+2.30, +6.53]; gm 0.655 [0.584, 0.721] | -1.30 M [-1.77, -0.62]; gm 1.286 [1.176, 1.404] |

B-hurdle against B with the exact transition (ablation 6): +3.38 M [+1.86, +5.51] in favour of B-hurdle
(`arms.B-hurdle.J(B exact) - J(arm)`).

Forecasts of B-hurdle beside A and B (base table above for A and B; PIT top decile: share of realised 4-day sums in
the top decile of the scenario sums, 0.10 expected):

| Arm | C1 loss | pinball at $\tau^*$, per step | pinball at $\tau^*$, $(L+1)$-day sum | CRPS | energy score | coverage 80 % | coverage 90 % | PIT top decile |
|---|---|---|---|---|---|---|---|---|
| A | 0.2960 | 0.260 | 0.551 | 0.569 | 2.927 | 0.781 | 0.888 | 0.085 |
| B | 0.3168 | 0.342 | 0.922 | 0.613 | 3.358 | 0.805 | 0.897 | 0.039 |
| B-hurdle | 0.3061 | 0.279 | 0.635 | 0.588 | 3.059 | 0.853 | 0.931 | 0.051 |

Paired forecast differences, B-hurdle minus A and minus B: C1 loss +0.0101 [+0.0056, +0.0148] and -0.0108
[-0.0151, -0.0072]; pinball at $\tau^*$ of the $(L+1)$-day sum +0.085 [+0.045, +0.127] and -0.287 [-0.395, -0.192]
(`arms.B-hurdle.c1: arm minus A` and so on). Training fit of seed 0 (`arms.B-hurdle.training_fit_seed0`): $\phi_1$
median 0.28 (10th to 90th percentile 0.001 to 0.87; 6 SKUs at the lower bound, 2 at the upper), half-life 0.54
trading days; $\phi_2$ median 0.06 (9 SKUs at the lower bound); $v_2$ median 1.41 (1.08 to 2.19).

Reading (same sources):

- **The log scale caused most of B's loss.** Modelling the zeros apart cuts B's cost by 4.04 M, 81 % of B's gap to A,
  and its pinball loss at $\tau^*$ of the lead-time sum from 0.922 to 0.635.
- **C2's direction holds for the fairer SDE.** A stays cheaper than B-hurdle beyond noise (0.94 M [0.36, 1.49]), and
  base-stock by 1.30 M. B-hurdle's lead-time sums still lean high (5.1 % of outcomes in the top decile, 15.8 % in the
  bottom; `pit_cum_hist`), and its per-step intervals over-cover (0.853 and 0.931): a log-normal size with variance
  1.41 on the log scale still has a heavy upper tail.
- **The OU dynamics stay weak.** Sizes carry almost no persistence (median $\phi_2$ 0.06); the sale propensity has a
  median half-life of half a trading day and is persistent for a minority of SKUs (90th percentile of $\phi_1$ 0.87).
- **The base-stock result does not hinge on its grid.** With 107 times as many pairs and no pick on an edge, the arm
  tuned once costs 0.17 M more than the 30-pair arm (geometric mean 4.5 % more per SKU, interval above 1); refit
  monthly, it costs 0.12 M more, within noise. Both stay level with A within noise and 5.2 M below B. The bounded
  grid acted as a regulariser; the judge's concern that the edge hits understate base-stock does not show on the test
  period.

## Reproduction

Status: not-reproduced (2026-12-17). The plan below ran as written apart from the choices listed under "Limits and
open checks". Code in `src/inventory_sde_vs_xgboost_cqr/`: `fetch`, `data` (cleaning and selection), `supply` (yield
regime), `env` (transition and cost), `decision` (the shared recursion), `sde` (pipeline B), `features`,
`quantiles` and `pipeline_a` (pipeline A, CQR, ACI), `baselines` (seasonal naive, base-stock, oracle), `arms` (every
arm as a policy, one job per arm and seed), `stats` (bootstrap) and `run`.

### Commands run

Hardware and software: AMD Ryzen 7 7700 (8 cores, 8 logical processors), 31 GB of RAM visible to Windows,
Windows 11 Pro 10.0.26200, CPU only; Python 3.12.4, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, xgboost 3.4.1 (all pinned
in `uv.lock`; `results/metrics.json`, key `environment`).

| Command (from this folder) | Wall time | Result |
|---|---|---|
| `uv sync` | 1.8 s (warm uv cache) | environment from `uv.lock` |
| `uv run python -m inventory_sde_vs_xgboost_cqr.fetch` | 5.8 s | 45,622,418 bytes, sha256 `572e3627...e67bfb`, equal to the front matter |
| `uv run pytest` | 5.2 s | 9 passed |
| `uv run python -m inventory_sde_vs_xgboost_cqr.run` | 2 h 43 min (9,775 s) | every part; `results/` |
| `uv run python -m inventory_sde_vs_xgboost_cqr.run --part added` (2026-12-17, under the CPU lock) | 606 s once the lock was free (56 min in all, waiting included) | `results/added.json`, `results/added_arms.csv` |
| `uv run pytest` (2026-12-17, with the added tests) | 24 s (16.8 s inside pytest) | 14 passed |

Per part (`results/metrics.json`, key `timing_s`): base 2,106 s (35 min), ablation1 587 s, ablation3 1,788 s,
ablation4 378 s, ablation5 267 s, ablation6 491 s, ablation7 2,547 s, variants 1,567 s. Inside the base part: reading
the xlsx 42 s, B's design CV 7 s, XGBoost tuning of A and of the quantile-at-$\tau^*$ arm 1,456 s, the monthly fits
274 s, the six arms on 20 seeds 362 s, the C3 bootstrap 3 s. `--part base` runs the base comparison alone and
`--part ablation3` (and so on) one ablation; expensive steps are cached in `data/`, so a part reuses the tuning and
fits of earlier parts. Rerunning the A, B and base-stock jobs of seed 3 reproduced their daily costs bit for bit. From
a fresh copy of this folder (no `data/`, no `.venv`), `uv sync`, `fetch`, `pytest` and
`run --smoke --part base` (2 trials, 2 seeds, a code check into `data/smoke/`) ran end to end in 2 min 12 s for the
last step.

### Data

- Download the zip (45,622,418 bytes, sha256 above, checked on 2026-12-16 and again from a fresh copy on 2026-12-17)
  and read both sheets of `online_retail_II.xlsx`. The rows dated 2010-12-01 to 2010-12-09 appear in both (22,523
  identical rows): keep them once.
- Key on StockCode stripped and upper-cased (173 lower-case codes duplicate upper-case ones, such as 72349b and
  72349B).
- Remove each cancellation (invoice starting with `C`) together with the earlier line it cancels (same StockCode,
  customer and quantity); drop adjustments (`A`), non-positive quantities and prices, and non-product codes (POST,
  DOT, C2, C3, M, D, S, B, BANK CHARGES, ADJUST, ADJUST2, AMAZONFEE, CRUK, TEST*, gift vouchers). Log every drop with
  counts.
- Daily demand per SKU on trading days, the dates with any sale (Saturdays and holidays are closed, apart from one
  Saturday, 2009-12-05); a trading day without a sale of the SKU is zero demand.
- SKU selection on the training period only: SKUs with sales on at least half of the training trading days, then the
  50 largest by training volume.
- Cleaning log of the run (`results/metrics.json`, key `data.cleaning`): the 22,523 overlapping rows kept once;
  19,165 cancellation lines, of which 6,912 matched an earlier line (410,539 units) and left with it; 6 adjustment
  rows; 3,393 rows with a non-positive quantity (the unmatched cancellations among them); 2,628 rows with a
  non-positive price; 4,206 non-product rows; 1,008,538 rows and 4,717 SKUs kept. 604 trading days, 440 of them in
  training; 454 SKUs sell on at least half of the training days, and the 50 largest by training volume are listed
  under `data.skus` (training mean demand 37 to 182 units per trading day, `data.training_mean_demand`).
- Simulated supply as realised (seed means, key `data`): disrupted on 10.0 % of training days and 9.6 % of test days;
  mean yield 0.904 in training and 0.906 in test.

### Screen (run before any model, 2026-12-16)

Two screens of the data, a throwaway script and the independent review's in-memory run:

- 604 trading days; about 4,900 SKUs, of which about 450 sell on at least 300 trading days over the whole period.
  Counting over the whole period would let 3 of the 50 selected SKUs in on test-period sales, hence the training-only
  rule above.
- Among those frequent SKUs, the per-SKU median quantity on days with sales is 12 units (10th to 90th percentile
  across SKUs: 4 to 25); over all trading days it is 3.
- After weekday effects and two annual harmonics, $\log(1+d)$ has little day-to-day persistence: the median lag-1
  coefficient is 0.09 (implied $\theta \approx 2.4$ per trading day, half-life about 0.3 trading days); $\theta > 2$
  for 66 % of SKUs, and the coefficient is at most 0 for 8 %. Euler-Maruyama with a one-day step diverges for
  $\theta > 2$, hence the small step above. On this data B is close to a seasonal model with near-independent daily
  noise, and C3b may fail.
- The variance of the 4-day demand sum is 1.21 times the sum of the daily variances at the median SKU (1.95 at the
  90th percentile), so path dependence has less room here than in the illustration of ablation 1.
- Unit price falls with order size: the median within-SKU rank correlation between line quantity and price is -0.54.
- About 14,000 positive lines match a later cancellation (2.4 % of the units of the 50 SKUs).

### Protocol

- **Splits**: train from the start to 2011-05-31, test 2011-06-01 to 2011-12-09 (includes the pre-Christmas peak up
  to 9 December).
  Monthly refits on an expanding window, on the same calendar for every arm; the environment replays realised demand
  day by day.
- **Start and scoring**: every arm starts on 2011-06-01 with net inventory at the seasonal-naive level and an empty
  pipeline; $J$ counts from the $(L+1)$-th test day.
- **Forecast metrics** (test): the C1 statistic, pinball at $\tau^*$, CRPS from scenarios, coverage of the 80 % and
  90 % central intervals per horizon step, PIT of $(L+1)$-day cumulative demand, energy score of $H$-step paths.
- **Decision metrics**: the C2 statistic, $J$ per SKU, the ratio to seasonal naive; paired bootstrap intervals for
  every difference.

### Ablations: one per explanation of "better forecast, lower cost"

| # | Explanation | Arm |
|---|---|---|
| 0 | Noise on small data | the paired bootstrap of C2 itself; decides whether there is an effect to explain |
| 1 | Path dependence: independent per-step draws understate lead-time demand spread (for an AR(1) with $\phi = 0.8$, the four forecast errors from one origin sum to variance $18.9\sigma^2$, against $7.0\sigma^2$ when drawn independently; on this data the 4-day ratio is 1.21 at the median) | A with a Gaussian copula across steps, correlations from the cross-horizon correlation of A's calibration-window PIT values (Schaake shuffle as a sensitivity run); B with its steps shuffled across paths (independent draws from its own per-step marginals); a path-based decision step (order up to the $\tau^*$ quantile of the scenarios' $(L+1)$-day sums) for both |
| 2 | Loss at the wrong level: the cost depends on the $\tau^*$ quantile of cumulative demand; average pinball weights the middle | pinball at $\tau^*$ reported; the quantile-at-$\tau^*$ baseline |
| 3 | Grid and tails cut the tail the cost needs | 9, 23 and 99 levels; clamped versus exponential tail; rearrangement on and off |
| 4 | Conformal calibration: marginal and per step, exchangeability broken by seasonality | no CQR; two-sided CQR on the 80 % and 90 % intervals (their Theorem 1); adaptive conformal inference (Gibbs and Candes, arXiv:2106.00170) |
| 5 | Supply coupling and information: B models the supply state, A draws yields independently | A+Y (baseline table); B with $\Theta$ and $\Sigma$ diagonal (no coupling); B3 with inventory in the SDE |
| 6 | The SDE scheme: Euler-Maruyama inflates the OU's stationary variance by $1/(1 - \theta h/2)$ and diverges for $\theta h > 2$ | B with $h = 1$ (SKUs where it diverges reported), with $h_{\mathrm{EM}}$, and with the exact VAR(1) transition; A's scenario deviations from the median scaled by $(1 - \hat\theta h/2)^{-1/2}$ with B's $\hat\theta$ and $h = 1$ |
| 7 | Sample average approximation noise | $S \in \{100, 1000, 10000\}$ with common random numbers |

The end-to-end reading of the original is supported if the cost-tuned base-stock arm beats both A and B beyond noise;
the structure reading is supported if B keeps its advantage once A gets path dependence (ablation 1) and B's yield
model (A+Y).

### Tests (pytest, before the full run; 9 passed in 5.2 s)

- With i.i.d. demand, $K = 0$ and yield 1, the decision step orders up to the empirical $\tau^*$ quantile of the
  scenarios' $(L+1)$-day sums, within one grid step.
- The OU estimator recovers $\Theta$, $\Sigma$ and the Fourier coefficients from 440 simulated trading days within
  their bootstrap intervals and shows the small-sample bias of $\Theta$; the Lyapunov step returns the
  $\Sigma\Sigma^\top$ used to simulate. As run: over 30 simulated histories, the bias-corrected 90 % intervals of
  $\Theta$, the Fourier and the weekday coefficients hold the truth between 85 % and 95 % of the time (one history
  alone has correlated misses across the weekday terms), and over 400 histories the largest eigenvalue of $\hat A$
  sits below the truth by more than 3 standard errors.
- Euler-Maruyama's stationary variance for a scalar OU matches $\sigma^2/(\theta(2 - \theta h))$; the exact
  transition matches $\sigma^2/(2\theta)$.
- CQR reaches its nominal coverage on i.i.d. synthetic data (within a binomial interval).
- Inverse sampling reproduces the quantile grid it samples from.
- The transition function conserves units: on hand plus pipeline plus cumulative lost yield equals initial on hand
  plus cumulative orders minus cumulative demand served.
- Added: the Wagner-Whitin oracle with backorders equals a brute-force search over order days on 20 random 7-day
  cases.

Added after the results (2026-12-17), with the arms of the section "Arms added after the results" (14 passed in
16.8 s):

- The bivariate normal distribution function in B-hurdle's pairwise likelihood matches scipy's within 2e-6.
- B-hurdle's estimator recovers its parameters: over 40 simulated histories of 440 trading days (sale probability
  about 0.6, $\phi_1 = 0.6$, $\phi_2 = 0.7$, $v_2 = 0.5$, the seasonal design of B), the mean of every estimate lies
  within 3 Monte Carlo standard errors plus 0.02 of the truth (the largest gap: mean $\hat\phi_2$ 0.677).
- B-hurdle's particle filter gives calibrated one-step sale probabilities, and with $\phi_1 = 0.8$ they beat the
  seasonal probability by more than 0.05 nats per day in log score.
- B-hurdle's analytic daily quantiles match the quantiles of its simulated paths within 6 % (20,000 paths).
- Look-ahead guard: replacing demand and price from the forecast origin onwards leaves every quantity an arm reads at
  the origin unchanged: A's features, its calibrated quantile grid and the quantile-at-$\tau^*$ forecast (small
  XGBoost fits on a synthetic history), B's and B-hurdle's paths and quantiles, the seasonal-naive sums, the
  base-stock tuning and the environment's orders. Moved one day later, the origin reads the replaced day, and every
  check except the seasonal-naive sums (whose windows end earlier) then fails, so the test catches a one-day leak.

### Project and commands

A uv project in this folder (Python 3.12), package `inventory_sde_vs_xgboost_cqr`, dependencies numpy, pandas,
openpyxl, scipy, xgboost (3.4) and matplotlib (for `results/base_summary.png`); pytest for the tests.

```bash
uv sync
uv run python -m inventory_sde_vs_xgboost_cqr.fetch   # downloads data/, checks the sha256
uv run python -m inventory_sde_vs_xgboost_cqr.run     # all arms, writes results/ (--part base | ablation1 | ... | variants | added)
uv run pytest
```

### Compute budget

CPU only. The base comparison (A, B, the baselines, 50 SKUs, 20 supply seeds) is expected within about one hour on a
laptop; the full ablation grid a few hours. Measured: 35 min for the base comparison and 2 h 43 min for everything on
the desktop above (8 worker processes).

### Risks

- Lumpy wholesale demand: $\log(1 + d)$ handles zeros only roughly; SKUs below the selection rule are out of scope.
- The training window holds one full peak season (autumn 2010) plus December 2009, so the annual seasonality is
  weakly identified for both pipelines.
- Observed sales understate demand during stock-outs, which this data cannot reveal.
- The supply simulator shapes the result; the constant-yield sensitivity run shows by how much.
- Sorting after per-level conformal shifts keeps the top level's guarantee and can lower the others'; coverage is
  checked empirically.

## Lessons

From the reproduction (numbers from `results/metrics.json`, keys as in the Results section):

- The statistic that tracks a lead-time decision is the pinball loss at the critical fractile of cumulative demand.
  B's mean pinball loss is 7 % above A's, its pinball at $\tau^*$ of the $(L+1)$-day sum 67 % above, and its cost
  86 % above in geometric mean; the quantile-at-$\tau^*$ arm, trained on that one level, costs as much as A. Report the
  fractile loss of the lead-time sum beside any average loss, and expect a forecaster's ranking on it to carry over to
  cost (one-period cost equals $(b+h)$ times the pinball loss at the critical fractile).
- A Gaussian model on $\log(1+d)$ is risky for lumpy, zero-inflated demand: the zeros and bulk orders inflate the
  log-scale variance, and exponentiating it fattens the upper tail of multi-day sums. Per-step interval coverage
  stayed near nominal for B (0.805 and 0.897), so the check that exposes the problem is the PIT of the lead-time sum
  (3.9 % of outcomes in its top decile, 10 % expected). The error grows with the critical fractile: B costs 1.46 times
  A at $\tau^* = 0.8$ and 2.91 times at $\tau^* = 0.99$. Modelling the zero days apart (B-hurdle, added after the
  results) removed 81 % of B's extra cost over A.
- On daily retail demand with little persistence (smaller eigenvalue of $\hat A$: median 0.15, half-life 0.37 trading
  days), an OU reduces to a seasonal model with nearly independent noise. Its seasonal level stays estimable and
  readable (C3a, 88 % of SKUs), and its reversion speed is weakly identified (C3b, 64 %). The readable-parameters
  argument for an SDE holds for the seasonal part on such data and has little to say about the dynamics.
- A recursion that samples stage by stage keeps path dependence only inside each lead-time sum. With a 4-day variance
  ratio of 1.21, giving A a copula or the Schaake shuffle moved its cost within noise; path structure pays when demand
  is persistent.
- For a linear SDE, the exact Gaussian transition costs one matrix exponential and has no discretisation error.
  Euler-Maruyama with $h = 1$ diverged for most SKUs here (reversion faster than 2 per day), and moving B from the
  small step $h_{\mathrm{EM}}$ to the exact transition still saved 0.66 M.
- A two-parameter policy tuned on simulated training cost had the lowest cost of all arms (5.83 M), level with A
  within noise (+0.36 M [-0.16, +0.76]) and 5.34 M below B. Calibration choices (CQR, ACI), the quantile grid beyond
  23 levels and the scenario count beyond 1000 moved cost within noise; keeping the critical fractile inside the
  quantile grid mattered (0.55 M when the top level was 0.9). A grid 107 times larger with no pick on an edge left its
  test cost level or higher (`results/added.json`): a small grid of readable values regularises the tuning.
- Problem features that call for this check: zero-inflated or lumpy demand, a high critical fractile, a lead time of
  several periods, and a model fitted on a log scale.

## Limits and open checks

- Supply and inventory are simulated; only demand is real.
- The decision step works on a scalar inventory position; the exact state (transit orders and yield regime) is
  approximated, and lost sales would need it too.
- Decision-focused training through the Bellman step (Donti, Amos, Kolter, arXiv:1703.04529) is left for a later
  pass; the cost-tuned base-stock arm stands in for end-to-end optimisation.
- The source's data, code and SDE specification are private, so this reproduction tests the method as described on
  public data. The hurdle model added after the results closes most of B's gap to A and leaves C2 contradicted; a
  count model for the size (negative binomial) or a size distribution with a lighter upper tail stays open.
- One test period of 161 days; the 20 supply seeds share the real demand, so the evidence on demand rests on the
  bootstrap over SKUs and day blocks. A second, later test period stays open (the judge's main check).

### Choices made where the plan left room, and deviations

- **Tuning of A (compute)**: 30 random-search trials over `max_depth` 2 to 8, `learning_rate` 0.01 to 0.3 (log),
  `n_estimators` 50 to 400 and `min_child_weight` 1 to 200 (log); 3 time-ordered folds with validation origins
  2010-12-02 to 2011-01-27, 2011-01-28 to 2011-03-15 and 2011-03-16 to 2011-05-06; the fitting rows of each fold use
  every third origin. The final monthly fits use every origin. XGBoost grows one tree per level and round, so tuning on
  the 19 C1 levels grows exactly those levels' trees; the final model fits all 23. Chosen: depth 4, learning rate
  0.206, 220 rounds, minimum child weight 141 (CV loss 0.2893; the 30 trials span 0.2893 to 0.2985; key
  `tuning.A`). The quantile-at-$\tau^*$ arm is tuned the same way, once per $\tau^*$, on its pinball loss.
- **B's design choices** are picked by the mean CV loss over the 20 seeds.
- **Euler-Maruyama in closed form**: the sub-step recursion is linear and Gaussian, so each trading day is drawn from
  its exact one-day law $N(M^m y, h\sum_i M^i \Sigma\Sigma^\top M^{i\top})$, $M = I - \Theta h$, $m = 1/h$; this is
  the same distribution as stepping $m$ times, at one draw per day.
- **B's state** at origin $t$ is the observation of day $t - 1$; the yield $\rho_t$, observed on day $t$, enters
  from the next origin.
- **C1 for B** uses the exact Gaussian $h$-step marginals of the transition that generates its paths; A uses its
  calibrated grid. CRPS, PIT and the energy score come from the scenarios.
- **Cancellations**: one-to-one matching with the latest earlier line of the same SKU, customer (a missing customer
  counts as one customer) and quantity: 6,912 matches, about half the screen's 14,000, whose matching rule was
  unrecorded.
- **Seasonal naive**: when a holiday closure makes a week's window end on or after day $t$, that week drops out of
  the 8 (12 training days after the eight-week warm-up affected, none in the test period).
- **Bootstrap**: 2,000 replicates; the same SKU draw and day-block draw apply to every seed, since the seeds share
  the real demand; scored days only.
- **C3**: fitted on seed 0's training history; the C3a interval is the projection of the 90 % confidence ellipse of
  the harmonic's two coefficients (bootstrap covariance) onto the amplitude, which can reach 0; the C3b interval is
  the percentile interval minus twice the bootstrap bias.
- **Ablation 6**: B's paths are capped at $|Y| \le 30$ on the log scale to keep numbers finite when they explode;
  the A-scaled arm caps $\hat\theta h/2$ at 0.9 (factor at most 3.16), with $\hat\theta = \hat\Theta_{11}$, or
  $-\ln \hat A_{11}$ when $\hat A$ has no real logarithm.
- **Ablation 4**: two-sided CQR widens the four levels of the 80 % and 90 % intervals and leaves the other levels
  raw; ACI moves each level and horizon by $\gamma = 0.005$ per day on coverage pooled over SKUs, with scores from the
  last 60 known outcomes.
- **Ablation 1**: the copula correlation is pooled over SKUs per month; the Schaake shuffle takes the rank pattern
  of the SKU's own 13-day demand windows, drawn with replacement.
- **Base-stock grid**: $a \in \{0, 0.5, 1, 1.5, 2\}$ times the training mean $(L+1)$-day demand,
  $c \in \{0.5, 0.75, 1, 1.25, 1.5, 2\}$. For seed 0, $a$ sits on the upper edge for 25 SKUs and $c$ on the lower edge
  for 12 (`base.base_stock_seed0`), so a wider grid could lower its cost further. Checked after the results: a grid
  with no pick on an edge, tuned once or monthly, costs as much or more on the test period (section "Arms added after
  the results").
- **Variants**: A+Y equals A under constant yield and is skipped there; the oracle depends on realised demand only
  (each order can be sized by the known yield of its arrival day). Order-up-to arms with $K > 0$ order whenever the
  level exceeds the position, as planned, and pay $K$ each time.
- **Smaller choices**: A's empirical yield distribution holds every yield observed before the month origin; the one
  trading Saturday (2009-12-05) joins Sunday in the weekday effects; the price feature is the quantity-weighted mean
  unit price on the SKU's last sale day before the origin.

## Sources

1. Axel's founding example, 2026-12-16 (quoted above).
2. Romano, Patterson, Candes, Conformalized Quantile Regression, NeurIPS 2019, [arXiv:1905.03222](https://arxiv.org/abs/1905.03222): Algorithm 1 and Theorems 1 and 2.
3. Gibbs, Candes, Adaptive Conformal Inference Under Distribution Shift, NeurIPS 2021, [arXiv:2106.00170](https://arxiv.org/abs/2106.00170).
4. Chernozhukov, Fernandez-Val, Galichon, Quantile and probability curves without crossing, Econometrica 2010, [arXiv:0704.3649](https://arxiv.org/abs/0704.3649).
5. XGBoost parameters (`reg:quantileerror`, `quantile_alpha`), [docs](https://xgboost.readthedocs.io/en/stable/parameter.html); version 3.4.1 on PyPI.
6. Pinson et al., From probabilistic forecasts to statistical scenarios of short-term wind power production, Wind Energy 2009, [doi:10.1002/we.284](https://doi.org/10.1002/we.284): copula scenarios and tails.
7. Schefzik, Thorarinsdottir, Gneiting, Uncertainty quantification in complex simulation models using ensemble copula coupling, Statistical Science 2013, [arXiv:1302.7149](https://arxiv.org/abs/1302.7149).
8. Arrow, Harris, Marschak, Optimal Inventory Policy, Econometrica 1951: the critical fractile.
9. Powell, A unified framework for stochastic optimization, EJOR 2019, [PDF](https://warrenpowell.org/assets/papers/2019/02/Powell-A-Unified-Framework-for-Stochastic-Optimization-EJOR.pdf): state, decision, exogenous information, transition, objective.
10. Kleywegt, Shapiro, Homem-de-Mello, The sample average approximation method for stochastic discrete optimization, SIAM J. Optim. 2001, [doi:10.1137/S1052623499363220](https://epubs.siam.org/doi/10.1137/S1052623499363220).
11. Donti, Amos, Kolter, Task-based End-to-end Model Learning in Stochastic Optimization, NeurIPS 2017, [arXiv:1703.04529](https://arxiv.org/abs/1703.04529).
12. Elmachtoub, Grigas, Smart "Predict, then Optimize", Management Science 2022, [arXiv:1710.08005](https://arxiv.org/abs/1710.08005).
13. Bertsimas, Kallus, From Predictive to Prescriptive Analytics, Management Science 2020, [arXiv:1402.5481](https://arxiv.org/abs/1402.5481).
14. Kourentzes, Trapero, Barrow, Optimising forecasting models for inventory planning, IJPE 2020, [doi:10.1016/j.ijpe.2019.107597](https://doi.org/10.1016/j.ijpe.2019.107597): accuracy worsens while inventory performance improves.
15. Ban, Rudin, The Big Data Newsvendor, Operations Research 2019, [doi:10.1287/opre.2018.1757](https://pubsonline.informs.org/doi/10.1287/opre.2018.1757).
16. Benth, Saltyte-Benth, Stochastic modelling of temperature variations with a view towards weather derivatives, Applied Mathematical Finance 2005, [doi:10.1080/1350486042000271638](https://www.tandfonline.com/doi/abs/10.1080/1350486042000271638): the seasonal OU form.
17. Wang, Phillips, Yu, Bias in estimating multivariate and univariate diffusions, Journal of Econometrics 2011, [RePEc](https://ideas.repec.org/a/eee/econom/v161y2011i2p228-245.html).
18. Higham, An algorithmic introduction to numerical simulation of stochastic differential equations, SIAM Review 2001, [doi:10.1137/S0036144500378302](https://epubs.siam.org/doi/10.1137/S0036144500378302); Kloeden, Platen, Numerical Solution of Stochastic Differential Equations, Springer 1992.
19. Gneiting, Raftery, Strictly proper scoring rules, prediction, and estimation, JASA 2007, [PDF](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf): CRPS and energy score.
20. Chen, Online Retail II, UCI Machine Learning Repository 2019, [doi:10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D); data quirks from a public audit, [collapseindex/online-retail-forecast](https://github.com/collapseindex/online-retail-forecast).
21. Veinott, Optimal policy for a multi-product, dynamic, nonstationary inventory problem, Management Science 1965, [doi:10.1287/mnsc.12.3.206](https://doi.org/10.1287/mnsc.12.3.206): when the myopic order-up-to policy is optimal.
22. Wagner, Whitin, Dynamic version of the economic lot size model, Management Science 1958, [doi:10.1287/mnsc.5.1.89](https://doi.org/10.1287/mnsc.5.1.89): the oracle with a fixed order cost.
