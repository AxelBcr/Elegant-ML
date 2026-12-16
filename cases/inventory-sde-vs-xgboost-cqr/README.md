---
title: "Forecast accuracy versus decision cost: XGBoost + CQR against a seasonal OU SDE"
slug: inventory-sde-vs-xgboost-cqr
status: planned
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
score_verified: n/a
updated: 2026-12-16
---

# Forecast accuracy versus decision cost: XGBoost + CQR against a seasonal OU SDE

## In one paragraph

Two pipelines decide daily replenishment orders with the same Bellman step and differ only in how they describe the
future: a gradient-boosted quantile model with conformal calibration (A), or a seasonal Ornstein-Uhlenbeck SDE fitted
on history (B). The founding example reports that A forecasts better while B costs less. The candidate elegant
solution is B: a mechanism with readable parameters that wins on the metric that matters. The reproduction tests the
claim on public daily sales with simulated supply, and its ablations separate the possible causes: path dependence
of the scenarios, the quantile level the decision needs, tails, calibration, supply coupling, the SDE scheme and
scenario noise. A cost-tuned base-stock policy supplies the end-to-end arm the original comparison lacks.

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
| C1 | scaled mean pinball loss, test period | A lower than B | pending | interval of loss(B) minus loss(A) above 0 | pending |
| C2 | total cost $J$, base setting | B lower than A | pending | interval of $J$(A) minus $J$(B) above 0 | pending |
| C3a | amplitude of demand's first annual harmonic | estimable and readable | pending | interval excludes 0 for at least 80 % of SKUs | pending |
| C3b | eigenvalues of $A$ (half-lives) | estimable and readable | pending | interval inside $(0, 1)$ for at least 80 % of SKUs | pending |

## Reproduction

Status: planned. The code is the next pass (skill `reproduce-case`, agent `case-reproducer`).

### Data

- Download the zip (45,622,418 bytes, sha256 above, checked on 2026-12-16) and read both sheets of
  `online_retail_II.xlsx`. The rows dated 2010-12-01 to 2010-12-09 appear in both (22,523 identical rows): keep them
  once.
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

- **Splits**: train from the start to 2011-05-31, test 2011-06-01 to 2011-12-09 (includes the Christmas peak).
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

### Tests (pytest, before the full run)

- With i.i.d. demand, $K = 0$ and yield 1, the decision step orders up to the empirical $\tau^*$ quantile of the
  scenarios' $(L+1)$-day sums, within one grid step.
- The OU estimator recovers $\Theta$, $\Sigma$ and the Fourier coefficients from 440 simulated trading days within
  their bootstrap intervals and shows the small-sample bias of $\Theta$; the Lyapunov step returns the
  $\Sigma\Sigma^\top$ used to simulate.
- Euler-Maruyama's stationary variance for a scalar OU matches $\sigma^2/(\theta(2 - \theta h))$; the exact
  transition matches $\sigma^2/(2\theta)$.
- CQR reaches its nominal coverage on i.i.d. synthetic data (within a binomial interval).
- Inverse sampling reproduces the quantile grid it samples from.
- The transition function conserves units: on hand plus pipeline plus cumulative lost yield equals initial on hand
  plus cumulative orders minus cumulative demand served.

### Project and commands

A uv project in this folder (Python 3.12), package `inventory_sde_vs_xgboost_cqr`, dependencies numpy, pandas,
openpyxl, scipy, xgboost (3.4), pytest.

```bash
uv sync
uv run python -m inventory_sde_vs_xgboost_cqr.fetch   # downloads data/, checks the sha256
uv run python -m inventory_sde_vs_xgboost_cqr.run     # all arms, writes results/
uv run pytest
```

### Compute budget

CPU only. The base comparison (A, B, the baselines, 50 SKUs, 20 supply seeds) is expected within about one hour on a
laptop; the full ablation grid a few hours.

### Risks

- Lumpy wholesale demand: $\log(1 + d)$ handles zeros only roughly; SKUs below the selection rule are out of scope.
- The training window holds one full peak season (autumn 2010) plus December 2009, so the annual seasonality is
  weakly identified for both pipelines.
- Observed sales understate demand during stock-outs, which this data cannot reveal.
- The supply simulator shapes the result; the constant-yield sensitivity run shows by how much.
- Sorting after per-level conformal shifts keeps the top level's guarantee and can lower the others'; coverage is
  checked empirically.

## Lessons

To be confirmed by the reproduction; derived facts so far:

- A forecast loss averaged over quantile levels and a decision cost measure different things: one-period cost equals
  $(b+h)$ times the pinball loss at the critical fractile, and a lead-time decision depends on the quantile of
  cumulative demand, which per-step quantiles do not determine.
- A Bellman recursion that samples demand stage by stage discards the dependence between days; a forecaster's
  advantage in joint paths only pays off with a decision step that uses the paths.
- For a linear SDE, the exact Gaussian transition costs one matrix exponential and has no discretisation error;
  Euler-Maruyama adds variance, and diverges when the step is too long for the reversion speed.

## Limits and open checks

- Supply and inventory are simulated; only demand is real.
- The decision step works on a scalar inventory position; the exact state (transit orders and yield regime) is
  approximated, and lost sales would need it too.
- Decision-focused training through the Bellman step (Donti, Amos, Kolter, arXiv:1703.04529) is left for a later
  pass; the cost-tuned base-stock arm stands in for end-to-end optimisation.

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
