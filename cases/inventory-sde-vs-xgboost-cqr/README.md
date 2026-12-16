---
title: "Forecast accuracy versus decision cost: XGBoost + CQR against a seasonal OU SDE"
slug: inventory-sde-vs-xgboost-cqr
status: planned
domain: inventory control, probabilistic forecasting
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
score_claimed: 8/14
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
cost; (C3) B's parameters are estimable and readable. The reading "end-to-end decision optimisation is the main
driver" is a hypothesis about why: as described, both pipelines forecast first and then decide with the same separate
Bellman step, so neither is end-to-end. The plan adds an end-to-end arm to test that reading.

## The problem

- **Decision**: each trading day $t$, for each SKU, the order quantity $q_t \ge 0$, received after a lead time of
  $L = 3$ trading days.
- **Judged metric**: total cost over the test period,
  $$J = \sum_t \Big( h\,[I_t]^+ + b\,[I_t]^- + K\,\mathbb{1}\{q_t > 0\} \Big),$$
  with $I_t$ the net inventory (negative when backordered), $h$ the holding cost per unit per day, $b$ the backorder
  cost per unit per day, $K$ the fixed cost per order. Base setting: $h = 1$, $b = 19$, $K = 0$, so the critical
  fractile is $\tau^* = b/(b+h) = 0.95$. Variants: $b \in \{4, 99\}$ ($\tau^* = 0.8, 0.99$) and $K > 0$. Costs are
  reported in units of $h$ per SKU, and as a ratio to the seasonal-naive policy's cost (geometric mean over SKUs).
- **Data**: daily unit sales per SKU from UCI Online Retail II (a UK online wholesaler-retailer, 2009-12-01 to
  2011-12-09, CC BY 4.0). Demand is real; supply and inventory are simulated (below), because no public dataset found
  holds sales, inventory and supply together.
- **Constraints**: backorders (unmet demand waits), daily review, lead time 3, orders filled with a random yield.

### The simulated environment

- **Inventory** follows the accounting identity (the transition function): on-hand plus pipeline, minus demand, plus
  receipts. The inventory position $x_t$ (net inventory plus orders in transit) is the Bellman state.
- **Supply**: an order $q_t$ arrives at $t+L$ as $\rho_{t+L}\,q_t$, with yield $\rho \in (0,1)$ driven by a two-state
  Markov chain: normal $\rho \sim \mathrm{Beta}(38, 2)$ (mean 0.95), disrupted $\rho \sim \mathrm{Beta}(5, 5)$ (mean
  0.5); $P(\text{normal} \to \text{disrupted}) = 0.01 + 0.04\,s(t)$ with $s(t) \in [0,1]$ a peak-season index that
  rises from October to December, $P(\text{disrupted} \to \text{normal}) = 0.2$. The unfilled part is lost.
- **Why this generator**: a regime-switching process from a different family than the OU, so the simulation does not
  favour B by construction; its seasonal disruption rate couples supply to the demand peak, which is the coupling B
  is meant to capture. A sensitivity run uses a constant yield of 1.

## The elegant solution (B)

A seasonal Ornstein-Uhlenbeck process on the exogenous state $X_t = \big(\log(1 + d_t),\ \mathrm{logit}\,\rho_t\big)$:

$$dX_t = \big(\mu'(t) + \Theta\,(\mu(t) - X_t)\big)\,dt + \Sigma\,dW_t,$$

with $\mu(t)$ a seasonal mean (two annual Fourier harmonics plus day-of-week effects per component), $\Theta$ a
$2\times 2$ mean-reversion matrix (diagonal: reversion speeds; off-diagonal: demand-supply coupling) and $\Sigma$ a
lower-triangular diffusion. In this form (Benth and Saltyte-Benth 2005) $X - \mu$ is a plain OU process, so $\mu(t)$
is the seasonal mean of $X$ and every parameter has units: half-lives $\ln 2/\theta_{ii}$ in trading days, seasonal
amplitudes in log units, noise scales per day. About 30 parameters in all.

- **Estimation**: the exact discretisation of $Y = X - \mu$ over one trading day is a VAR(1),
  $Y_{t+1} = e^{-\Theta} Y_t + \eta_t$, $\eta_t \sim N(0, Q)$, with $Q = \int_0^1 e^{-\Theta u}\Sigma\Sigma^\top
  e^{-\Theta^\top u}\,du$. Fit $\mu$ by least squares, the VAR(1) by Gaussian maximum likelihood, then
  $\Theta = -\log(A)$ (checking that $A$ has a real logarithm). Mean reversion is biased fast in small samples (Wang,
  Phillips, Yu 2011): report a parametric-bootstrap bias correction and intervals.
- **Forecast**: $S$ trajectories over the horizon by Euler-Maruyama, as in the original; demand
  $d = \max(e^{X_1} - 1, 0)$, yield $\rho = \mathrm{logit}^{-1} X_2$.
- **Theory it rests on**: mean reversion with seasonality; the OU's Gaussian transition; Euler-Maruyama's weak order 1
  (Kloeden and Platen 1992; Higham 2001).
- **Choice made here**: inventory is the controlled state, so it evolves by the transition function inside the
  Bellman step. The original models inventory, demand and supply jointly in the SDE; with simulated history, the
  inventory path only reflects the historical ordering policy, so a three-component fit learns that policy. The
  three-component version is kept as ablation B3, fitted on a history generated by the seasonal-naive policy.

## Pipeline A and the shared decision step

- **A, forecast**: XGBoost (version 3.4, `reg:quantileerror`, `quantile_alpha` = 19 levels from 0.05 to 0.95) on
  daily demand per SKU, horizons 1 to $H$ with the horizon as a feature; features: lags, rolling means, day of week,
  month, days to Christmas, price. Supply yield for A: the empirical training distribution, sampled independently.
- **A, calibration**: CQR (Romano, Patterson, Candes 2019, arXiv:1905.03222) with a one-sided correction per level
  (their Theorem 2) on the last 60 trading days before each refit origin, then monotone rearrangement (sorting) to
  undo crossings (Chernozhukov, Fernandez-Val, Galichon, arXiv:0704.3649).
- **A, scenarios**: inverse transform sampling from the calibrated grid per horizon step, linear interpolation inside
  the grid, demand clamped at 0 below, an exponential tail above the 0.95 level (Pinson et al. 2009); steps sampled
  independently, as in the original.
- **Shared Bellman step**: each day, a finite-horizon recursion over a grid of inventory positions,
  $$C_k(x) = \min_{q \ge 0}\ \mathbb{E}\big[K\mathbb{1}\{q>0\} + \ell_{k+L}(x + q, D) + C_{k+1}(x')\big], \qquad k = 0,\dots,H-1,$$
  where $\ell$ is the holding and backorder cost incurred when the order lands and $x'$ the next inventory position
  from the transition function; expectations are sample averages over the $S$ scenarios (sample average
  approximation); $H = 10$, terminal value 0, only the first order is placed (rolling horizon). $S = 1000$ for both
  pipelines, with common random numbers across arms.
- **A known gap in this step**: a recursion on the inventory position with demand sampled stage by stage treats the
  stages as independent, so it discards any dependence between days that B's trajectories carry. Ablation 1 adds a
  path-based decision step to test whether that dependence matters.

## Baselines

| Arm | What it is | Why it is here |
|---|---|---|
| Seasonal naive | order up to the empirical $\tau^*$ quantile of $(L+1)$-day demand over the same weekdays of the last 8 weeks | the simple forecaster that "nothing beat" on this dataset at weekly level in one public study |
| Cost-tuned base-stock | order-up-to level $S_t = a + c\,\hat m_t$ ($\hat m_t$ the seasonal-naive mean of $(L+1)$-day demand), $a, c$ tuned per SKU on simulated training-period cost | the end-to-end arm: it optimises the judged cost directly (as in Kourentzes, Trapero, Barrow 2020; Ban and Rudin 2019) |
| Quantile at $\tau^*$ | XGBoost trained at the $\tau^*$ quantile of $(L+1)$-day cumulative demand, order up to it | the newsvendor identity: one-period cost equals $(b+h)$ times the pinball loss at $\tau^*$ |
| Oracle | perfect foresight of demand and yield | the cost floor |

## Why it is elegant

Scorecard of B from the source alone (Axel's description; no numbers, no code, no public data):

### Scorecard: seasonal OU SDE + Bellman (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | Forecast then decide with a separate Bellman step; evaluated on total cost ("the total costs is lower for the SDE model") |
| THEORY | 1 | Named model family (seasonal OU, Euler-Maruyama); its assumptions (mean reversion, Gaussian noise on the modelled scale) are unchecked in the source |
| PARAMS | 1 | Each parameter has a meaning (reversion speeds, coupling, seasonal mean, noise); stability of the estimates is unreported |
| READ | 2 | Parameters read as domain quantities; the source: "it is easier to understand what is going on than a black box ML model" |
| BASE | 1 | Lower cost than XGBoost + CQR is claimed without numbers or intervals; the strongest decision baseline (a cost-tuned policy) is absent |
| COST | 1 | Detailed enough to rebuild and cheap on CPU; data and code are private |
| UNC | 1 | Multiple trajectories, calibration unchecked |

Score: 8 / 14 (57 %). Verdict: partly elegant (claimed). Flags: none. Red flags: none found; the source is too short to
check splits or tuning. Open checks: C2 with a confidence interval, the cost-tuned base-stock arm (BASE), parameter
intervals (PARAMS), residual diagnostics (THEORY), coverage of the trajectories (UNC).

For contrast, A on the same rubric would score 0 on PARAMS (hundreds of trees) and 1 on READ (post-hoc explanations
only); its conformal step aims at UNC, though exchangeability fails on seasonal series.

## Results

Targets and tolerances, fixed before any run. The source gives directions without magnitudes, so the tolerances are
directional with a 90 % paired moving-block bootstrap interval (blocks of 20 trading days, SKUs resampled).

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1 | mean pinball loss over the 19 levels, test period | A lower than B | pending | interval of loss(B) minus loss(A) above 0 | pending |
| C2 | total cost $J$, base setting | B lower than A | pending | interval of $J$(A) minus $J$(B) above 0 | pending |
| C3 | half-lives $\ln 2/\theta_{ii}$ of B | readable and estimable | pending | bias-corrected 90 % bootstrap interval within 0.5 to 60 trading days | pending |

## Reproduction

Status: planned. The code is the next pass (skill `reproduce-case`, agent `case-reproducer`).

### Data

- Download the zip (45,622,418 bytes, sha256 above, checked on 2026-12-16), read both sheets of
  `online_retail_II.xlsx`, drop the overlap (2010-12-01 to 2010-12-09 appears in both).
- Drop cancellations (invoices starting with `C`), adjustments (`A`), non-positive quantities and prices, and
  non-product codes (POST, DOT, C2, C3, M, D, S, B, BANK CHARGES, ADJUST, AMAZONFEE, CRUK, TEST*, gift vouchers); key
  on StockCode. Log every drop with counts.
- Daily demand per SKU on trading days only (no Saturday trading, holidays closed); missing days with trading are
  zero demand.
- SKU selection by rule: every SKU with at least 300 non-zero trading days, capped at the 50 largest by volume.
  Without hand picking.
- Screen run on 2026-12-16 (throwaway script, same cleaning): 604 trading days; 4,896 SKUs, of which 448 have at
  least 300 non-zero trading days (208 at least 400); among those 448, the median daily quantity is 12 units (10th
  to 90th percentile across SKUs: 4 to 25). The data supports the selection rule with room to spare.

### Protocol

- **Splits**: train from the start to 2011-05-31, test 2011-06-01 to 2011-12-09 (includes the Christmas peak).
  Rolling origin with monthly refits on an expanding window; the environment replays realised demand day by day.
- **Forecast metrics** (test): mean pinball over the 19 levels (the original's forecast loss), pinball at $\tau^*$,
  CRPS from scenarios, coverage of the 80 % and 90 % central intervals per horizon step, PIT of $(L+1)$-day
  cumulative demand, energy score of $H$-step paths.
- **Decision metric**: $J$ per SKU and the ratio to seasonal naive; paired bootstrap intervals for every difference.

### Ablations: one per explanation of "better forecast, lower cost"

| # | Explanation | Arm |
|---|---|---|
| 0 | Noise on small data | the paired bootstrap of C2 itself; decides whether there is an effect to explain |
| 1 | Path dependence: independent per-step draws understate lead-time demand spread (an AR(1) with $\phi = 0.8$ makes the 4-day sum's variance 12.4, against 4 for independent days) | A with a Gaussian copula or a Schaake shuffle across steps, and a path-based decision step (order up to the $\tau^*$ quantile of the scenarios' cumulative demand) for both pipelines |
| 2 | Loss at the wrong level: the cost depends on the $\tau^*$ quantile of cumulative demand; average pinball weights the middle | pinball at $\tau^*$ reported; the quantile-at-$\tau^*$ baseline |
| 3 | Grid and tails cut the tail the cost needs | 9, 19, 99 levels; clamped versus exponential tail; rearrangement on and off |
| 4 | Conformal calibration: marginal and per step, exchangeability broken by seasonality | no CQR; per-level CQR; adaptive conformal inference (Gibbs and Candes, arXiv:2106.00170) |
| 5 | Supply coupling and information: B sees the supply state, A does not | A with yield-regime features; B with a diagonal $\Theta$ (no coupling); B3 with inventory in the SDE |
| 6 | Euler-Maruyama inflates the OU's stationary variance by $1/(1 - \theta h/2)$, which adds safety stock by accident | B with the exact OU transition; A with a variance multiplier |
| 7 | Sample average approximation noise | $S \in \{100, 1000, 10000\}$ with common random numbers |

The end-to-end reading of the original is supported if the cost-tuned base-stock arm beats both A and B beyond noise;
the structure reading is supported if B keeps its advantage once A gets path dependence (ablation 1).

### Tests (pytest, before the full run)

- The Bellman step with i.i.d. demand, $K = 0$ and constant yield reproduces the base-stock level: the $\tau^*$
  quantile of $(L+1)$-day demand, within one grid step.
- The OU estimator recovers $\Theta$, $\Sigma$ and the Fourier coefficients from 600 simulated trading days within
  their bootstrap intervals, and shows the small-sample bias of $\Theta$.
- Euler-Maruyama's stationary variance for a scalar OU matches $\sigma^2/(\theta(2 - \theta h))$; the exact
  transition matches $\sigma^2/(2\theta)$.
- CQR reaches its nominal coverage on i.i.d. synthetic data (within a binomial interval).
- Inverse sampling reproduces the quantile grid it samples from.
- The transition function conserves units: on hand plus pipeline plus cumulative lost yield equals cumulative orders
  minus cumulative demand served.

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

CPU only. The base comparison (A, B, four baselines, up to 50 SKUs) is expected under one hour on a laptop; the full
ablation grid a few hours.

### Risks

- Lumpy wholesale demand: $\log(1 + d)$ handles zeros only roughly; SKUs below the selection rule are out of scope.
- Two Christmases make the annual seasonality weakly identified, for both pipelines.
- Observed sales understate demand during stock-outs, which this data cannot reveal.
- The supply simulator shapes the result; the constant-yield sensitivity run shows by how much.
- Whether sorting after per-level conformal shifts keeps the coverage guarantee is unproven; coverage is checked
  empirically.

## Lessons

To be confirmed by the reproduction; derived facts so far:

- A forecast loss averaged over quantile levels and a decision cost measure different things: one-period cost equals
  $(b+h)$ times the pinball loss at the critical fractile, and a lead-time decision depends on the quantile of
  cumulative demand, which per-step quantiles do not determine.
- A Bellman recursion that samples demand stage by stage discards the dependence between days; a forecaster's
  advantage in joint paths only pays off with a decision step that uses the paths.
- For a linear SDE, the exact Gaussian transition costs one matrix exponential and has no discretisation error;
  Euler-Maruyama adds variance.

## Limits and open checks

- Supply and inventory are simulated; only demand is real.
- Decision-focused training through the Bellman step (Donti, Amos, Kolter, arXiv:1703.04529) is left for a later
  pass; the cost-tuned base-stock arm stands in for end-to-end optimisation.
- Lost sales change the Bellman state to the full pipeline vector; left for a later pass.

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
