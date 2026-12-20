---
title: "The error metric picks the winner on intermittent spare-parts demand: one pooled linear model on lags, fitted on the loss each metric induces"
slug: intermittent-demand-metric-decides
status: not-reproduced
domain: intermittent demand forecasting and inventory control
problem: "order-up-to levels for 2,674 slow-moving car parts with a one-month lead time, judged on holding plus backorder cost at service levels 0.8, 0.9 and 0.95; MASE, MAE, RMSE, RMSSE and pinball loss reported as proxies"
sources:
  - arXiv:2105.06643 (Godahewa et al., Monash Time Series Forecasting Archive, v1, Tables 6, 7, 12 to 15)
  - https://github.com/rakshitha123/TSForecasting (commit d187b057, the pooled regression, the error code and the car parts calls)
  - https://forecastingdata.org/ (results table and files/Monash_Benchmarks.xlsx)
  - https://www2.gwu.edu/~forcpgm/2010-003.pdf (Snyder, Ord and Beaumont, working paper on the same car parts, Table 4)
  - doi:10.1057/palgrave.jors.2602569 (Teunter and Duncan 2009, the zero forecast against service levels)
  - doi:10.1016/j.ejor.2011.05.018 (Teunter, Syntetos and Babai 2011, TSB)
  - doi:10.1016/j.ijforecast.2019.02.017 (Kolassa 2020, the best point forecast depends on the error measure)
  - doi:10.1198/jasa.2011.r10138 (Gneiting 2011, consistent scoring functions)
data:
  - name: Car Parts Dataset (without Missing Values), Monash archive, missing values replaced by zeros (the source's input; main input here)
    url: https://zenodo.org/api/records/4656021/files/car_parts_dataset_without_missing_values.zip/content
    licence: CC BY 4.0
    sha256: a0b1e87e2329098837e5cfd020e16a36e30efa9a29a1fae8d1bd3603dfefcfea
  - name: Car Parts Dataset (with Missing Values), Monash archive (marks the imputed months)
    url: https://zenodo.org/api/records/4656022/files/car_parts_dataset_with_missing_values.zip/content
    licence: CC BY 4.0
    sha256: 80557703397c7dca6c007bd28930b0e213e529f428afd02e5af87804fdc38ee1
score_claimed: 4/14
score_verified: 7/14
rubric: 0.1.1
updated: 2026-12-17
---

# The error metric picks the winner on intermittent spare-parts demand: one pooled linear model on lags, fitted on the loss each metric induces

## At a glance

- **Verdict**: not-reproduced (simplification by the BASE gate)
- **Score**: verified 7/14; claimed 4/14; rubric 0.1.1
- **Deciding choice**: the comparator of the decision claim C3(c) is pooled regression with the negative-binomial wrapper, fixed before the run; flips if the wrapper were a pooled residual quantile (tested by rerun), where ablation A3 puts PR 3 %, 18 % and 45 % above PQR at 0.8, 0.9 and 0.95.
- **Regime**: 2,509 complete car parts over 51 months, 24 rolling origins and a one-month lead time; `run --part base` took 402 s on a 16 vCPU pod.
- **Main failure**: C3(c): PQR-0.9 costs 4.7 % more than PR with the negative-binomial wrapper, an interval entirely below 0, and a tuned LightGBM mean with that wrapper is the cheapest rule at every service level.
- **Checks**: script lint 0 errors, 6 warnings for RMSSE intervals that exclude their point, explained under Results (2026-12-20); judge 2026-12-17

## In one paragraph

The Monash forecasting archive reports that one linear regression on 15 lags, fitted to all 2,674 monthly car-parts
series at once (pooled regression, PR), beats SES, Theta, ETS and ARIMA on mean MASE (0.755 against 0.897 to 0.926),
MAE and RMSE. On these series demand is zero in most months, so the monthly median is zero and absolute-error metrics
reward forecasting nothing: the archive's own results site lists six global models of different designs at a mean
MASE of 0.746 to 0.748, the level the case predicts for the all-zero forecast, and a study of the same parts found the zero
forecast best on MASE. A stock decision needs a quantile of lead-time demand at the service level, so the case judges
every method on the holding and backorder cost of an order-up-to policy with a one-month lead time, and fits the same
pooled linear structure on the loss each metric induces: squared error for RMSE, absolute error for MAE, pinball loss
at the critical fractile for the decision. The key claim is a crossing inside that one structure over 24 rolling
monthly origins (the median fit wins MASE, the mean fit wins RMSSE, the quantile fit wins cost), and the lesson to be
confirmed is that on intermittent demand the metric decides the winner, so the metric has to come from the decision
before any model is compared. Outcome of the reproduction (2026-12-17): the source's table, the zero forecast at 0.746
and the earlier study's zero-forecast result all reproduce, and the median and mean fits cross as predicted (the median
fit is the zero forecast itself); the decision end fails: the quantile fit PQR-0.9 has the lower pinball loss and the
higher cost than PR with a negative-binomial wrapper, and a tuned LightGBM mean with the same wrapper is the cheapest
rule at every service level. Status: not-reproduced.

## The problem

- **Decision or prediction**: at the end of each month $o$ (the origin), for each part $i$, the order-up-to level
  $S_{i,o}$ (units) that sets the order placed at the start of month $o+1$; the order arrives one month later. Proxy
  predictions: the one-month-ahead point forecast $\hat y_{i,o+1}$ and the 12-month forecast of the source.
- **Timing within month $m$** (the special case of case `inventory-sde-vs-xgboost-cqr` with yield 1 and no fixed
  order cost): receive the order placed at the start of month $m-1$; observe the inventory position $x_{i,m}$ (net
  inventory plus units on order); order $q_{i,m} = (S_{i,m-1} - x_{i,m})^+$; serve demand $y_{i,m}$ from stock and
  backorder the rest; charge cost on the end-of-month net inventory $I_{i,m}$ (negative when backordered).
- **Judged metric**: total holding and backorder cost over the scored months and the 2,509 parts with complete
  records,
  $$J_{\tau^*} = \sum_{i}\sum_{m=29}^{51}\Big( h\,[I_{i,m}]^+ + b\,[I_{i,m}]^- \Big),$$
  with $h = 1$ (cost of one unit held for one month, the unit of $J$) and $b = h\,\tau^*/(1-\tau^*)$ (cost of one unit
  backordered for one month), so the critical fractile is $\tau^* = b/(b+h)$. Three settings: $\tau^*
  \in \{0.8, 0.9, 0.95\}$, $b \in \{4, 9, 19\}$. Lead time $L = 1$ month; backorders; no fixed order cost. $J$ sums
  units over parts with equal unit costs (the data carry no prices); the Lead confirmed this lead time and this
  unit-summed cost before any run (2026-12-17). A per-part normalised version is ablation A10.
- **Why pinball loss is the decision's scoring rule.** If the position after ordering equals $S_{i,o}$, every unit
  counted in it has arrived by the start of month $o+2$ and no later order arrives before the end of month $o+2$, so
  $I_{i,o+2} = S_{i,o} - D_{i,o}$ with $D_{i,o} = y_{i,o+1} + y_{i,o+2}$, and
  $$h\,[S - D]^+ + b\,[S - D]^- = (b+h)\,\rho_{\tau^*}(D - S), \qquad \rho_\tau(u) = u\,\big(\tau - \mathbb 1\{u < 0\}\big).$$
  The cost of month $o+2$ is $(b+h)$ times the pinball loss of $S_{i,o}$ against the two-month demand, and its
  expectation is minimised by the $\tau^*$-quantile of $D_{i,o}$ given the information at $o$ (the newsvendor critical
  fractile, Arrow, Harris and Marschak 1951). The identity breaks only in months where the position before ordering
  already exceeds $S$ (overshoot, when $S$ falls); with no fixed cost, ordering up to the myopic level is optimal
  whenever the myopic levels can be reached (Veinott 1965). The share of overshoot months is reported (A8).
- **Proxy metrics** (per series $i$, over its scored months $T_i$, then averaged over series with weight 1 as in the
  source): $\mathrm{MAE}_i = |T_i|^{-1}\sum_{m\in T_i}|y_{i,m} - \hat y_{i,m}|$ and
  $\mathrm{RMSE}_i = \big(|T_i|^{-1}\sum_{m\in T_i}(y_{i,m} - \hat y_{i,m})^2\big)^{1/2}$ (units);
  - MASE as in the source for the replication (Monash Eq. 2): $\mathrm{MASE}_i = \mathrm{MAE}_i / s^{(12)}_i$ with
    $s^{(12)}_i = (M-12)^{-1}\sum_{t=13}^{M}|y_{i,t} - y_{i,t-12}|$ over the $M = 39$ training months; in the rolling
    test the lag-1 scale from the part's first positive month $f_i$ to month 27,
    $s_i = \mathrm{mean}_{t=f_i+1}^{27}|y_{i,t} - y_{i,t-1}|$, and $\mathrm{RMSSE}_i = (\mathrm{MSE}_i/s^{(2)}_i)^{1/2}$
    with $s^{(2)}_i = \mathrm{mean}_{t=f_i+1}^{27}(y_{i,t} - y_{i,t-1})^2$ (the M5 convention, Makridakis, Spiliotis and
    Assimakopoulos 2022); dimensionless;
  - pinball loss of a quantile forecast $\hat S$ of the two-month demand, $\rho_\tau(D - \hat S)$, at
    $\tau \in \{0.8, 0.9, 0.95\}$, in units.
- **Data**: monthly unit sales of 2,674 slow-moving parts of a US car company, January 1998 to March 2002 (51 months),
  from the R package expsmooth (Hyndman 2015; the data of Hyndman et al. 2008, pp. 283 to 286, as cited by Snyder, Ord
  and Beaumont), released by the Monash archive in two versions (Data below). All
  demand is real; the inventory process is simulated on it (the transition above). Recorded sales are taken as demand.
- **Constraints**: series are short (51 months; 27 before the first rolling origin), mostly zeros (75.9 % of cells),
  declining in total, and some parts start or stop selling inside the window (Screen).

## The elegant solution

One pooled linear model on lags, the PR of the source, fitted on the loss that each judged metric induces. Only the
loss changes between the fits; the inputs, the pooling and the normalisation stay those of the source.

**Theory it rests on.**
- Consistent scoring functions (Gneiting 2011): squared error is consistent for the mean (Theorem 3.1, Savage), the
  pinball loss $\rho_\tau$ for the $\tau$-quantile (Theorem 3.3, Thomson and Saerens), and absolute error is
  $2\rho_{1/2}$, consistent for the median. A metric therefore names the functional of the predictive distribution a
  forecaster has to report to win it.
- For a count $Y$ with $P(Y = 0) > 1/2$ every median is 0, so the zero forecast minimises expected absolute error;
  MASE divides each series' MAE by a constant, so the same holds series by series (Kolassa 2020, through Hewamalage,
  Ackermann and Bergmeir 2023, p. 23 and Section 6.2.7: "the median is a 0 if more than 50% of the values in the series
  are zeros", and "MAE may select models that predict constant 0's").
- The decision's own scoring rule is $(b+h)\,\rho_{\tau^*}$ on the two-month demand (the identity above), so a model
  fitted on that loss optimises the judged cost up to the overshoot months (the rubric's GOAL anchor 2).
- Pooling: one coefficient vector for all series after scaling each by its mean. Montero-Manso and Hyndman (2021,
  abstract) show that global and local methods can produce the same forecasts with no assumption of similarity between
  series, and that the complexity of a global method stays constant as the number of series grows, while that of local
  methods grows with it. The source cites Trapero, Kourentzes and Fildes (2015) for PR.

**Model.** For origin $o$, part $i$, the normalised series and lag vector are
$$\tilde y_{i,t} = y_{i,t}/\mu_{i,o}, \qquad \mu_{i,o} = \frac1o\sum_{t=1}^{o} y_{i,t}\ \ (\mu_{i,o} = 1 \text{ if } 0), \qquad x_{i,t} = (\tilde y_{i,t-1}, \dots, \tilde y_{i,t-15})^\top .$$
- **PR (the source's model, for RMSE and RMSSE)**: $\hat\beta = \arg\min_\beta \sum_i\sum_{t}(\tilde y_{i,t} -
  x_{i,t}^\top\beta)^2$ by ordinary least squares without intercept (R `glm(y ~ Lag1 + ... + Lag15 + 0)`,
  `models/global_models.R`), over all rows $t = 16, \dots, o$ of all series; forecast
  $\hat y_{i,o+1} = \mu_{i,o}\,x_{i,o+1}^\top\hat\beta$, and recursively for later months by feeding forecasts back as
  lags (`forec_recursive`). Fifteen lags is the source's rule, 1.25 times the seasonal period 12 (Section 4, p. 20).
- **PQR at level $\tau$ (pooled linear quantile regression, Koenker and Bassett 1978)**: the same design and
  normalisation with the loss $\rho_\tau$, no intercept, solved as a linear programme.
  - PQR-0.5 (the median fit, for MAE and MASE): one-month target $\tilde y_{i,t}$.
  - PQR-$\tau^*$ (the decision fit): direct two-month target $(y_{i,t} + y_{i,t+1})/\mu_{i,o}$ on $x_{i,t}$, rows with
    $t + 1 \le o$; order-up-to level $S_{i,o} = \max\big(0,\ \mu_{i,o}\,x_{i,o+1}^\top\hat\beta_{\tau^*}\big)$.
    Quantiles are equivariant under positive rescaling, so fitting on normalised data and multiplying back by
    $\mu_{i,o}$ returns the quantile of the raw series under the model.
- **Parameters**: 15 coefficients per fit (PR; PQR at 0.5, 0.8, 0.9, 0.95), each the weight of one past month of
  normalised demand, dimensionless; $\sum_k\beta_k$ reads as persistence, and the profile over $k$ says how far back
  demand still moves the forecast. The 2,674 means $\mu_{i,o}$ are computed, one per part. Rows per fit: 32,088 at
  origin 27, 64,176 at the source's origin 39, 88,242 at the last quarterly refit, origin 48 (one-month targets).
- **Assumptions** (checked by the diagnostics under Protocol): (1) after scaling by its mean, every part follows the
  same linear lag rule, at each level; (2) the rule is stable over the fit window (the totals decline; Screen);
  (3) the decision identity: backorders, linear costs, a known one-month lead time, rare overshoot; (4) recorded sales
  equal demand.

## Baselines

Every arm forecasts month $m$ from months before $m$ only. "Validation" is the window of origins 20 to 25 (targets in
months 21 to 27), inside the data before the first test origin; every arm with a tuning knob is tuned there, on the
loss it is judged on.

| Arm | What it is | Fitted quantities and tuning | Why it is here |
|---|---|---|---|
| Zero | $\hat y = 0$, $S = 0$ | none | Kolassa's argument; best on per-period errors in Teunter and Duncan (2009, Section 5) and on MASE in Snyder, Ord and Beaumont (2010, Table 4) |
| SES | ETS(A,N,N) with level and $\alpha$ fitted per series by MSE (R `ses` is `ets(x, "ANN", opt.crit = "mse")`); statsforecast `AutoETS(model="ANN")` | per series | source arm |
| Theta | standard Theta as R `forecast::thetaf`: seasonality test at 90 % (ACF at lag 12, $n > 24$), multiplicative classical decomposition, SES plus half the OLS slope $\hat c$ as drift, $\hat y_{n+k} = \hat\ell_n + \tfrac{\hat c}{2}\big(k - 1 + (1-(1-\alpha)^n)/\alpha\big)$ for horizon $k$, reseasonalised; ported to numpy from `R/theta.R` at tag v8.13 (the rule of 8.12 [INFERENCE, shared by v8.11 and v8.13]: seasonal indices below $10^{-10}$ skip the adjustment, and the forecast is still multiplied by them); the master rule is a sensitivity run | per series | source arm |
| ETS | statsforecast `AutoETS(season_length=12)`, AICc; on series with a zero only additive error, trend and season, as R's `ets` (`data.positive`, `restrict`) | per series | source arm |
| Croston | demand size $\hat z$ and gap between demands $\hat g$ (months) smoothed with $\alpha$ in months with demand, $\hat y = \hat z/\hat g$; initial $\hat z$ = mean size in months 1 to 12 (1 if none), $\hat g$ = mean gap between demands in months 1 to 12 (12 if fewer than two demands there) (Teunter and Duncan 2009, Section 6) | $\alpha \in \{0.05, 0.1, 0.2, 0.3\}$, one value for all series, chosen on validation | the classical intermittent method (Croston 1972) |
| SBA | $(1 - \alpha/2)\,\hat z/\hat g$ | same grid | bias-corrected Croston (Syntetos and Boylan 2005, as stated in TSB 2011, p. 607) |
| TSB | occurrence probability $\hat p \leftarrow \hat p + \alpha_p(\mathbb 1\{y>0\} - \hat p)$ every month, size $\hat z \leftarrow \hat z + \alpha_z(y - \hat z)$ in months with demand, $\hat y = \hat p\hat z$ (TSB 2011, Section 3.1, p. 608, where the constants are $b$ and $a$); initial $\hat z$ as Croston's; initial $\hat p$ = share of demand months in months 1 to 12 (1/12 if none) | $\alpha_z \in \{0.1, 0.2, 0.3\}$, $\alpha_p \in \{0.01, 0.02, 0.05, 0.1, 0.2, 0.3\}$ (the grid of TSB 2011, Section 4, trimmed), chosen on validation | built for obsolescence; here 237 parts sell in year 1 and never in year 2 |
| ADIDA | statsforecast `ADIDA`: non-overlapping buckets of the rounded mean inter-demand interval, SES on the bucket sums with $\alpha$ optimised in [0.1, 0.3], the bucket forecast spread equally over its months (Nikolopoulos et al. 2011) | per series | temporal aggregation, a standard intermittent benchmark |
| LightGBM-Tweedie | one global model, Tweedie loss; 22 features: lags 1 to 15 of raw demand, means of the last 3, 6, 12 months, share of demand months in the last 12, months since the last demand, $\mu_{i,o}$, calendar month of the target; a one-month model (point arm) and a direct two-month model (its wrapper mean) | random search below | the strong tuned machine-learning alternative for count data |
| LightGBM-q | the same features, quantile loss at $\tau^*$ on the direct two-month target | random search below, per $\tau^*$ | the like-for-like strongest decision baseline: the same loss as PQR-$\tau^*$ with more capacity |
| Empirical | $S$ = empirical $\tau^*$-quantile (smallest observed value with empirical CDF $\ge \tau^*$) of the part's past overlapping two-month sums | none | distribution-free per-part rule (the bootstrap family of Teunter and Duncan) |

**From a point forecast to a decision (wrapper W-NB, every point arm).** Mean two-month demand
$\mu = \hat y_{i,o+1} + \hat y_{i,o+2}$ (each clipped at 0); variance $v = 2\hat\sigma_1^2$ (Teunter and Duncan 2009,
Section 6: lead-time mean equal to the per-period forecast times the lead time, standard deviation equal to RMSE times
the square root of the lead time; here two months of protection), with $\hat\sigma_1^2$ the mean squared one-step
error over months $o-11$ to $o$ of the fit in force at origin $o$: one-step fitted values for SES, ETS, Croston, SBA,
TSB and the Theta port, the bucket forecast spread over its months for ADIDA, and the fit's predictions on those rows
for PR, PQR-0.5 and LightGBM-Tweedie (in-sample; A3 covers the bias). If $v > \mu$, $S$ is the $\tau^*$-quantile of the
negative binomial with that mean and variance (scipy `nbinom(n, p)` with $n = \mu^2/(v - \mu)$, $p = \mu/v$); otherwise
of Poisson($\mu$); $S = 0$ when $\mu = 0$. The negative binomial was the best predictive distribution on these parts in
Snyder, Ord and Beaumont (2010, Table 4). Poisson, normal and empirical-error wrappers are ablation A3.

**LightGBM tuning budget.** 30 random configurations per objective (Tweedie one-month, Tweedie two-month, quantile at
0.8, 0.9 and 0.95), seed 2026: `num_leaves` {7, 15, 31, 63}, `min_data_in_leaf` {20, 50, 100, 200}, `learning_rate`
{0.02, 0.05, 0.1}, `feature_fraction` {0.6, 0.8, 1.0}, `bagging_fraction` {0.7, 0.9, 1.0} with `bagging_freq` 1,
`lambda_l2` {0, 1, 10}, `tweedie_variance_power` {1.1, 1.3, 1.5, 1.7} for Tweedie; up to 2,000 rounds with early
stopping after 50 rounds without a validation gain; fitted on targets up to month 20 and scored on validation; the
chosen configuration is refit with its stopped round count at each quarterly refit; `deterministic=True`, 8 threads.
PQR and PR get no search (15 lags fixed by the source's rule; the lag count is ablation A5). The tree models get more
tuning effort, by design: the claim under test is that the small linear model holds its own against a tuned large one.

**Fixed references, taken as published by the source**, mean MASE on the source's single origin: ARIMA 0.926 (Table 6),
TBATS 0.998, CatBoost 0.853, FFNN 0.747, DeepAR 0.747, N-BEATS 2.836, WaveNet 0.754, Transformer 0.746, DLinear 0.747,
N-HITS 0.748, TiDE 0.747 (forecastingdata.org results table, Carparts row); mean MAE and mean RMSE of TiDE 0.3918 and
0.7444, N-HITS 0.3925 and 0.7437 (files/Monash_Benchmarks.xlsx, sheets `mean_mae` and `mean_rmse`).

## Why it is elegant

Claimed pass for PR as published, scored by the independent judge (batch B, candidate B1, 7/14) from the sources alone
and re-checked here against the rubric's current anchors and gates. Changes: GOAL and BASE lowered from 1 to 0 (the
judged metric is $J$; the source reports proxies only); COST lowered from 2 to 1 (the anchor
needs one command with pinned dependencies; the source's pipeline asks for a manual download into `tsf_data` and
lists R package versions in a README table, "Using the exact same versions is not mandatory"); the PARAMS count
corrected from about 16 to 15 (the code fits `glm` with `+ 0`, so OLS without intercept; the judge's notes said glmnet
with an intercept); the BASE evidence extended with the source's results site; two red flags added from the code and
the data (rounding, imputed zeros).

The verified pass scores two cards: PR as published, comparable with this claimed card (BASE from PR with W-NB
against $C_{\tau^*}$ on $J$), and PQR-$\tau^*$, the case's method (BASE from C4, diagnostics under Protocol). PR's
BASE reads its interval of $\Delta$ by the rule of C4 under Results; when PR with W-NB is itself $C_{\tau^*}$, its
comparator is the rule with the next lowest validation pinball loss.

### Scorecard: pooled regression on 15 lags (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 0 | Squared error (Gaussian `glm`, `models/global_models.R`); the source reports MASE, MAE and RMSE only (Tables 6, 12, 14), which this case treats as proxies, and links none of them to the cost $J$; Kolassa's argument (absolute error rewards the median) is absent from the source. |
| THEORY | 1 | A global linear autoregression motivated in words, with Trapero et al. (2015) as the reference (Section 4, p. 20); the text notes PR improves "as the number of lags is increased" (p. 22). No assumption is checked on the car parts. |
| PARAMS | 1 | 15 coefficients against 64,176 pooled rows (2,674 series times 24 rows at the 39-month origin, Screen); each is a lag weight on mean-normalised demand. Fitted values and their stability are unreported. |
| READ | 1 | Lag weights are readable in principle; the source reports none, so no reader can see how the forecast moves with past demand. |
| BASE | 0 | The source reports no number on the judged cost $J$, and its baselines lack Croston, SBA, TSB, ADIDA and the zero forecast (red flag 1). On its proxies: Table 6, mean MASE: PR 0.755 against SES 0.897, Theta 0.914, ETS 0.925, ARIMA 0.926; Table 12, mean MAE 0.41 against 0.53 to 0.56; Table 14, mean RMSE 0.73 against 0.78 to 0.81; Table 13, median MAE 0.25 for both PR and Theta. The source's results site puts six global models (FFNN, DeepAR, Transformer, DLinear, N-HITS, TiDE) at 0.746 to 0.748 mean MASE, below PR by about 1 %, with no interval; the screen's proxy puts the standard error of such a difference near 1 % to 1.5 %, so PR ties them within noise. One origin. |
| COST | 1 | Public data (Zenodo, CC BY 4.0) and public R code (CC BY 4.0) that runs the car parts in a few calls (`experiments/fixed_horizon.R`, lines 154 to 178), minutes of CPU; a manual download step and no lockfile. |
| UNC | 0 | Point forecasts only. |

Score: 4 / 14 (29 %). Verdict: unverified (claimed pass; BASE is 0 for want of numbers on the judged cost). Flags: proxy-optimised.
Red flags: (1) weak baselines for intermittent demand: no Croston-type method and no zero forecast, the benchmark
that Teunter and Duncan (2009) and Snyder, Ord and Beaumont (2010) found best on per-period errors; (2) a single
12-month origin; (3) forecasts are rounded to integers for this dataset (`integer_conversion = TRUE` in every car
parts call), which sends every forecast below 0.5 to 0 and so moves all arms toward the median; (4) 165 series carry
37 to 39 imputed trailing zeros that are scored as demand (Screen); (5) the cluster at 0.747 suggests that the
all-zero forecast matches PR on mean MASE (tested as C2a).
Open checks: C1 to C6 below (BASE), the diagnostics under Protocol (THEORY, PARAMS, UNC), the one command of this
case's project (COST).

For contrast, before any run: PQR-$\tau^*$ is fitted on the decision's own scoring rule, which the rubric's GOAL
anchor 2 names (the pinball loss at the critical fractile); LightGBM-q scores PARAMS 0 (hundreds of trees on 22
features) and READ 0 (1 with post-hoc explanations).

### Verified pass (independent judge, 2026-12-17)

The judge's pass as delivered, with these rewordings for the writing rules: the headings moved one level down; the
line on the machine-load rule and the closing status line of the judge's message left out; "a rough bias correction,
not a rerun" written as "a rough bias correction made from the stored percentiles". The checks the judge asked for
follow under "Checks after the verified pass"; they leave the scores below as the judge set them.

**Scorecards: intermittent-demand-metric-decides (pass: verified, case-judge, independent of the plan, build and
run).**

Judged problem: order-up-to levels for 2,509 complete car parts (51 months) at lead time 1 month. The metric is
holding plus backorder cost J at τ* 0.8, 0.9 and 0.95 over months 29 to 51.
- **PQR trains on:** the pinball loss at τ* on direct two-month demand.
- **PR+NB trains on:** squared error on one-month demand, then a negative-binomial wrapper.
- **LGBM-Tweedie+NB trains on:** the Tweedie deviance, then the same wrapper.

I ran nothing. This is a read-only pass over the README, `results/metrics.json`, `e1.csv`, ablations A0, A3, A6,
A11, A12, and `e2.py`, `evaluate.py`, `bootstrap.py`, `pooled.py`, `gbm.py`, `inventory.py`, `wrappers.py`.

**Claimed row (from the write-up).** The write-up has one claimed card, for PR as published, scored 4/14: GOAL 0,
THEORY 1, PARAMS 1, READ 1, BASE 0, COST 1, UNC 0. For PQR it states only GOAL 2, from the identity before any run.
For PR+NB and LGBM-Tweedie+NB the claimed cells are "n/a (not scored before the run)".

#### Scorecard: PQR-τ*, the case's elegant solution (pass: verified)

| Code | Claimed | Verified | Evidence |
|---|---|---|---|
| GOAL | 2 (pre-run) | 1 | The training loss is $(b+h)\rho_{\tau^*}$ on two-month demand, and the judged metric is J. PQR's own cost equals the identity within 0.3, 0.5 and 0.6 % (`diagnostics.THEORY`), which supports 2. The plan's own condition for accepting the identity (overshoot at most 10 %) fails at 74 %, 75 % and 76 %. The ranking by pinball and the ranking by J disagree between rules at 0.9. PQR has pinball 0.369 and PR+NB 0.383, yet J is 211,807 against 202,295. LGBM-q has pinball 0.341 (11 % below PR+NB) at the same J (202,108 against 202,295). PR+NB's J sits 9.4 % below its pinball-implied cost (`cost_pinball_gap` 0.0936). I hesitated between 1 and 2 and took the lower. |
| THEORY | 2 (plan, if its checks pass) | 1 | The derivation uses Gneiting 2011 Thms 3.1 and 3.3 and Arrow-Harris-Marschak. The plan's three checks all fail. (i) Overshoot is 74 to 76 %. (ii) Calibration holds in 29 % of cells (0.2917). (iii) LGBM-q on the same 15 lags is 4.6 % and 14.1 % cheaper at 0.9 and 0.95 (A6: 202,003 against 211,807, and 278,953 against 324,848), so linearity fails. The assumptions were checked and the key ones fail on this data. |
| PARAMS | 2 (plan) | 1 | There are 15 coefficients per fit, 4 fits and 8 refits, on 32k to 88k rows. Each coefficient is a lag weight with a meaning. Σβ is stable within 5.4, 6.5 and 5.9 %. The widest 90 % bootstrap interval is 0.065 and 0.089 at 0.8 and 0.9 (pass) and 0.165 at 0.95 (fails the plan's 0.1 threshold). The plan's rule for 2 needs all three levels. |
| READ | n/a | 2 | `coefficients.csv` at origin 48 for PQR-0.9: weights 0.64, 0.50, 0.41, 0.35, down to 0.12 at lag 15, sum 4.50. The level reads as about 4.5 times the recent mean monthly demand. The sums are 2.50 at 0.8 and 7.06 at 0.95. PQR-0.5 is all 0, and PR sums to 0.57. An expert can predict the output from these, including the S = 0 after 15 empty months. |
| BASE | ≥1 (plan) | 0, gate | Pre-set rule (interval of Δ against the validation-chosen C_τ): 0.8 +1.1 % [-0.9, +3.5] (1); 0.9 +4.8 % [+1.4, +8.5] (0); 0.95 +19.6 % [+15.0, +24.9] (0). The worst level gives 0. Against the cheapest arm, LGBM-Tweedie+NB, the point gaps are +1.1 %, +10.4 % and +23.4 %; the A11 variant reports +12.6 % [+10.2, +15.0] at 0.9. The same C4 gaps hold across 3 LightGBM seeds (A12) and under A0 and A9. |
| COST | 2 (plan) | 1 | Public Zenodo data with sha256, pinned `uv.lock`, one `run --part base` after `uv sync` and fetch. Measured 402 s on a 16 vCPU pod. The laptop time is an inference (about 15 min on 8 idle cores), because the desktop was saturated. I took the lower score; one timed run on 8 idle cores would give 2. |
| UNC | 2 (plan, if calibration passes) | 1 | It gives quantiles, and coverage was checked on 57,707 held-out windows. The result is under-coverage: F≤ 0.746, 0.841, 0.904 against 0.8, 0.9, 0.95, and F< 0.654, 0.750, 0.807. The plan's pass test fails at all three levels. Of the 24 cells, 29 % pass. |

Score: 7 / 14 (50 %). Band: partly elegant. The BASE gate gives the verdict **simplification**. Flags: none from GOAL.

#### Scorecard: pooled regression plus negative-binomial rule, PR+NB (contrast, pass: verified)

| Code | Claimed (PR as published) | Verified | Evidence |
|---|---|---|---|
| GOAL | 0 | 1 | OLS on one-month demand, then the NB quantile. It is a forecast-then-decide pipeline, scored on J. |
| THEORY | 1 | 1 | Trapero 2015 for PR and Snyder-Ord-Beaumont Table 4 for the NB. A3 shows the cost depends on the wrapper at 0.9: Poisson 213,815, normal 202,473, empirical 219,691, pooled 249,601, against NB 202,295. |
| PARAMS | 1 | 1 | 15 coefficients plus a per-part variance from 12 in-sample months. No stability report for PR. |
| READ | 1 | 1 | Lag weights are in `coefficients.csv`. The level comes through the NB wrapper, and I took the lower score. |
| BASE | 0 | 0, gate | The case's card: 0.8 +0.7 % [-2.7, +4.2] (1); 0.9 +0.1 % [-4.2, +4.6] (1); 0.95 +6.4 % [+1.0, +12.4] (0). The worst level gives 0. |
| COST | 1 | 1 | As for PQR. |
| UNC | 0 | 1 | The NB gives a predictive distribution, and its coverage is not reported. |

Score: 6 / 14 (43 %). Verdict **simplification**. Claimed 4 / 14. The two gains (GOAL 0 to 1, UNC 0 to 1) come from
the NB wrapper and from scoring on J, which the published PR never had.

#### Scorecard: LightGBM Tweedie plus the same NB rule, LGBM-Tweedie+NB (contrast, the cheapest arm, pass: verified)

| Code | Claimed | Verified | Evidence |
|---|---|---|---|
| GOAL | n/a | 1 | Tweedie deviance, then the NB quantile, scored on J. |
| THEORY | n/a | 1 | A compound-Poisson-gamma loss and intermittency features (months since the last demand, share of demand months). No derivation and no assumption check. |
| PARAMS | n/a | 0 | 22 features. The one-month model has 15 leaves and 57 rounds (about 850 leaves), the two-month model 15 leaves and 50 rounds. Early stopping and `min_data_in_leaf` keep it in check. No effective degrees of freedom were reported. |
| READ | n/a | 0 | No explanation of any kind was produced. |
| BASE | n/a | 1 | J is lowest at every level: 132,490, 191,876, 263,294. At 0.8 it ties PQR, PR+NB and LGBM-q (-0.7 % against PR+NB, point values only). The 0.9 and 0.95 gaps to LGBM-q (-5.1 % and -3.0 %) have no interval in `results/`, so 2 is not shown at every level. The worst level gives 1. |
| COST | n/a | 1 | As above. The tuning is 30 random configurations per objective. |
| UNC | n/a | 1 | The NB variance comes from in-sample errors, which the README itself says understate uncertainty for flexible arms. No coverage was reported for this arm. |

Score: 5 / 14 (36 %). Verdict not elegant. There is no gate, since BASE is 1. It is the cheapest arm, but the least
readable.

**Ranking.** The cost order is LGBM-Tweedie+NB, then PR+NB (a tie with LGBM-q at 0.8 and 0.9), then PQR. The
elegance order is PQR (7), PR+NB (6), LGBM-Tweedie+NB (5). Only PQR and PR+NB are gated to simplification. (After the
rescore below, PR+NB and LGBM-Tweedie+NB share 6.)

#### The C3(b) interval and "three percentile intervals of square-root statistics"

**The cause holds, the count is two.** Values are from `metrics.json`, key `E2.claims`:

| Interval | Point | Percentile interval | Midpoint shift | Point inside? |
|---|---|---|---|---|
| C3(b) | +0.05359 | [+0.03832, +0.05211] | -0.0084 | no, 0.0015 above the top |
| C6 RMSSE | +0.00721 | [+0.00957, +0.02051] | +0.0079 | no, 0.0024 below the bottom |
| C5 RMSSE | +0.02383 | [+0.02330, +0.03805] | +0.0069 | yes, 0.0005 above the bottom |

The Limits line should read "two intervals exclude their point value (C3 b, C6 RMSSE), and C5 RMSSE sits on the lower
edge". No MASE or cost interval is affected. C3(a) (+0.1278 in [0.1159, 0.1395]) and C5 and C6 MASE all contain their
point.

**Mechanism.**
- `bootstrap.mean_of_series_means(root=True)` takes `sqrt` of each part's month-weighted mean of squared errors, then
  averages over parts. Resampling months gives an unbiased replicate of each part's MSE, so `sqrt` is biased downward
  by Jensen's inequality.
- That bias scales with the relative variance of the squared errors. It differs by arm, so a difference of two RMSSEs
  keeps the difference of the two biases.
- Zero minus PR shifts down. TSB minus PR shifts up. That is consistent with arm-dependent biases of opposite sign.
- Direct evidence: A0 with months fixed (parts only) gives C3(b) +0.0536 [+0.0502, +0.0572], centred on the point.

**Effect on readings.**
- **C3 stays contradicted.** Part (b) still lies above 0: the parts-only lower end is +0.050, and the reflected
  interval 2θ̂ − [q97.5, q2.5] is [+0.055, +0.069]. The contradiction comes from part (c), a linear total (-4.7 %
  [-7.2, -2.4]), which this does not touch.
- **C5 RMSSE** keeps its match: the reflected interval is [+0.0096, +0.0244].
- **C6 RMSSE loses its significance.** The reflected interval is [-0.0061, +0.0049], which straddles 0. "PR ahead of
  the four specialists on both" holds on MASE (+0.122 [+0.116, +0.129]) and only ties on RMSSE. C6 is an open question
  with no verdict, so the case verdict is unchanged. The sentence "every sign is unchanged" in Limits should become
  "every point sign is unchanged; C6 RMSSE is a tie under a bias-corrected interval".
- The reflected interval is a rough bias correction made from the stored percentiles.

#### Red flags in the code and write-up

1. **Comparator choice.** Validation pinball chose LGBM-q as C_τ at 0.9 and 0.95, while LGBM-Tweedie+NB is cheapest on
   test. The base run reports PQR against the cheapest arm only as points. The only interval is A11's rounded variant.
   This understates the loss, so it works against the case. Add the interval.
2. **Cause of the pinball and cost reversal.** The Lessons attribute it to PQR departing from the identity. PQR's own
   gap is 0.5 %, and the departure sits in PR+NB's cost (9.4 % below its pinball-implied value). The sentence
   "overshoot in 32 % to 76 % ... for these two rules" mixes in LGBM-Tweedie's 32 %. For the two rules it is 44 % and
   75 %.
3. **Level asymmetry.** NB rules give integer levels and PQR gives fractional levels. Rounding PQR up costs it 12.6 %
   (A11). The fractional drift creates the 75 % overshoot.
4. **Unit-summed cost.** A10 divides each part's cost by its mean demand, and C3(c) becomes +0.0 % [-2.8, +2.5]
   (partial). The case discloses the equal-weight choice; the verdict depends on it for C3(c).
5. **Leakage scan.** No leakage found. Features use months before the target. Normalisation uses months up to the
   origin. Tuning stops at month 20 with validation targets up to month 27. Each rule starts with its own S_27 as free
   stock, and the cost starts at month 29.
6. **Simulator test.** The strict xfail records that PQR costs 24.5 % more than a latent-state oracle (planned bound
   10 %). It is disclosed.
7. **ETS cell.** The one C1 miss (0.9627 against 0.925 ± 0.020) is disclosed.
8. **Cherry-picking and baseline strength.** Neither flag applies. The baselines are tuned, with a zero forecast,
   Croston, SBA, TSB, ADIDA, LightGBM-q and Empirical. The runs use 3 seeds and 24 monthly origins, and the evidence
   is out of sample.
9. **Hidden capacity.** None in PQR beyond the per-part means μ_i, one per part.

Open checks:
- **GOAL (PQR):** report signed J − (b+h)Σρ per rule. Fit one scalar level multiplier on simulated J. If the
  multiplier is near 1 and ranks match, GOAL becomes 2.
- **COST:** one timed `run --part base` on 8 idle cores raises COST to 2 if it stays under an hour.
- **Bootstrap:** run C3(b), C5 and C6 with `mode="parts"` and a bias-corrected interval; this takes seconds from
  `base.pkl`.
- **BASE (Tweedie card):** add intervals for LGBM-Tweedie+NB against LGBM-q and PR+NB at 0.9 and 0.95.

**Verdict:** the case is not reproduced, and PQR scores 7/14 (50 %) with BASE 0, so by the gate it is a
simplification. The metric-decides lesson holds (the zero forecast leads MASE and MAE and is last on RMSSE; the cost
ranking differs from every proxy), but the pooled linear quantile fit does not win the decision.
**Weakest evidence:** GOAL for PQR, because the cost-induced identity holds for PQR's own J (0.5 % gap) but fails for
the rules it is compared against, so pinball and cost rank rules differently.
**Settling check:** a signed per-rule gap J − (b+h)Σρ, plus a one-parameter level fit on simulated J, from the cached
forecasts.

#### Checks after the verified pass

Run from the base run's cache with `run --part checks --workers 2` (desktop, 2 threads, 4 s, 6 s with start-up;
`results/checks.json`). They leave the judge's scores as set; whether they bear on GOAL or BASE is the judge's call.
The COST timing (one `run --part base` on 8 idle cores) is left open: the desktop is shared.

**Bootstrap of the point-metric differences** (2,260 scaled parts, months 28 to 51, $B$ = 2,000, seed 2026). The
basic interval is $2\hat\theta - [q_{97.5}, q_{2.5}]$, centred on the bias-corrected estimate
$2\hat\theta - \overline{\theta^*}$; bias is $\overline{\theta^*} - \hat\theta$ under two-way resampling.

| Difference | Point | Two-way percentile | Two-way basic | Bias | Parts-only percentile |
|---|---|---|---|---|---|
| C3(a): MASE, PR minus PQR-0.5 | +0.1278 | [+0.1159, +0.1395] | [+0.1162, +0.1397] | -0.0002 | [+0.1200, +0.1354] |
| C3(b): RMSSE, PQR-0.5 minus PR | +0.0536 | [+0.0383, +0.0521] | [+0.0551, +0.0689] | -0.0078 | [+0.0502, +0.0572] |
| C5: MASE, Theta minus PR | +0.1092 | [+0.0983, +0.1209] | [+0.0975, +0.1201] | -0.0001 | [+0.1011, +0.1181] |
| C5: RMSSE, Theta minus PR | +0.0238 | [+0.0233, +0.0381] | [+0.0096, +0.0244] | +0.0065 | [+0.0212, +0.0266] |
| C6: MASE, TSB minus PR | +0.1222 | [+0.1157, +0.1290] | [+0.1154, +0.1286] | -0.0001 | [+0.1178, +0.1268] |
| C6: RMSSE, TSB minus PR | +0.0072 | [+0.0096, +0.0205] | [-0.0061, +0.0049] | +0.0074 | [+0.0057, +0.0087] |

With months fixed the bias of every row is at most 0.0001 and every parts-only interval contains its point, which
confirms the judge's mechanism. The basic intervals match the judge's reflected intervals. Readings: C3(b) and C5 RMSSE stay
above 0 on every interval; C6 RMSSE lies above 0 with months fixed and straddles 0 under the two-way basic interval,
the case's resampling, so it reads as a tie. The basic interval of C3(b) leaves out its point too, since its bias
(0.0078) exceeds the interval's half-width (0.0069). No claim's reading changes.

**Cost against the pinball-implied cost, and one level multiplier.** For each rule, the signed gap
$(J - (b+h)\sum\rho)/J$ on the same windows, and the multipliers $k_J$ and $k_\rho$ that minimise $J(kS)$ and
$(b+h)\sum\rho(kS)$ over $k$ from 0.50 to 2.00 in steps of 0.02, fitted on the test months themselves (a diagnostic of
the identity; no rule uses it). Levels at 0.8 / 0.9 / 0.95:

| Rule | Signed gap | $k_J$ | $k_\rho$ | $J(k_J S)$ against $J(S)$ |
|---|---|---|---|---|
| PQR | +0.3 % / -0.5 % / +0.6 % | 0.90 / 0.82 / 0.72 | 1.20 / 1.06 / 0.96 | -0.4 % / -2.8 % / -6.8 % |
| PR+NB | -5.7 % / -9.4 % / -8.8 % | 1.00 / 1.00 / 1.00 | 1.50 / 1.34 / 1.24 | 0 |
| LGBM-Tweedie+NB | +3.5 % / +1.5 % / +0.5 % | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0 |
| LGBM-q | +4.0 % / +2.5 % / +2.8 % | 0.86 / 0.94 / 0.92 | 0.98 / 1.00 / 1.02 | -1.2 % / -0.5 % / -0.6 % |

The other W-NB rules have signed gaps from -5.2 % (ETS+NB at 0.95) to +9.0 % (SES+NB at 0.8). No optimum sits on
the edge of the grid. Readings:
- PQR's own cost equals its pinball-implied cost within 0.6 %, yet the level that minimises $J$ sits 0.24 to 0.30
  below the level that minimises the pinball loss, at every service level: the two losses agree in value at $k = 1$
  and pull the level apart at the margin. PQR's $k_J$ is near 1 at 0.8 only. Even at its $k_J$, fitted on the test
  months, PQR-0.9 costs 205,801 and PQR-0.95 302,892, above LGBM-Tweedie+NB at $k = 1$ (191,876 and 263,294).
- PR+NB's levels are low for the pinball loss ($k_\rho$ 1.24 to 1.50), and its cost sits 5.7 % to 9.4 % below what
  that pinball loss implies. [INFERENCE] The overshoot months (32 %, 44 %, 45 %) carry stock above its levels, which
  offsets their shortfall.
- For the W-NB rules, $kS$ with $k \ne 1$ moves integer levels off the integers, where each part's cost has a kink with
  integer demand; $k_J = 1$ for those rules partly reflects that kink.
- Ranks over the 13 rules at $k = 1$: Kendall correlation between the order by $J$ and the order by pinball 0.62,
  0.82 and 0.82 (`results/secondary.json`). LGBM-Tweedie+NB leads both orders at every level. PQR is 3rd by $J$ and
  4th by pinball at 0.8, 4th on both at 0.9, 11th on both at 0.95; PR+NB is 2nd, 3rd and 4th by $J$ and 9th, 9th and
  7th by pinball. With each rule at its own $k_J$, the order at 0.9 and 0.95 keeps the same first four, and at 0.8
  TSB+NB moves first (131,796).

**Cost intervals** ($\Delta = [J(\text{rule}) - J(\text{comparator})]/J(\text{comparator})$, two-way bootstrap,
readings with $m$ = 5 %, BASE by the pre-set rule):

| $\tau^*$ | LGBM-Tweedie+NB against LGBM-q | LGBM-Tweedie+NB against PR+NB | PQR against the cheapest rule (LGBM-Tweedie+NB) |
|---|---|---|---|
| 0.8 | -1.2 % [-2.0 %, -0.4 %], superior, 2 | -0.7 % [-4.1 %, +2.8 %], non-inferior, 1 | +1.1 % [-0.9 %, +3.5 %], non-inferior, 1 |
| 0.9 | -5.1 % [-6.2 %, -4.0 %], superior, 2 | -5.2 % [-8.7 %, -1.5 %], superior, 2 | +10.4 % [+7.5 %, +13.4 %], contradicted, 0 |
| 0.95 | -3.0 % [-4.8 %, -1.1 %], superior, 2 | -8.9 % [-12.4 %, -5.4 %], superior, 2 | +23.4 % [+19.8 %, +27.3 %], contradicted, 0 |

The cheapest rule is picked on the test cost (LGBM-Tweedie+NB at every level), a choice made after the fact; at 0.8 it
is also the validation-chosen $C_{0.8}$, so that cell repeats C4. LGBM-Tweedie+NB is cheaper than LGBM-q at every
level with the whole interval below 0, and cheaper than PR+NB at 0.9 and 0.95; at 0.8 the three rules tie.

#### Rescore after the checks (independent judge, 2026-12-17)

The judge read `results/checks.json` and the part above and ran nothing. One row changes:

| Card | Row | Was | Now | Evidence |
|---|---|---|---|---|
| LGBM-Tweedie+NB | BASE | 1 | 2 | `intervals`, Δ against LGBM-q: -1.2 % [-2.0, -0.4], -5.1 % [-6.2, -4.0], -3.0 % [-4.8, -1.1]. Against PR+NB: -0.7 % [-4.1, +2.8] at 0.8 (tie), -5.2 % [-8.7, -1.5] at 0.9, -8.9 % [-12.4, -5.4] at 0.95. The worst level (0.8) is non-inferior against PR+NB and superior against LGBM-q. |

Caveat: the rule was chosen as cheapest on the test cost, after the fact. Its cost is also validation-best at 0.8, and
it beats LGBM-q on cost at every level. That is a selection effect on the intervals, so BASE 2 is marked as
conditional on that choice. GOAL for this card stays 1: its signed gap is +3.5, +1.5 and +0.5 %, and
$k_J = k_\rho = 1.00$ at every level, so the identity holds for it, and it is still forecast-then-decide, which the
rubric caps at 1.

The other rows stay. PQR's GOAL stays 1: the identity holds in value at $k = 1$, the two losses disagree at the
margin ($k_J$ near 1 only at 0.8), and the gap check places the departure in PR+NB's cost. PQR's BASE stays 0 with
the gate (against the cheapest rule: 1, 0, 0). PR+NB's BASE stays 0. The judge confirms that C6 RMSSE is a tie and
that the basic interval of C3(b) leaves out its point (+0.0536 below [+0.0551, +0.0689]).

| Card | Claimed | Verified before | Verified now | Verdict |
|---|---|---|---|---|
| PQR-τ* | GOAL 2 only (pre-run) | 7/14 (50 %) | 7/14 (50 %) | simplification (BASE 0 gate) |
| PR+NB | 4/14 for PR as published | 6/14 (43 %) | 6/14 (43 %) | simplification (BASE 0 gate) |
| LGBM-Tweedie+NB | n/a | 5/14 (36 %) | 6/14 (43 %), BASE 2 conditional on the after-the-fact comparator | partly elegant (no gate) |

## Results

Tolerances, margins and readings were fixed before any model was run (Plan changes, under Reproduction); every
reproduced number comes from `run --part base` on the pod (`results/metrics.json`, keys `E1`, `E1S`, `E2.claims`).
Three experiments (Protocol): E1 replicates the source's single origin, E1-S replicates the zero-forecast result of
Snyder, Ord and Beaumont on the same parts, E2 is the rolling test. Intervals are two-way pigeonhole bootstrap 95 %
intervals (2,000 resamples).

**Claims.**
- **C1, the source's table.** On the source's protocol (zeros-imputed file, months 1 to 39 for training, 12-month
  forecasts of months 40 to 51, integer rounding), PR, SES, Theta and ETS reach the 16 published cells below, and PR
  ranks first among the four on mean MASE, mean MAE and mean RMSE (Tables 6, 7, 12, 14).
- **C2, the zero forecast wins the absolute-error metrics.**
  - C2a (E1): the all-zero forecast scores a mean MASE between 0.740 and 0.755 on the source's protocol, at or below
    PR's published 0.755 and within 0.007 of the cluster at 0.746 to 0.748. The case's own prediction, from Kolassa's
    argument and the results site.
  - C2b (E1-S): on the 1,046 parts and the 45/6 split of Snyder, Ord and Beaumont, the zero forecast improves on the
    static mean by $R = 100(\log M_{\text{mean}} - \log M_{\text{zero}}) = 68.4$ for multi-step MASE and 26.8 for the
    MASE of six-month lead-time demand (their Eq. 8 and Table 4, p. 34; MASE averaged over series before the log).
  - C2c (E2): on the highly intermittent parts $H$ (share of zero months above 0.5 in months 1 to 27; 1,782 complete
    series with a positive scale), the zero forecast is non-inferior on mean MASE to the non-zero point arm (SES,
    Theta, ETS, Croston, SBA, TSB, ADIDA, PR, PQR-0.5, LightGBM-Tweedie) with the lowest mean MASE on the parts in $H$
    over the validation window.
- **C3, key claim: the loss decides the winner inside one model structure** (E2). With inputs, pooling and
  normalisation fixed, (a) the median fit PQR-0.5 beats the mean fit PR on mean MASE, (b) PR beats PQR-0.5 on mean
  RMSSE, and (c) the quantile fit PQR-0.9 beats PR with the W-NB wrapper on the cost $J_{0.9}$.
- **C4, the decision model holds its own** (E2, decides the verified BASE). PQR-$\tau^*$ is at least non-inferior on
  $J_{\tau^*}$ to the strongest competitor $C_{\tau^*}$, the decision rule with the lowest validation pinball loss at
  $\tau^*$ among LightGBM-q, Empirical and every non-zero point arm with W-NB, at each $\tau^* \in \{0.8, 0.9, 0.95\}$.
- **C5, the source's claim out of the single origin** (E2). PR beats the best of SES, Theta and ETS (chosen on
  validation MASE) on mean MASE and on mean RMSSE.
- **C6, PR against the intermittent specialists** (E2, open question, no source claim). PR against the best of
  Croston, SBA, TSB and ADIDA (chosen on validation RMSSE) on mean RMSSE and mean MASE; reported with a reading.

**Statistics and how units are combined.**
- Per-series metrics are averaged over series with weight 1 (the source's mean), with the median beside them. Cost is
  summed over parts and months (units of $h$). Paired differences use the same parts and months for both arms.
- E2 scoring sets: the 2,509 complete series (the 165 series with imputed months have no observed test month); scaled
  metrics on the 2,260 of them with $s_i > 0$; one-month targets in months 28 to 51 (24 months); two-month targets and
  cost at origins 27 to 49, cost months 29 to 51 (23 months).
- Uncertainty: a two-way pigeonhole bootstrap (Owen 2007) that resamples parts and months independently (2,000
  resamples, weights applied to the part-by-month score arrays, statistic recomputed, percentile 95 % interval);
  two-month and cost scores are assigned to the first month of their window. Sensitivities: parts only, and quarters
  in place of months (8 clusters). Owen (2007, abstract) shows that resampling rows and columns separately gives a
  mean-consistent variance in crossed, unbalanced random-effects models.
- Readings with a margin $m$ (relative to the comparator's level): **superior** when the whole interval lies on the
  favourable side of 0; **non-inferior** when the unfavourable end lies within $m$; **inconclusive** when the interval
  contains $m$; **contradicted** when it lies entirely beyond $m$. Margins set now: $m = 5\,\%$ for C2c and C4.
- C3 reading: match when the three intervals of (a) $\overline{\mathrm{MASE}}(\mathrm{PR}) -
  \overline{\mathrm{MASE}}(\mathrm{PQR\text{-}0.5})$, (b) $\overline{\mathrm{RMSSE}}(\mathrm{PQR\text{-}0.5}) -
  \overline{\mathrm{RMSSE}}(\mathrm{PR})$ and (c) $[J_{0.9}(\mathrm{PR{+}NB}) - J_{0.9}(\mathrm{PQR\text{-}0.9})]/
  J_{0.9}(\mathrm{PR{+}NB})$ all lie above 0; partial when two of three do and none lies below 0; contradicted when
  any lies below 0 (the mismatched loss wins beyond noise). Parts (c) at 0.8 and 0.95, and (a) with the zero forecast
  in place of PQR-0.5, are reported beside it.
- C4 reading per $\tau^*$ with $\Delta = [J(\mathrm{PQR}) - J(C_{\tau^*})]/J(C_{\tau^*})$ and $m = 5\,\%$; match
  when superior or non-inferior at all three levels. Verified BASE from the worst of the three levels, reading the
  interval of $\Delta$ against 0 as the rubric does: interval below 0 (PQR cheaper beyond noise) 2; interval
  containing 0, 1; interval above 0 (PQR costs more beyond noise) 0, with the gate. The margin $m$ decides C4's match
  only.
- C5: match when both intervals of [metric(best of SES, Theta, ETS) minus metric(PR)] lie above 0; contradicted when
  either lies below 0.
- Power, from the screen's proxy (two reference forecasts that are none of the arms, naive and a 12-month moving
  average, scored on months 16 to 27): the per-series SD of paired MASE differences was 0.347, a part-dimension
  standard error of 1.0 % of the level over 12 months and 1,738 parts; the SD of the monthly mean difference was
  0.053, 1.3 % of the level over 24 months. The combined standard error is about 1.5 % of the level for two forecasts
  that differ that much, so a 95 % interval resolves differences of about 3 %. For the pinball loss at 0.9 the part
  dimension gave 1.9 % of the total over 11 origins and the month dimension about 1.2 % over 23 months. Arms closer
  to each other than naive and moving average have smaller paired SDs [INFERENCE]. With a 95 % half-width near 3 %,
  two equal arms read non-inferior at one level with probability about 0.9 at $m = 5\,\%$ (0.5 at 3 %). With a 2 %
  standard error (an upper value for close arms), C3(c) detects a relative cost gap of about 4 % at power 0.5 and
  5.6 % at power 0.8.

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1 | 16 cells: mean and median MASE, mean MAE, mean RMSE of PR, SES, Theta, ETS (sub-table below) | Tables 6, 7, 12, 14 (pp. 22 to 26) | 15 of 16 cells within tolerance (the miss: ETS mean MASE 0.963); PR first of the four on mean MASE (0.755), MAE (0.407) and RMSE (0.729) | at least 13 of 16 cells within tolerance, and PR first of the four on mean MASE, MAE and RMSE | match |
| C2a | mean MASE of the zero forecast, E1 | case's prediction: 0.747 (results site cluster), at most PR's 0.755 | 0.7464 (mean MAE 0.3913 and mean RMSE 0.7445, against TiDE's 0.3918 and 0.7444 in the source's spreadsheet) | 0.740 to 0.755 | match |
| C2b | $R$, zero against static mean, multi-step MASE, 1,046 parts, months 46 to 51 | 68.4 (Snyder, Ord, Beaumont, Table 4) | 68.40 ($M_{\text{zero}}$ 0.4148, $M_{\text{mean}}$ 0.8221) | 66.4 to 70.4 | match |
| C2b, LTD | $R$, MASE of six-month lead-time demand | 26.8 (Table 4) | 26.77 | 21.8 to 31.8 (definition read from the text, see Protocol) | match |
| C2c | MASE(zero) minus MASE(non-zero point arm best on validation MASE in $H$), parts in $H$, E2 | median argument (Kolassa 2020; Hewamalage et al. 2023, Section 6.2.7) | comparator chosen on validation: PQR-0.5, whose 15 coefficients are 0 at every refit, so it is the zero forecast: 0.0 % [0.0 %, 0.0 %], non-inferior; with the next arm, PR: -19.8 % [-22.1 %, -17.4 %], superior | upper end of the 95 % interval below 5 % of the comparator's MASE | match |
| C3 (key) | (a) MASE(PR) minus MASE(PQR-0.5); (b) RMSSE(PQR-0.5) minus RMSSE(PR); (c) relative $J_{0.9}$ gap PR+NB to PQR-0.9 | the functional each loss elicits (Gneiting 2011, Theorems 3.1, 3.3) | (a) +0.128 [+0.116, +0.139]; (b) +0.054 [+0.038, +0.052]; (c) -4.7 % [-7.2 %, -2.4 %]: PQR-0.9 costs more (211,807 against 202,295) | all three 95 % intervals above 0 | contradicted |
| C4, 0.8 | $[J(\mathrm{PQR}) - J(C)]/J(C)$ at $\tau^* = 0.8$ | case's claim | +1.1 % [-0.9 %, +3.5 %] against LGBM-Tweedie+NB: non-inferior | superior or non-inferior ($m$ = 5 %) | match |
| C4, 0.9 | same at 0.9 | case's claim | +4.8 % [+1.4 %, +8.5 %] against LGBM-q: inconclusive | superior or non-inferior ($m$ = 5 %) | no match |
| C4, 0.95 | same at 0.95 | case's claim | +19.6 % [+15.0 %, +24.9 %] against LGBM-q: contradicted | superior or non-inferior ($m$ = 5 %) | no match |
| C5 | MASE and RMSSE, best of SES, Theta, ETS minus PR, E2 | PR "better ... across intermittent datasets such as car parts" (p. 22) | Theta chosen; MASE +0.109 [+0.098, +0.121], RMSSE +0.024 [+0.023, +0.038] | both intervals above 0 | match |
| C6 | RMSSE and MASE, best of Croston, SBA, TSB, ADIDA minus PR, E2 | none (open) | TSB chosen; RMSSE +0.007 [+0.010, +0.021], MASE +0.122 [+0.116, +0.129]: PR ahead of the four specialists on MASE; on RMSSE a tie under the bias-corrected interval [-0.006, +0.005] ("Checks after the verified pass") | reported with its reading | n/a |

C1 cells (source's value $\pm$ tolerance, then the reproduced value; tolerances absolute, wider for the arms whose R
implementation the port can only approach; PR's code is specified line by line; `results/e1.csv`):

| Arm | Mean MASE (Table 6) | Median MASE (Table 7) | Mean MAE (Table 12) | Mean RMSE (Table 14) |
|---|---|---|---|---|
| PR | 0.755 $\pm$ 0.005: 0.7547 | 0.375 $\pm$ 0.010: 0.3750 | 0.41 $\pm$ 0.010: 0.4068 | 0.73 $\pm$ 0.010: 0.7288 |
| SES | 0.897 $\pm$ 0.020: 0.8901 | 0.562 $\pm$ 0.030: 0.5625 | 0.55 $\pm$ 0.020: 0.5433 | 0.78 $\pm$ 0.020: 0.7786 |
| Theta | 0.914 $\pm$ 0.040: 0.8977 | 0.482 $\pm$ 0.050: 0.4737 | 0.53 $\pm$ 0.030: 0.5196 | 0.78 $\pm$ 0.030: 0.7746 |
| ETS | 0.925 $\pm$ 0.020: **0.9627 (miss)** | 0.562 $\pm$ 0.030: 0.5625 | 0.56 $\pm$ 0.020: 0.5797 | 0.80 $\pm$ 0.020: 0.8159 |

Beside them in E1 (same protocol, rounded; mean MASE): zero forecast 0.746, PQR-0.5 0.746 (its coefficients are all
0), ADIDA 0.830, TSB 0.838, Theta with the master-branch rule 0.883, SBA 0.982, Croston 1.072. The source's rule
drops the same 16 series from every arm's MASE: the 16 without demand in months 1 to 39, whose lag-12 and lag-1 scales
are both 0. Seasonal-naive fallbacks: none in any arm. Negative forecasts kept as the source keeps them: Theta 6,926,
ETS 2,199 of 32,088 values.

**Verdict: not-reproduced.** The replication targets hold (C1 15 of 16 cells, C2a, C2b on both definitions), C2c,
C5 and the parts (a) and (b) of the key claim match, and C3 is contradicted at its part (c): the quantile fit
PQR-0.9 costs 4.7 % more than PR with the W-NB wrapper, an interval entirely below 0. C4 matches at 0.8 only.

Secondary, reported without bearing on the verdict (`results/metrics.json`, `results/e2_point.csv`,
`results/e2_decisions.csv`, `results/secondary.json`; one-month pinball left out, since every quantile arm forecasts
two-month demand):

| E2 point arm (test, months 28 to 51) | Mean MASE | Median MASE | Mean RMSSE | Mean MAE | Mean RMSE |
|---|---|---|---|---|---|
| Zero (and PQR-0.5, identical) | **0.563** | **0.379** | 0.694 | **0.445** | 0.917 |
| PR | 0.691 | 0.493 | **0.641** | 0.524 | **0.837** |
| TSB | 0.813 | 0.599 | 0.648 | 0.605 | 0.847 |
| LGBM-Tweedie | 0.894 | 0.611 | 0.649 | 0.603 | 0.837 |
| ADIDA | 0.800 | 0.606 | 0.653 | 0.595 | 0.855 |
| Theta | 0.800 | 0.563 | 0.665 | 0.606 | 0.872 |
| SES | 0.843 | 0.636 | 0.670 | 0.633 | 0.879 |
| ETS | 0.852 | 0.636 | 0.677 | 0.637 | 0.890 |
| SBA | 0.883 | 0.641 | 0.677 | 0.625 | 0.878 |
| Croston | 0.946 | 0.695 | 0.694 | 0.664 | 0.900 |

| Decision rule | $J_{0.8}$ | $J_{0.9}$ | $J_{0.95}$ | Pinball at 0.9 (units per window) | Overshoot months, 0.9 |
|---|---|---|---|---|---|
| LGBM-Tweedie+NB | **132,490** | **191,876** | **263,294** | **0.328** | 32 % |
| LGBM-q | 134,146 | 202,108 | 271,562 | 0.341 | 69 % |
| PR+NB | 133,409 | 202,295 | 289,037 | 0.383 | 44 % |
| PQR | 133,979 | 211,807 | 324,848 | 0.369 | 75 % |
| TSB+NB | 138,487 | 225,525 | 283,779 | 0.388 | 13 % |
| SES+NB | 147,704 | 214,674 | 295,620 | 0.360 | 38 % |
| Empirical | 156,351 | 235,490 | 331,514 | 0.403 | 10 % |
| Zero | 205,936 | 463,356 | 978,196 | 0.803 | 0 % |

Cost $J$ in units of $h$ over 2,509 parts and months 29 to 51; the other rules (Theta, ETS, ADIDA, Croston and SBA
with W-NB) lie between 143,593 and 152,516 at 0.8, 219,514 and 225,189 at 0.9, 301,122 and 317,263 at 0.95.
Rankings: MASE puts the zero forecast first and RMSSE puts it last; the Kendall rank correlation of the ten point arms
between mean MASE and mean RMSSE is 0.24, and between a point arm's mean MASE and the cost of its W-NB rule 0.17,
0.06 and -0.11 at the three levels (0.61, 0.17 and 0.22 for RMSSE). By SBC class (months 1 to 27) the order at 0.9 is
LGBM-Tweedie+NB, then PR+NB, then LGBM-q and PQR for the 1,739 intermittent parts, and LGBM-Tweedie+NB, LGBM-q, PR+NB,
PQR for the 567 others; the zero forecast has the lowest mean MASE in every class and PR the lower RMSSE. By test year:
ablation A13.

**Inputs for the verified scorecard** (thresholds fixed in the plan; `results/metrics.json`, key `diagnostics`;
scoring itself is the judge's pass):
- UNC, calibration of PQR-$\tau^*$ on 57,707 two-month windows: $F_\le$ = 0.746, 0.841, 0.904 and $F_<$ = 0.654,
  0.750, 0.807 at $\tau^*$ = 0.8, 0.9, 0.95: below $\tau^*$ at every level; 29 % of the 24 cells pass. Fails. Part of
  it is structural: 10.9 % of the windows follow 15 months without demand, where a linear rule without intercept sets
  $S = 0$ whatever $\tau^*$ (covered in 83.9 % of them); in sample at origin 48 the fit already covers 0.766, 0.854,
  0.909, since a quantile regression without intercept is calibrated only in the lag-weighted sense. LightGBM-q
  covers 0.827, 0.913, 0.953.
- THEORY: (i) overshoot in 74 %, 75 % and 76 % of part-months (threshold 10 %), with $|J - (b+h)\sum\rho|/J$ of
  0.3 %, 0.5 % and 0.6 % (threshold 5 %): fails on overshoot, which here comes from the fractional level moving down
  by small amounts nearly every month; (ii) the cell calibration fails; (iii) LightGBM-q on the same 15 lags (A6)
  costs 1.1 % more than PQR at 0.8 and 4.6 % and 14.1 % less at 0.9 and 0.95 (threshold 3 %): fails.
- PARAMS: $\sum_k\hat\beta_k$ across the 8 refits within 5.4 %, 6.5 % and 5.9 % of its mean (passes); widest 90 %
  bootstrap interval of a coefficient 0.065, 0.089 and 0.165 (threshold 0.1): fails at 0.95. statsmodels `QuantReg`
  met the $10^{-4}$ objective tolerance in all 600 bootstrap refits (largest gap $4.4 \times 10^{-7}$), so no refit fell
  back to HiGHS.
- READ: `results/coefficients.csv` and `results/coefficients.png`. At origin 48, PQR-0.9 weighs the last month 0.64,
  then 0.50, 0.41, 0.35 and down to 0.12 at lag 15, sum 4.50: the level is about 4.5 times the part's recent mean
  monthly demand; the sums are 2.50 at 0.8 and 7.06 at 0.95. PR's weights sum to 0.57, so its forecast decays toward 0
  through every gap; PQR-0.5 is 0 on every lag.
- BASE: PQR-$\tau^*$ card 0 (the interval of $\Delta$ lies above 0 at 0.9 and 0.95), with the gate. PR card (PR with
  W-NB against $C_{\tau^*}$): +0.7 % [-2.7 %, +4.2 %] at 0.8, +0.1 % [-4.2 %, +4.6 %] at 0.9, +6.4 % [+1.0 %, +12.4 %]
  at 0.95 against the same comparators, so 0.

C3 has four states: match (three intervals above 0), partial (two above, none below), inconclusive (at most one above,
none below), contradicted (any below). Verdict rule: `reproduced` when C1, C2a, C2b (multi-step), C3 and C4 all match;
`not-reproduced` when C3 is contradicted or no target matches; `partly-reproduced` otherwise (C3 partial or
inconclusive, or C3 matching while a replication target or C4 misses).

## Reproduction

Status: not-reproduced (2026-12-17). The plan below ran as written apart from the choices listed under "Limits and
open checks". Code in `src/intermittent_demand_metric_decides/` (modules under "Project and commands"), tests in
`tests/`, the pod script in `pod/`, outputs in `results/` (`metrics.json`, `e1.csv`, `e2_point.csv`,
`e2_decisions.csv`, `coefficients.csv`, two figures, `secondary.json`, `checks.json`, `ablations/a0.json` to `a13.json`, and
`pod/` with the pod's status files and the base log).

### Commands run

The desktop that holds the repository was saturated by other jobs (load 100 %), so every full run went to a rented
CPU pod on the Lead's order: RunPod cpu5c, 16 vCPU, Ubuntu with Linux 6.8.0, Python 3.12.3 (`results/metrics.json`,
key `hardware`; the CPU model was left unrecorded), uv 0.12.12, all libraries pinned in `uv.lock` (numpy 2.5.5,
pandas 2.3.3, scipy 1.18.1, statsforecast 2.1.1, lightgbm 4.7.0, scikit-learn 1.10.0, statsmodels 0.15.0). Local
times are upper bounds on a loaded machine (AMD Ryzen 7 7700, Windows 11).

| Command (from this folder) | Where | Wall time | Result |
|---|---|---|---|
| `bash pod/run_on_pod.sh` (uv sync, fetch, then base and a0 to a13 with 16 workers) | pod | 402 s for base, 325 s for the 14 ablations; about 13.5 min with setup | `results/`, every part `done rc=0` (`results/pod/*.status`) |
| `run --part base --workers 16` | pod | 402 s: E1 and E1-S 8 s, E2 arms 93 s (local arms 52 s, PQR 12 s, LightGBM 19 s), claims 1 s, diagnostics 295 s (PARAMS bootstrap 166 s, solver check 129 s) | `results/metrics.json` and the CSV and PNG files |
| `run --part a0` ... `a13` | pod | a0 3 s, a1 4 s, a2 38 s, a3 3 s, a4 21 s, a5 47 s, a6 33 s, a7 2 s, a8 80 s, a9 63 s, a10 2 s, a11 2 s, a12 24 s, a13 3 s | `results/ablations/` |
| `run --part secondary --workers 2` | desktop, 2 threads | 6 s | `results/secondary.json` (rescoring from the base run's cache) |
| `run --part checks --workers 2` | desktop, 2 threads | 4 s (6 s with start-up) | `results/checks.json` (the checks after the verified pass, from the same cache) |
| `uv run pytest` | desktop, 2 threads | 55 s | 18 passed, 1 xfailed (the planned 10 % oracle bound; Limits) |
| `run --part base --smoke --workers 4`, then every ablation with `--smoke` | desktop | 452 s and 985 s | code check on every 8th part; outputs discarded |
| `SMOKE=1 PARTS="a10 a11" bash pod/run_on_pod.sh`, run twice | desktop | 45 s and 123 s, then both parts skipped | dry run of the pod script's status, resume and archive steps |

COST: the one command `run --part base` takes 402 s on 16 vCPU; its work is about 1.8 vCPU-hours at most, so about 15
minutes on 8 idle cores [INFERENCE: untimed, the desktop was saturated].

### Data

Two files from the Monash archive on Zenodo, both CC BY 4.0 (licence field of the Zenodo API records, read on
2026-12-16; the code repository carries the same licence). The fetch script downloads both into `data/`, checks each
sha256 and unzips.

| File | Record | Bytes | sha256 | md5 (equals Zenodo's) | Use |
|---|---|---|---|---|---|
| `car_parts_dataset_without_missing_values.zip` | [4656021](https://zenodo.org/records/4656021) | 39,609 | `a0b1e87e2329098837e5cfd020e16a36e30efa9a29a1fae8d1bd3603dfefcfea` | `59849a426b797fd5b89f7890fa35ae18` | model input (the source's file) |
| `car_parts_dataset_with_missing_values.zip` | [4656022](https://zenodo.org/records/4656022) | 39,656 | `80557703397c7dca6c007bd28930b0e213e529f428afd02e5af87804fdc38ee1` | `7b104f4549c0b10ad22299304d5fee63` | marks imputed months |

Download URLs: `https://zenodo.org/api/records/4656021/files/car_parts_dataset_without_missing_values.zip/content` and
`https://zenodo.org/api/records/4656022/files/car_parts_dataset_with_missing_values.zip/content`.

Cleaning, in code, each step logged with counts:
- Parse the `.tsf` files (lines before `@data` are attributes; each data line is `name:start:v1,...,v51`; `?` marks a
  missing value). Check: 2,674 series named T1 to T2674 in the same order in both files, length 51, start
  1998-01-01; the zeros file equals the other where a value exists and holds 0 where it is missing.
- Observation mask: month $m$ of part $i$ is observed when present in the with-missing file. No value is changed or
  dropped otherwise (all are integers from 0 to 52).
- E1 and E1-S follow their sources: E1 uses the zeros file as is and scores every month, imputed or not; E1-S uses the
  2,509 complete series. E2 trains on the zeros file (as the source) and scores observed months only.
- Months are numbered 1 (January 1998) to 51 (March 2002).

### Screen (run before any model, 2026-12-16)

A throwaway script (deleted afterwards) downloaded both files, checked the hashes and looked at the data. No model was
fitted; the only forecasts scored were two reference forecasts that are none of the arms (naive and 12-month moving
average), inside months 16 to 27, for the power figures.
- **Files**: hashes as above; `.tsf` sizes 344,870 bytes (zeros) and 344,783 bytes; header `@frequency monthly`,
  `@missing false` or `true`, `@equallength true`, no `@horizon` (the source passes 12 as an argument).
- **Missing values**: 6,122 cells (4.49 %) in 165 series, all trailing: 7 series missing from month 13, 3 from month
  14, 155 from month 15, each to month 51; the last positive month of these series is month 14 at the latest. So
  2,509 series are complete, the count Snyder, Ord and Beaumont give; the zeros file holds 37 to 39 imputed zeros for
  each of the 165, and in E1 all 12 test months of these series are imputed zeros.
- **Values**: 0 in 103,520 cells, 1 in 17,386, 2 in 8,337, 3 in 3,089, above 10 in 165; share of zeros 75.9 %
  (74.8 % of observed cells); by year in the zeros file 73.4 % (1998), 75.3 %, 75.6 %, 78.1 %, 81.2 % (January to
  March 2002).
- **Source's training window, months 1 to 39**: 16 series without demand, 93 with one demand month; share of zero
  months per series, median 0.821, above 0.5 for 2,282 series (85.3 %), above 0.9 for 22.9 %; mean monthly demand per
  series, median 0.333, 90th percentile 1.28, maximum 2.21. Syntetos-Boylan-Croston classes (ADI = 39 divided by
  demand months, CV$^2$ of positive sizes, cut-offs 1.32 and 0.49): smooth 15, erratic 4, intermittent 2,249, lumpy
  297, fewer than two demands 109. The seasonal scale $s^{(12)}_i$ is 0 for 16 series; its mean over series is
  0.73954957, equal to the `seasonal_error_mean` of 0.739549577 in the source's spreadsheet (sheet `seasonal_error`,
  float32): the parsed data and the source's MASE denominators agree.
- **Rolling window, months 1 to 27**: 170 series without demand, 494 with fewer than two demand months; share of zero
  months above 0.5 for 2,196 series (82.1 %); classes smooth 63, erratic 14, intermittent 1,890, lumpy 213,
  unclassified 494; the lag-1 scale from the first positive month is 0 or undefined for 249 series, all of them
  complete, and positive for the other 2,260 complete ones, of which 1,782 form $H$ (2,031 complete series have a
  zero share above 0.5).
- **Decision quantities**: the share of series whose empirical $\tau$-quantile of past two-month sums is 0 is 30.0 %,
  5.9 % and 0.6 % at $\tau$ = 0.8, 0.9, 0.95 over months 1 to 39 (37.1 %, 19.3 %, 8.8 % over months 1 to 27), against
  85 % of series whose monthly median is 0. The decision needs stock for most parts while the median forecast says 0.
- **Life cycle**: monthly totals fall from 1,789 (January 1998) to 1,385 (March 2000, month 27; lowest before it 1,108
  in February 2000) and on to 935 in March 2002, lowest 836 in December 2001; 722 parts sell in month 1, 507 sell
  first in year 2, and 237 sell in year 1 and never in year 2.
- **Source's protocol, from the code** (commit d187b057, 2022-11-11): every car parts call reads
  `car_parts_dataset_without_missing_values.tsf` with horizon 12 and `integer_conversion = TRUE` (forecasts rounded
  with R's `round`, half to even); PR is `glm` with Gaussian family and no intercept on 15 lags of each series divided
  by its training mean (1 when the mean is 0), forecast recursively; any local-model error falls back to the seasonal
  naive and missing forecasts become 0; MASE uses the lag-12 in-sample MAE, falls back to lag 1 when the ratio is
  undefined (0/0), and drops infinite or undefined values from the mean and median (`utils/error_calculator.R`).
  R packages: forecast 8.12, smooth 2.6.0, glmnet 4.0.2 (README table).
- **Snyder, Ord and Beaumont's subset**: among the 2,509 complete series, "ten or more months with positive demands"
  over all 51 months and "at least some positive demands in the first 15 and the last 15 months" gives exactly 1,046
  series; the other readings give 1,068, 1,047 and 1,024. Pinned.
- **Pooled rows** with 15 lags: 32,088 at origin 27, 64,176 at origin 39 (the source's fit), 88,242 at origin 48.
- **Power proxy**: as stated under Results (MASE paired SD 0.347 per part over 12 months; monthly mean difference SD
  0.053; pinball at 0.9, 1.9 % and 1.2 % of the total in the part and month dimensions).

### Protocol

**E1, the source's single origin (C1, C2a).**
- Zeros file, all 2,674 series; training months 1 to 39; forecasts for months 40 to 51 from origin 39.
- Arms: PR exactly as the code (15 lags, normalisation by the mean of months 1 to 39, OLS without intercept,
  recursive 12 steps); SES, Theta, ETS as under Baselines with `season_length` 12; the zero forecast. Reported beside
  them: Croston, SBA, TSB (constants chosen by one-month MSE on origins 33 to 38, fitted through month 33), ADIDA,
  PQR-0.5 (recursive, as PR), and Theta with the master-branch rule of forecast (seasonal indices below $10^{-4}$
  switch to non-seasonal Theta) as the sensitivity run of the port.
- Post-processing as the source: an arm error falls back to the seasonal naive; missing forecasts become 0; forecasts
  rounded half to even. Negative forecasts are kept, as the source keeps them; their count is logged.
- Metrics with the source's code path, including its drop rule for infinite and undefined MASE; the number of dropped
  series is logged per arm.

**E1-S, Snyder, Ord and Beaumont's split (C2b).**
- The 1,046 series of the pinned rule; months 1 to 45 for estimation, 46 to 51 withheld.
- Two arms: the zero forecast and the static mean (mean of months 1 to 45, the point predictor of their static
  Poisson model, footnote to Table 4).
- Per series, $\mathrm{MASE}_i = \frac16\sum_{j=1}^{6}|y_{i,45+j} - \hat y_i| \big/ \big(\frac{1}{44}\sum_{t=2}^{45}
  |y_{i,t} - y_{i,t-1}|\big)$ (their Eq. 10); $M$ = mean over series; $R = 100(\log M_{\text{mean}} - \log
  M_{\text{zero}})$ (Eq. 8 with $S = -1$). Lead-time demand, read from the text: $|\sum_{j=1}^{6}y_{i,45+j} -
  6\hat y_i|$ over the same scale, hence the wider tolerance.

**E2, the rolling test (C2c, C3, C4, C5, C6).**
- Origins: validation 20 to 25; test 27 to 50 for one-month targets (months 28 to 51) and 27 to 49 for two-month
  targets. Data after an origin never enter its forecast.
- Refits: local arms (SES, Theta, ETS, ADIDA, Croston, SBA, TSB, Empirical) at every origin, with constants chosen on
  validation kept fixed; pooled arms (PR, PQR, LightGBM) refit every quarter, at origins 27, 30, ..., 48, and used
  with updated lags in between; validation forecasts of pooled arms come from a fit at origin 20.
- Normalisation $\mu_{i,o}$ uses months 1 to $o$; PQR rows are all $(i, t)$ with $16 \le t$ and every target month at
  or before $o$; solver: scikit-learn `QuantileRegressor(quantile=tau, alpha=0, fit_intercept=False, solver="highs")`, with
  statsmodels `QuantReg` as a cross-check on one refit: objective values within $10^{-4}$ relative; coefficients
  reported side by side.
- Tuning on validation: Croston, SBA, TSB constants by one-month MSE for point metrics and by two-month pinball at
  $\tau^*$ of their W-NB rule for decisions (so the decision rules get constants tuned on the judged loss); LightGBM
  as under Baselines; $C_{\tau^*}$ for C4 and the best arms for C2c, C5, C6 are chosen on validation only.
- Inventory simulation per part and $\tau^*$, months 28 to 51: start of month 28 with net inventory $S_{i,27}$ and
  nothing on order; then the timing of the problem section with $S_{i,o}$ from each rule; cost scored on months 29 to
  51. Overshoot months (position before ordering above $S$) are counted.
- Point metrics on one-month forecasts (months 28 to 51); pinball and cost on two-month windows; scoring sets and
  bootstrap as under Results. Point forecasts below 0 are clipped at 0 for every arm in E2, and the clipped share is
  logged per arm; E1 keeps the source's rule.

**Diagnostics for the verified scorecard** (thresholds fixed now, computed on E2 for PQR-$\tau^*$, the case's card;
PR's verified card is set out under Why it is elegant):
- UNC, quantile calibration for discrete demand: with $F_< = $ share of windows with $D < S$ and $F_\le$ = share with
  $D \le S$, PQR-$\tau^*$ is calibrated at $\tau^*$ when $F_< - 0.01 \le \tau^* \le F_\le + 0.01$. Checked overall and
  per cell of SBC class (intermittent, lumpy, the rest) times volume tercile, with $\pm 0.03$ in the cells. All three
  levels pass overall and at least 80 % of the cells pass: UNC 2.
- THEORY: (i) the decision identity: overshoot in at most 10 % of part-months, and
  $|J - (b+h)\sum\rho_{\tau^*}| / J \le 5\,\%$ for PQR at each level; (ii) homogeneity of the pooled rule: the cell
  calibration above; (iii) linearity: LightGBM-q on the same 15 lags (A6) beats PQR by less than 3 % on $J$. (i) and
  (ii) pass: THEORY 2.
- PARAMS: for PQR-$\tau^*$ at 0.8, 0.9 and 0.95, across the 8 quarterly refits, $\sum_k\hat\beta_k$ within 10 % of its
  mean, and each coefficient's 90 % interval from 200 bootstrap refits over parts at the last refit, fitted with
  statsmodels `QuantReg` on 8 processes and checked against HiGHS by objective value on 5 refits (within $10^{-4}$
  relative, as the cross-check above), narrower than 0.1. Both pass: PARAMS 2.
- READ: the coefficient profiles at 0.5, 0.8, 0.9, 0.95 and PR, saved as a table and a figure for the judge.

### Ablations: one per competing explanation

Each reports the C3 or C4 statistic it bears on, with the bootstrap of Results.

| # | Explanation | Arm | Time |
|---|---|---|---|
| A0 | Noise | the intervals themselves; parts-only and quarter-cluster bootstraps | 2 min |
| A1 | Integer rounding, a hidden step toward the median, drives the E1 ranking | E1 without rounding; E2 with rounding | 2 min |
| A2 | The 165 series of imputed zeros favour arms that shrink to zero | E1 on the 2,509 complete series; E2 with the 165 series out of the pooled training rows | 15 min |
| A3 | The cost gap of C3(c) and C4 comes from the wrapper's distribution assumption | for PR, SBA, TSB, LightGBM-Tweedie: Poisson; normal with the rounded-up quantile (Teunter and Duncan); empirical quantile of the arm's past two-month errors; a pooled wrapper (the $\tau^*$-quantile of PR's normalised two-month residuals over all parts) | 5 min |
| A4 | Pooling only works through the shared scale | PQR on raw counts; PQR with an intercept; PQR fitted per SBC class | 35 min |
| A5 | The 15-lag rule is a hidden choice | PR and PQR with 3, 6, 12 and 15 lags, and with the count chosen on validation | 35 min |
| A6 | A tree model's advantage, if any, comes from capacity or from the extra features | LightGBM-q on the 15 lags only; PQR plus the 7 extra features as linear terms | 25 min |
| A7 | PR's two-month mean suffers from recursion | PR fitted directly on two-month sums | 1 min |
| A8 | The decision setting shapes the ranking | $L \in \{0, 2\}$ months; overshoot share and the cost-pinball gap per arm | 20 min |
| A9 | Quarterly refits leave pooled arms stale | monthly refits of PR, PQR and LightGBM | about 30 min on 8 processes |
| A10 | Unit-weighted cost lets high-volume parts decide | cost of each part divided by $\max(\bar y_{i,1:27},\ 1/27)$, its mean demand over months 1 to 27 with a floor of one unit over the window | 1 min |
| A11 | Fractional order-up-to levels help the regression arms | every $S$ rounded up to an integer | 1 min |
| A12 | LightGBM's seed | 3 seeds | 5 min |
| A13 | Declining demand favours arms that track obsolescence | every claim split by test year (April 2000 to March 2001, April 2001 to March 2002) | none extra |

Reading: the loss stands as the explanation of C3 if C3 holds under A1 (no rounding), A2 (no imputed zeros), A3 (the
strongest wrapper) and A7 (direct mean). The "small linear model is enough" reading of C4 stands if A6 leaves
LightGBM-q on lags only within 3 % of PQR; A4 and A5 show which parts of the pooled design carry the result.

**Results of the ablations** (`results/ablations/a*.json`; C3(c) is $[J_{0.9}(\mathrm{PR{+}NB}) -
J_{0.9}(\mathrm{PQR})]/J_{0.9}(\mathrm{PR{+}NB})$, C4 is $\Delta$ at 0.9 against the comparator chosen on validation,
both with 95 % intervals; base: C3 contradicted, (c) -4.7 % [-7.2 %, -2.4 %]; C4 +4.8 % [+1.4 %, +8.5 %]):

| # | Result |
|---|---|
| A0 | Parts only: (c) -4.7 % [-5.9 %, -3.5 %], C4 [+3.2 %, +6.5 %]; quarter clusters: (c) [-8.3 %, -1.4 %], C4 [+0.2 %, +9.9 %]. Every reading as in the base. |
| A1 | E1 without rounding: PR's mean MASE 0.864 (0.755 rounded), the zero forecast 0.746, SES 1.092, Theta 1.124, ETS 1.164; PR stays first of the four, 3 of the 16 C1 cells match. E2 with every point forecast rounded: C3 matches, (c) +29.9 % [+26.8 %, +32.9 %], because 86 % of PR's forecasts lie below 0.5 and round to 0, so PR+NB then stocks little; C4 unchanged. |
| A2 | E1 refit on the 2,509 complete series: zero 0.796, PR 0.807, SES 0.948, Theta 0.956, ETS 1.024. E2 with the 165 series out of the pooled training rows: C3 contradicted, (c) -5.9 % [-8.3 %, -3.6 %]; C4 +5.2 % [+1.9 %, +8.8 %]. |
| A3 | Cost of PR with each wrapper at 0.8 / 0.9 / 0.95 (PQR: 133,979 / 211,807 / 324,848): W-NB 133,409 / 202,295 / 289,037; Poisson 132,210 / 213,815 / 332,653; normal, rounded up 140,990 / 202,473 / 279,124; empirical quantile of past errors 147,430 / 219,691 / 309,986; pooled residual quantile 138,170 / 249,601 / 469,992. At 0.9, $\Delta$ of PQR against PR+Poisson is -0.9 % [-3.9 %, +2.3 %] and against the pooled wrapper -15.1 % [-17.6 %, -12.4 %]. The cheapest rule of the ablation at each level: LGBM-Tweedie with Poisson (131,669, 197,193) and with the normal wrapper (268,178 at 0.95). |
| A4 | PQR on raw counts: +2.7 % [-0.9 %, +6.7 %], level with the normalised fit (+4.8 %); with an intercept: +67 % [+58 %, +77 %], since the intercept keeps stock for parts that have stopped selling [INFERENCE]; one fit per SBC class: +7.8 % [+3.4 %, +12.8 %]. |
| A5 | 3 lags: C3 matches, (c) +13.6 % [+10.2 %, +16.7 %], with C4 contradicted at every level (+11.7 % at 0.9); 6 lags: C3 partial; 12 and 15 lags: C3 contradicted. Validation picks 15 lags for PR and 15, 12, 12 for PQR: same readings as the base. |
| A6 | LightGBM-q on the 15 lags alone: $\Delta$ against the full LightGBM-q at 0.9 -0.05 % [-0.6 %, +0.4 %], so the 7 extra features add nothing; PQR plus the 7 features as linear terms: +49 %. THEORY (iii) fails (LightGBM-q on lags 4.6 % and 14.1 % cheaper than PQR at 0.9 and 0.95). |
| A7 | PR fitted directly on two-month sums: (c) -4.7 % [-7.2 %, -2.3 %], the same as the recursive PR. |
| A8 | $L = 0$: C4 +4.9 % [+2.6 %, +7.4 %], (c) -2.9 % [-5.7 %, -0.3 %]; $L = 2$: C4 +7.0 % [+3.2 %, +10.8 %], (c) -4.8 % [-7.9 %, -1.9 %]. PQR's overshoot share is 68 % at $L = 0$ and 74 % at $L = 2$. |
| A9 | Monthly refits: C3 contradicted, (c) -4.9 % [-7.4 %, -2.6 %]; C4 +4.8 % [+1.4 %, +8.5 %]. |
| A10 | Cost per part divided by its mean demand: C3 partial, (c) +0.0 % [-2.8 %, +2.5 %]; C4 +8.2 % [+1.2 %, +16.5 %]. |
| A11 | Every level rounded up to an integer: C3 contradicted, (c) -6.8 %; C4 +12.6 % [+10.2 %, +15.0 %] against LGBM-Tweedie+NB, contradicted. |
| A12 | Three LightGBM seeds: $\Delta$ of PQR against LightGBM-q at 0.9 +4.5 %, +4.8 %, +4.7 %; LGBM-Tweedie mean MASE 0.892 to 0.896. |
| A13 | April 2000 to March 2001: C3 partial, (c) -2.2 % [-5.5 %, +0.9 %]; C4 +10.2 % [+6.0 %, +14.7 %]. April 2001 to March 2002: C3 contradicted, (c) -7.5 % [-10.9 %, -4.1 %]; C4 -0.3 % [-3.1 %, +2.7 %], non-inferior; at 0.95 +13.5 %. |

Reading of the outcome: C3(c) stays contradicted under A2, A7 and A9; under A3 the answer depends on the wrapper
(at 0.9 PR with the negative binomial or the normal wrapper is 4.5 % cheaper than PQR, PR with Poisson ties it, PR with
the empirical or the pooled residual quantile costs more), so the loss alone does not carry the cost result; C3(c)
holds only where PR's forecasts are degraded (rounded in A1, three lags in A5). LightGBM-q on the 15 lags matches the
full LightGBM-q and costs 4.6 % and 14.1 % less than PQR at 0.9 and 0.95, so the linear form is the part that costs
PQR the comparison.

### Tests (pytest, before the full run)

Simulated parts use a Poisson log-normal process, a family different from every arm: 2,000 series, 51 months; base
rate $\lambda_i \sim$ Gamma(shape 0.5, scale 1); latent $\eta_{i,t} = 0.6\,\eta_{i,t-1} + 0.5\,\varepsilon_{i,t}$;
$y_{i,t} \sim$ Poisson$\big(\lambda_i\exp(\eta_{i,t} - 0.25/(2(1-0.36)))\big)$, so the mean rate is $\lambda_i$. Oracle
conditional means, medians and quantiles of one- and two-month demand come from 10,000 Monte Carlo continuations of
the latent path per part and origin.
- Functionals: on 100,000 zero-inflated Poisson draws (structural-zero probability 0.7, Poisson mean 2, so mean 0.6),
  the zero forecast has the lower mean absolute error (0.60 against about 0.89) and the higher squared error (1.80
  against 1.44) than the mean forecast 0.6; the minimiser of mean pinball loss over a fine grid equals the empirical
  $\tau$-quantile.
- Decision identity: with a constant $S$, simulated cost from month 3 on equals $(b+h)$ times the pinball loss of $S$
  against two-month sums, to $10^{-9}$; units are conserved (net inventory plus units on order equals the start level
  plus cumulative orders minus cumulative demand).
- Quantile regression: on 20,000 rows of $y = x^\top\beta + (x^\top\gamma)\,\varepsilon$, $\varepsilon \sim N(0,1)$,
  the fit at $\tau$ recovers $\beta + \gamma\,\Phi^{-1}(\tau)$ within three bootstrap standard errors; fitting on
  $c\,y$ and $c\,x$ scales the forecast by $c$.
- PR: equals `numpy.linalg.lstsq` on the embedded matrix without intercept; a two-step recursion matches a hand
  example; rounding is half to even (0.5 to 0, 1.5 to 2, 2.5 to 2), as R's `round`.
- Source's MASE rule: crafted series with a zero seasonal scale give an infinite MASE (dropped) when the test error is
  positive and fall back to the lag-1 scale when it is 0, as `calculate_mase`.
- Intermittent recursions: TSB with $\alpha_z = \alpha_p = 1$ equals the naive forecast (TSB 2011, Section 3.1);
  Croston on a series with a demand of 6 every third month converges to 2 per month; SBA equals $(1 - \alpha/2)$ times
  Croston.
- Wrapper: the negative binomial built from $(\mu, v)$ has that mean and variance; Poisson when $v \le \mu$; quantiles
  equal scipy's.
- Pigeonhole bootstrap: on 300 synthetic two-way data sets (2,000 parts by 24 months, part SD 1, month SD 0.3, noise
  SD 1, true mean 0) the 95 % interval covers 0 in 93 % to 99.5 % of them.
- End to end on the simulator: PQR-0.9 has $F_<$ and $F_\le$ bracketing 0.9 within 0.03 and a cost within 10 % of the
  oracle quantile rule; the oracle median beats the oracle mean on MAE for parts with zero share above 0.5, the oracle
  mean wins on RMSE, and the oracle 0.9-quantile wins on cost (the crossing holds for the true functionals, a check of
  the evaluation code); no arm beats the oracle's cost by more than three standard errors (a leakage detector).
- No look-ahead: changing $y_{i,m}$ leaves every arm's forecasts at origins before $m$ unchanged.
- Data (skipped when `data/` is absent): 2,674 series of length 51; 165 with trailing missing values; mean seasonal
  scale over months 1 to 39 equal to 0.7395496; the Snyder subset has 1,046 series.

Result (2026-12-17, `uv run pytest`): 18 passed, 1 xfailed, in `tests/test_core.py`, `tests/test_bootstrap.py`,
`tests/test_simulator.py` and `tests/test_data.py`. As built: the bootstrap coverage test uses 1,000 resamples per
data set (2,000 in the run); the simulator's Monte Carlo oracles cover 500 of the 2,000 parts; added beside the plan:
the dual LP against scikit-learn's primal and statsmodels on a small problem, the pieces of the Theta port (R's acf
and decompose), and the bootstrap weights and readings. The xfail is the plan's bound "a cost within 10 % of the oracle
quantile rule": PQR-0.9 costs 24.5 % more than an oracle that knows the latent state (30,262 against 24,310 on 500
parts), and 18 % more than an oracle that knows only each part's base rate (a one-off check with 4,000 draws, outside
the suite); calibration within 0.03, the crossing of
the true functionals and the leakage detector pass. The test stays in the suite as a strict xfail so the gap stays
visible.

### Project and commands

A uv project in this folder (Python 3.12), package `intermittent_demand_metric_decides`, pinned in `uv.lock`: numpy
2.5.5 (resolved next to pandas 2.3.3), pandas 2.3.3, scipy 1.18.1, statsforecast 2.1.1, lightgbm 4.7.0, scikit-learn
1.10.0, statsmodels 0.15.0, matplotlib 3.11.2; dev: pytest 9.2.0. Modules: `fetch`, `data` (parser, masks, scales,
SBC classes, the Snyder subset), `metrics` (source's MASE path, pinball), `local` (SES, Theta port, ETS, ADIDA,
Croston, SBA, TSB), `pooled` (PR, PQR and the solvers), `gbm` (features, random search), `wrappers`, `inventory`,
`bootstrap`, `sim` (the test simulator), `e1` (E1 and E1-S), `e2` (every E2 arm and the score arrays), `evaluate`
(selections on validation and the claims), `run` (parts, diagnostics, ablations, results/).

```bash
uv sync
uv run python -m intermittent_demand_metric_decides.fetch                   # two zips into data/, sha256 checked
uv run python -m intermittent_demand_metric_decides.run --part base         # E1, E1-S, E2, claims, diagnostics
uv run python -m intermittent_demand_metric_decides.run --part a0 a1 ... a13  # ablations, results/ablations/
uv run python -m intermittent_demand_metric_decides.run --part secondary    # rank tables and SBC classes
uv run python -m intermittent_demand_metric_decides.run --part checks       # checks after the verified pass
uv run python -m intermittent_demand_metric_decides.run --part all          # base, every ablation, secondary, checks
uv run python -m intermittent_demand_metric_decides.run --part base --smoke --workers 2  # every 8th part, results-smoke/
uv run pytest
bash pod/run_on_pod.sh   # the whole run on a Linux CPU pod: per-part timeouts, status files, resume, one archive
```

`--workers` sets the number of processes (default 8); every process runs one deterministic thread (LightGBM
included), so by design the worker count leaves the results unchanged. The ablations, `secondary` and `checks` read the base
run's forecasts from `data/cache/`.

### Compute budget

CPU only, 8 threads, estimates before any run:

| Step | Estimate |
|---|---|
| Parse, masks, data checks | under 1 min |
| E1: SES, Theta, ETS on 2,674 series, the other arms, metrics | about 4 min |
| E1-S | seconds |
| E2 local arms at 31 origins (20 to 50): ETS, Theta, SES, ADIDA | about 12 min |
| E2 Croston, SBA, TSB grids and forecasts (numpy, vectorised over parts) | about 1 min |
| E2 PR, 9 fits | under 1 min |
| E2 PQR, 8 refits times 4 levels, up to about 90,000 rows, run as 32 jobs on 8 processes (one HiGHS fit of 88,242 rows took about 150 s in review) | about 12 min |
| LightGBM: 5 objectives times 30 configurations, then 8 refits each | about 8 min |
| Wrappers, inventory simulation, metrics | about 2 min |
| Bootstrap, 2,000 two-way resamples for every claim | about 3 min |
| Main comparison in all | about 50 min |
| PARAMS bootstrap, 600 QuantReg refits | about 15 min [INFERENCE] |
| Ablations A0 to A13 | about 3 h [INFERENCE] (PQR refits dominate: about 12 min per 32 HiGHS fits on 8 processes, in A2, A4, A5, A6, A8 and A9) |

Actual, on the 16 vCPU pod: base 402 s, the 14 ablations 325 s. Solving PQR through the dual linear programme
(Limits) brought the 36 main PQR fits from the estimated 12 min to 12 s, and the 600 PARAMS bootstrap refits
(QuantReg plus a HiGHS check of each) took 166 s.

### Risks

- **Port of R's forecast 8.12.** Theta's multiplicative decomposition meets long runs of zeros, where R can produce
  undefined seasonal indices (an error) or indices below $10^{-10}$, which at tag v8.13 leave the series unadjusted
  while the forecast is still multiplied by them (the master branch switches to non-seasonal Theta below $10^{-4}$:
  the sensitivity run); any error sends the source to the seasonal naive; statsforecast's ETS optimiser differs from
  R's. The C1 tolerances are wider for these arms; PR's code is replicated line by line.
- **The source's MASE drops series** whose MASE is infinite, and which series drop depends on the forecast; E1 mirrors
  it, E2 uses a fixed scored set.
- **Imputed zeros** (6,122 cells in 165 series) are scored in E1 as in the source; A2 removes them.
- **Non-stationarity**: totals decline, 507 parts start in year 2 and 237 stop after year 1; one coefficient vector over
  a changing mix can lag (A13 splits by year).
- **Short history**: 27 months before the first test origin; 12 rows per part for a 15-lag fit at origin 27.
- **Wrapper variance from in-sample errors** understates uncertainty, most for flexible arms (ETS, LightGBM); A3 and
  the Empirical and LightGBM-q arms cover it.
- **C3(b) can fail**: Teunter and Duncan (2009, Section 5) found the zero forecast ahead on RMSE too on RAF data ("The
  same arguments hold for the (R)MSE ... although to a lesser extent"); on these parts PR's mean RMSE is 0.73 (Table
  14) against 0.744 for TiDE (source's spreadsheet), a margin of about 2 %.
- **Decision setting set by the case** (the source gives none): the lead time of one month and the cost summed in
  units with equal unit costs (the data carry no prices) are confirmed by the Lead (2026-12-17); the cost ratios are
  chosen here; A8 and A10 vary the lead time and the weighting. Recorded sales stand for demand, and stock-outs are
  invisible in the data.
- **Linear programmes**: about 90,000 rows, about 150 s per HiGHS fit in review; degenerate solutions are possible
  with many zero targets (a synthetic median fit in review returned all-zero coefficients), so the statsmodels
  cross-check compares objective values and reports the coefficients side by side.
- **Six validation months** choose constants and competitors; every pairwise comparison is reported, and only the
  pre-registered claims carry verdicts.
- **Month effects are serially correlated**; the quarter-cluster bootstrap is the sensitivity.

### Plan changes after independent review (before any run)

Independent plan review of 2026-12-17 (section 1), applied before any code was written or any model run; F$n$ is the
review's finding number.
- F1: claimed card rescored: GOAL and BASE from 1 to 0 (the judged metric is $J$; the source reports proxies only and
  lacks Croston-type and zero baselines); 4 / 14 (29 %), verdict unverified, flag proxy-optimised; front matter
  `score_claimed: 4/14`.
- F2: verified BASE reads the interval of $\Delta$ against 0 at the worst of the three levels (below 0: 2; containing
  0: 1; above 0: 0 with the gate); $m$ decides C4's match only.
- F3: the verified pass scores two cards, PR as published and PQR-$\tau^*$. Stricter reading added: on PR's card,
  when PR with W-NB is itself $C_{\tau^*}$, the comparator is the rule with the next lowest validation pinball loss.
- F4: PQR time raised: E2 PQR about 12 min on 8 processes, main comparison about 50 min, A9 about 30 min; the PARAMS
  bootstrap is fitted with statsmodels `QuantReg` (budget row, about 15 min). Stricter reading added: the 5 HiGHS
  checks use the objective tolerance of F5, and the review's per-fit time is applied to the other ablations that refit
  PQR (A2, A4, A5, A6, A8), so the ablations take about 3 h [INFERENCE].
- F5: the `QuantReg` cross-check compares objective values within $10^{-4}$ relative and reports coefficients side by
  side; the Risks line on linear programmes follows.
- F6: the PARAMS stability check covers PQR-$\tau^*$ at 0.8, 0.9 and 0.95.
- F7: margin $m$ from 3 % to 5 % for C2c and C4 (Results text and table); power figures for equal arms and for C3(c)
  added (recomputed here: $\Phi(2/1.53) \approx 0.90$; $1.96 \times 2\,\% \approx 3.9\,\%$; $2.80 \times 2\,\% = 5.6\,\%$).
- F8: Theta port follows `R/theta.R` at tag v8.13 (indices below $10^{-10}$); the master rule (below $10^{-4}$,
  non-seasonal Theta) is an E1 sensitivity run; Risks and source 18 updated. Read here at v8.13: `thetaf` keeps
  `seasonal` TRUE and multiplies the forecast by the indices, master switches below $10^{-4}$; `ses` is
  `ets(x, "ANN", opt.crit = "mse")` and the `ets` positivity and restriction rules match the Baselines text.
- F9: W-NB variance defined per arm. Stricter reading added: PQR-0.5, a point arm with W-NB, uses the fit's
  predictions on those rows, as PR does.
- F10: C2c's comparator is the arm of the ten listed with the lowest validation mean MASE on the parts in $H$.
- F11: E2 clips negative point forecasts at 0 for every arm and logs the clipped share; E1 keeps the source's rule.
- F12: A10 divides each part's cost by $\max(\bar y_{i,1:27}, 1/27)$, so its weights come from data before the first
  test origin.
- F13: Croston's initial size and gap and TSB's initial occurrence use months 1 to 12; TSB's initial size is Croston's.
- F14: life-cycle line extended to March 2002 (recomputed here from the zeros file: 1,385 in month 27, 1,108 in
  month 26, lowest 836 in month 48, 935 in month 51).
- F15: scale line reworded: the 249 series with a zero or undefined scale are all complete (recomputed here).
- F16: the cases index row (claimed 4/14) is applied by the Lead.
- Lead decisions (2026-12-17): lead time $L = 1$ month and the cost $J$ summed in units with no part prices are
  confirmed; Problem, Risks and Limits record it.

## Lessons

From the runs of 2026-12-17:
- On mostly-zero count series, MASE and MAE rank the zero forecast first. Here it scores mean MASE 0.746, MAE 0.391
  and RMSE 0.744 on the source's protocol, the values the source's results site gives its "global models" (TiDE 0.747,
  0.3918, 0.7444), and in the rolling test it leads every arm on mean and median MASE and on MAE (0.563 against PR's
  0.691) while it ranks last on RMSSE and RMSE. A leaderboard on MASE for such data measures closeness to zero.
- Post-processing can decide such a leaderboard: integer rounding moves PR's mean MASE from 0.864 to 0.755 (A1).
- The pooled median fit is the zero forecast: with more than half of all rows zero, the 15 coefficients of the
  linear quantile regression at 0.5 are 0 at every refit. The loss alone moves the same structure from the best MASE to
  the worst RMSSE (C3 a and b).
- The decision ranks the forecasters differently from every proxy: the zero forecast costs 2.4 times the best rule at
  0.9, and a point arm's MASE rank says nothing about the cost of its stock rule (Kendall correlation 0.17, 0.06,
  -0.11). The metric has to come from the decision; this part of the case holds.
- Fitting the decision's own loss inside a weak structure does not win the decision. PQR-0.9 has a lower pinball loss
  than PR with a negative-binomial wrapper (0.369 against 0.383 units per window) and a higher cost (211,807 against
  202,295). The reversal sits in PR+NB's cost: its $J$ lies 9.4 % below its pinball-implied cost, while PQR's own gap
  is 0.5 %; the order-up-to policy overshoots in 44 % and 75 % of part-months for the two rules, so the one-period
  identity holds for neither. A linear quantile rule without intercept also under-covers: 18 % of the
  training rows have 15 zero lags and get a level of 0 whatever the quantile. The cheapest rule at every service
  level is a tuned LightGBM mean with a negative-binomial wrapper (191,876 at 0.9, 9.4 % below PQR), and LightGBM-q on
  the same 15 lags costs 4.6 % to 14 % less than PQR at 0.9 and 0.95: capacity matters once the loss is right.
- Problem features that call for this pattern: many short count series with mostly zeros; a decision with a
  piecewise-linear cost (newsvendor, base stock); a benchmark metric chosen for convenience (scale-free MASE) whose
  minimiser differs from the decision's. Before trusting the decision's own scoring rule as a training loss, check
  that the policy's cost equals it on the data for every rule compared (overshoot share, signed cost-pinball gap) and
  that the model class can be calibrated (an intercept, or a flexible learner); a mean model with a count distribution
  can be the better route to the quantile.

## Limits and open checks

- Inventory is simulated on real demand; the cost ratios, the one-month lead time and the equal unit values are set by
  the case (lead time and unit-summed cost confirmed by the Lead on 2026-12-17).
- 51 months in all; the rolling test covers 24 months, the source's single origin 12.
- The global models of the results site (CatBoost and the neural and DLinear arms) enter as fixed references; the case
  reruns none of them.
- Kolassa (2020) was read through Hewamalage et al. (2023): the IJF page and the Lancaster repository returned 403.
  The IJF 2012 version of Snyder, Ord and Beaumont was left unchecked; Table 4 comes from the 2010 working paper.
- The check named in the plan as the one that would change the verdict most, A3's pooled wrapper, came out against
  it: PR with a pooled residual quantile costs 3 %, 18 % and 45 % more than PQR at 0.8, 0.9 and 0.95. The verdict
  turns on the negative-binomial and normal wrappers, which beat PQR at 0.9 and 0.95.
- Choices made while building, beside the plan:
  - PQR is solved as the dual of the same linear programme by HiGHS (`scipy.optimize.linprog`, about 1.3 s per fit
    of 85,568 rows against about 150 s for scikit-learn's primal form). Checked in the run: scikit-learn's
    `QuantileRegressor` on the four fits at origin 48 gives the same objective and coefficients to $10^{-15}$;
    statsmodels `QuantReg` on all 36 main fits agrees on the objective within $7.8 \times 10^{-7}$ (relative) and on
    the coefficients within 0.0033 (the largest gap at PQR-0.95, origin 33, a degenerate programme).
  - LightGBM runs each configuration and each refit as a one-thread job spread over several processes
    (`deterministic=True`; the plan named one process with 8 threads), so by design the results are the same for any
    worker count [INFERENCE: one worker count was run at full scale]. Its $\mu$ feature for a training row is the
    part's mean up to the row's last observed month, which equals $\mu_{i,o}$ for the forecast rows.
  - The W-NB variance of the pooled arms at origin 20 uses months 16 to 20, the months that have 15 lags.
  - C2c's pre-registered comparator, chosen on validation, turned out to be PQR-0.5, which is the zero forecast, so
    its difference is 0 by construction; the next arm (PR) gives the reading superior. Both are reported.
  - The verified diagnostics count an overshoot whenever the position before ordering exceeds the level, including
    fractional excesses; PQR's fractional level drifts down by small amounts in most quiet months, which drives its
    74 % to 76 %.
  - For RMSSE (the square root of each part's mean), month resampling biases the bootstrap statistic, and two
    intervals exclude their point value (C3 b, C6 RMSSE), and C5 RMSSE sits on the lower edge; every point sign is
    unchanged; C6 RMSSE is a tie under a bias-corrected interval ("Checks after the verified pass").
  - Every full run went to a rented 16 vCPU pod (the desktop was saturated); the pod's CPU model was left unrecorded.
  - E1's ETS cell misses (0.963 against 0.925 $\pm$ 0.020): statsforecast's AutoETS selects among the same models as
    R's `ets` with its own optimiser, and keeps 2,199 negative forecasts, as the source keeps R's.
- Open: one timed `run --part base` on 8 idle cores (the judge's COST check); a rerun of the Theta and ETS cells in R
  4 with forecast 8.12, which would settle the one C1 miss.

## Sources

1. Godahewa, R., Bergmeir, C., Webb, G. I., Hyndman, R. J., Montero-Manso, P. (2021). Monash Time Series Forecasting
   Archive. [arXiv:2105.06643](https://arxiv.org/abs/2105.06643) v1, NeurIPS 2021 Datasets and Benchmarks. Taken: the
   car parts description (Section 2.2.12), the baselines and the lag rule (Section 4, pp. 19 to 20), the metrics
   (Eq. 2 to 6, p. 21), Tables 6, 7, 12, 13, 14, 15 (pp. 22 to 27), the sentence on intermittent datasets (p. 22).
2. Monash TSForecasting code, [github.com/rakshitha123/TSForecasting](https://github.com/rakshitha123/TSForecasting),
   commit d187b057 (2022-11-11), CC BY 4.0. Taken: `models/global_models.R` (PR is `glm` without intercept, recursive),
   `utils/global_model_helper.R` (normalisation by the training mean), `utils/error_calculator.R` (MASE and its drop
   rule), `experiments/fixed_horizon.R` lines 154 to 178 (car parts calls: zeros file, 15 lags, horizon 12, integer
   conversion), `models/local_univariate_models.R` (seasonal naive fallback), README (package versions).
3. Monash forecasting repository site, [forecastingdata.org](https://forecastingdata.org/), confirmed results table,
   Carparts row (mean MASE of 28 methods), and
   [files/Monash_Benchmarks.xlsx](https://forecastingdata.org/files/Monash_Benchmarks.xlsx) (sheets `mean_mae`,
   `mean_rmse`, `seasonal_error`), read on 2026-12-16.
4. Monash archive data on Zenodo: [record 4656021](https://zenodo.org/records/4656021) (without missing values) and
   [record 4656022](https://zenodo.org/records/4656022) (with missing values), CC BY 4.0; sizes and md5 from the
   Zenodo API.
5. Snyder, R. D., Ord, J. K., Beaumont, A. (2010). Forecasting the intermittent demand for slow-moving items. Working
   paper, Monash EBS 12/10 and GWU RPF 2010-003, [PDF](https://www2.gwu.edu/~forcpgm/2010-003.pdf); published as
   Forecasting the intermittent demand for slow-moving inventories: a modelling approach, IJF 28(2), 485-496 (2012),
   [doi:10.1016/j.ijforecast.2011.03.009](https://doi.org/10.1016/j.ijforecast.2011.03.009). Taken: the subset rule
   and counts (pp. 3, 19), Eq. 8 and 10, Table 4 (p. 34), the remark that MASE "imply that the zero prediction is best
   ... which would result in zero safety stocks for all items" (p. 20).
6. Teunter, R. H., Duncan, L. (2009). Forecasting intermittent demand: a comparative study. JORS 60(3), 321-329,
   [doi:10.1057/palgrave.jors.2602569](https://doi.org/10.1057/palgrave.jors.2602569); preprint
   [Lancaster eprint 48847](https://eprints.lancs.ac.uk/id/eprint/48847/1/Document.pdf). Taken: "the Zero Forecast
   comes out as the best of all the methods" on per-period errors (Section 5), "Zero Forecast is definitely the worst
   method" on service levels (Section 6, Figure 3), the order-up-to setting and the lead-time mean and RMSE rule
   (Section 6), Croston initialisation (Section 6).
7. Teunter, R. H., Syntetos, A. A., Babai, M. Z. (2011). Intermittent demand: linking forecasting to inventory
   obsolescence. EJOR 214(3), 606-615, [doi:10.1016/j.ejor.2011.05.018](https://doi.org/10.1016/j.ejor.2011.05.018),
   [accepted manuscript](https://pure.rug.nl/ws/portalfiles/portal/145394864/Intermittent_demand_Linking_forecasting_to_inventory_obsolescence.pdf).
   Taken: the TSB updates (Section 3.1, p. 608), the SBA factor (Section 2, p. 607), smoothing-constant guidance and
   grids (Sections 3.3 and 4).
8. Kolassa, S. (2020). Why the "best" point forecast depends on the error or accuracy measure. IJF 36(1), 208-211,
   [doi:10.1016/j.ijforecast.2019.02.017](https://doi.org/10.1016/j.ijforecast.2019.02.017). Read second-hand
   through source 9.
9. Hewamalage, H., Ackermann, K., Bergmeir, C. (2023). Forecast evaluation for data scientists: common pitfalls and
   best practices. Data Mining and Knowledge Discovery 37(2), 788-832,
   [doi:10.1007/s10618-022-00894-5](https://doi.org/10.1007/s10618-022-00894-5),
   [arXiv:2203.10716](https://arxiv.org/abs/2203.10716) v2. Taken: Kolassa's argument (p. 23), the median of
   intermittent series and the constant-zero selection by MAE (Section 6.2.7, p. 50).
10. Gneiting, T. (2011). Making and evaluating point forecasts. JASA 106(494), 746-762,
    [doi:10.1198/jasa.2011.r10138](https://doi.org/10.1198/jasa.2011.r10138),
    [arXiv:0912.0902](https://arxiv.org/abs/0912.0902). Taken: Theorems 3.1 (mean) and 3.3 (quantiles).
11. Koenker, R., Bassett, G. (1978). Regression quantiles. Econometrica 46(1), 33-50,
    [doi:10.2307/1913643](https://doi.org/10.2307/1913643). Quantile regression and its equivariance.
12. Croston, J. D. (1972). Forecasting and stock control for intermittent demands. Operational Research Quarterly
    23(3), 289-303, [doi:10.2307/3007885](https://doi.org/10.2307/3007885).
13. Syntetos, A. A., Boylan, J. E. (2005). The accuracy of intermittent demand estimates. IJF 21(2), 303-314,
    [doi:10.1016/j.ijforecast.2004.10.001](https://doi.org/10.1016/j.ijforecast.2004.10.001). SBA (taken through
    source 7).
14. Nikolopoulos, K., Syntetos, A. A., Boylan, J. E., Petropoulos, F., Assimakopoulos, V. (2011). An
    aggregate-disaggregate intermittent demand approach (ADIDA) to forecasting. JORS 62(3), 544-554,
    [doi:10.1057/jors.2010.32](https://doi.org/10.1057/jors.2010.32). Taken through the statsforecast 2.1.1 docstring.
15. Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. IJF 22(4), 679-688,
    [doi:10.1016/j.ijforecast.2006.03.001](https://doi.org/10.1016/j.ijforecast.2006.03.001). MASE.
16. Makridakis, S., Spiliotis, E., Assimakopoulos, V. (2022). M5 accuracy competition: results, findings, and
    conclusions. IJF 38(4), 1346-1364, [doi:10.1016/j.ijforecast.2021.11.013](https://doi.org/10.1016/j.ijforecast.2021.11.013).
    The RMSSE convention (scale from the first non-zero demand).
17. Hyndman, R. J., Koehler, A. B., Ord, J. K., Snyder, R. D. (2008). Forecasting with Exponential Smoothing: The
    State Space Approach. Springer, [doi:10.1007/978-3-540-71918-2](https://doi.org/10.1007/978-3-540-71918-2). Origin
    of the car parts data (package expsmooth), cited by sources 1 and 5.
18. Hyndman, R. J. et al., R package forecast, [github.com/robjhyndman/forecast](https://github.com/robjhyndman/forecast),
    `R/theta.R`, `R/HoltWintersNew.R` (`ses`), `R/ets.R` (positivity and restriction rules), read at tag v8.13
    (`R/theta.R` also on the master branch, for the sensitivity run); the source used version 8.12.
19. Montero-Manso, P., Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series:
    locality and globality. IJF 37(4), 1632-1653,
    [doi:10.1016/j.ijforecast.2021.03.004](https://doi.org/10.1016/j.ijforecast.2021.03.004),
    [arXiv:2008.00444](https://arxiv.org/abs/2008.00444). Taken: the abstract's claims on global and local methods.
20. Trapero, J. R., Kourentzes, N., Fildes, R. (2015). On the identification of sales forecasting models in the
    presence of promotions. JORS 66(2), 299-307, [doi:10.1057/jors.2013.174](https://doi.org/10.1057/jors.2013.174).
    The source's reference for PR.
21. Owen, A. B. (2007). The pigeonhole bootstrap. Annals of Applied Statistics 1(2), 386-411,
    [doi:10.1214/07-aoas122](https://doi.org/10.1214/07-aoas122), [arXiv:0712.1111](https://arxiv.org/abs/0712.1111).
    The two-way bootstrap (abstract read).
22. Arrow, K. J., Harris, T., Marschak, J. (1951). Optimal inventory policy. Econometrica 19(3), 250-272,
    [doi:10.2307/1906813](https://doi.org/10.2307/1906813): the critical fractile. Veinott, A. F. (1965). Optimal
    policy for a multi-product, dynamic, nonstationary inventory problem.
    Management Science 12(3), 206-222, [doi:10.1287/mnsc.12.3.206](https://doi.org/10.1287/mnsc.12.3.206): the myopic
    order-up-to policy. Both as in case `inventory-sde-vs-xgboost-cqr`.
23. statsforecast 2.1.1 (Nixtla), PyPI wheel source `statsforecast/models.py`: `AutoETS`, `ADIDA` (`_adida`: rounded
    mean interval, SES with $\alpha$ in [0.1, 0.3]), `TSB`, `CrostonSBA` (fixed factor 0.95), read on 2026-12-16.
    LightGBM 4.7.0: Ke, G. et al. (2017), LightGBM: a highly efficient gradient boosting decision tree, NeurIPS 2017.
24. Syntetos, A. A., Boylan, J. E., Croston, J. D. (2005). On the categorization of demand patterns. JORS 56(5),
    495-503, [doi:10.1057/palgrave.jors.2601841](https://doi.org/10.1057/palgrave.jors.2601841). The ADI and CV$^2$
    cut-offs used in the screen.
