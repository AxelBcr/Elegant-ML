---
title: "Tail risk from a theorem: a GARCH filter plus a generalised Pareto tail for one-day VaR and expected shortfall"
slug: garch-evt-tail-risk
status: reproduced
domain: financial risk measurement
problem: one-day value at risk and expected shortfall of a long position at 99 % and above, judged by violation tests (Kupiec, Christoffersen) and the joint VaR/ES scoring function FZ0
sources:
  - doi:10.1016/S0927-5398(00)00012-8 (McNeil and Frey 2000, the method and Tables 1 to 4)
  - arXiv:1707.05108 (Patton, Ziegel and Chen 2019, the FZ0 loss and the GARCH-FZ arm)
  - arXiv:1503.08123 (Fissler and Ziegel 2016, joint elicitability of VaR and ES)
  - doi:10.1093/jjfinec/nbj002 (Kuester, Mittnik and Paolella 2006, independent comparison)
data:
  name: Fama/French daily research factors, archived release 202412 (market return = Mkt-RF + RF), and Federal Reserve H.10 daily exchange rates via FRED (DEXUSUK main; four more rates and the 10 daily industry portfolios for ablation 9)
  url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/F-F_Research_Data_Factors_daily_CSV.zip
  licence: "Fama/French Data Library terms (use as academics would, for summary statistics, charts and figures; no redistribution; permission revocable); H.10 rates: Public Domain, Citation Requested (Board of Governors of the Federal Reserve System, via FRED). Fetched by script into the ignored data/ folder; results hold summary statistics only."
  sha256: 2ea687afb4b1b8f75c67bcb8b414a6bc5510e42d36b8671335b0fced2ae3b985
  files:
    - path: data/F-F_Research_Data_Factors_daily_CSV_202412.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/F-F_Research_Data_Factors_daily_CSV.zip
      bytes: 179691
      sha256: 2ea687afb4b1b8f75c67bcb8b414a6bc5510e42d36b8671335b0fced2ae3b985
      release: 202412 CRSP database (legacy FIZ format), data 1926-07-01 to 2024-12-31
    - path: data/DEXUSUK_1971-01-04_2024-12-31.csv
      url: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSUK&cosd=1971-01-04&coed=2024-12-31
      bytes: 250315
      sha256: 6fa1b86290dd952ff52a9f6a9c4e835fe4ace533dc5c22b5ae37c27a1d885ebe
      release: H.10 noon buying rates, U.S. dollars per pound sterling, 1971-01-04 to 2024-12-31
    - path: data/10_Industry_Portfolios_daily_CSV_202412.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/10_Industry_Portfolios_daily_CSV.zip
      bytes: 918943
      sha256: e2c3cb591feb794a2d22930dab5f487ea5f5c51ede7dd7a5703ada022ae8b36a
      release: 202412 CRSP database (legacy FIZ format), data 1926-07-01 to 2024-12-31 (ablation 9 only)
    - path: data/DEXJPUS_1971-01-04_2024-12-31.csv
      url: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXJPUS&cosd=1971-01-04&coed=2024-12-31
      bytes: 248765
      sha256: fea570052a8ef2d20590768112cb477140a8b3d6d775e344bcd882ca97754455
      release: H.10, yen per U.S. dollar (ablation 9 only)
    - path: data/DEXSZUS_1971-01-04_2024-12-31.csv
      url: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXSZUS&cosd=1971-01-04&coed=2024-12-31
      bytes: 250315
      sha256: 8b4e608888d387bf60b979dbc09c1cb2374ea6f0c18cd34902de0678cbb0a470
      release: H.10, Swiss francs per U.S. dollar (ablation 9 only)
    - path: data/DEXCAUS_1971-01-04_2024-12-31.csv
      url: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXCAUS&cosd=1971-01-04&coed=2024-12-31
      bytes: 250351
      sha256: 01f090b1badfb57571349db53bb3fa138912dd6605556a300a46679d2bbf1e35
      release: H.10, Canadian dollars per U.S. dollar (ablation 9 only)
    - path: data/DEXUSAL_1971-01-04_2024-12-31.csv
      url: https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSAL&cosd=1971-01-04&coed=2024-12-31
      bytes: 250273
      sha256: 17638707d5f239df3966fff8315ab467cbf74e20dda04bd8daf93fffd7138fed
      release: H.10, U.S. dollars per Australian dollar (ablation 9 only)
    - path: data/live/F-F_Research_Data_Factors_daily_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip
      bytes: 178487
      sha256: 22ddbe90cb8a14084074524f6c5c2b7d64f79ae31c7575143cefc0e68e0199fa
      release: 202610 CRSP database (CIZ format), data to 2026-10-30; replaced monthly by the library, so the fetch records the hash of its copy (ablation 7 only)
score_claimed: 10/14
score_verified: 8/14
rubric: 0.1.1
updated: 2026-12-17
---

# Tail risk from a theorem: a GARCH filter plus a generalised Pareto tail for one-day VaR and expected shortfall

## At a glance

- **Verdict**: reproduced (simplification by the BASE gate)
- **Score**: verified 8/14; claimed 10/14; rubric 0.1.1
- **Deciding choice**: the C7 rule fixed before the run (strongest competitor picked on validation units, margin 0.010, read at 0.99 and 0.995 on five units); on the 14 more units of ablation 9 it gives EVT minus GARCH-skt +0.0145 [+0.0055, +0.0249] at 0.995, which sets BASE 0 and the gate; flips to elegant (BASE 1) if only the five main units counted (tested by rerun).
- **Regime**: daily returns, five units with a 1,000-residual window refitted daily and a one-day horizon; the main run took 593 s, and ablation 9 ran on a rented CPU pod.
- **Main failure**: on the 14 extra units EVT's 0.999 VaR is violated 1.5 to 2.4 times as often as nominal and 7 of 42 calibration cells are rejected after Holm, all at 0.999.
- **Checks**: script lint 0 errors (2026-12-20); judge 2026-12-17 (final rescore; the judge proposed UNC 1, kept at 2 by the pre-set rule)

## In one paragraph

One-day value at risk (VaR) and expected shortfall (ES) at 99 % and above ask for quantiles that a few years of daily
returns resolve poorly. McNeil and Frey (2000) filter the returns with an AR(1)-GARCH(1,1) fitted by Gaussian
pseudo-likelihood and fit a generalised Pareto distribution (GPD), the form the Pickands-Balkema-de Haan theorem gives
for excesses over a high threshold, to the 100 largest of 1,000 standardised residuals. On five series their one-day
VaR was never rejected by binomial violation tests at 0.95, 0.99 and 0.995 while the conditional normal was rejected
11 times in 15; the conditional t was never rejected either, and their own ES test rejected the method for the S&P 500
at 0.99 and 0.995. This case rebuilds their Table 2 on public stand-ins for two of the five series (the CRSP
value-weighted market from the Fama/French library for the S&P 500, the Federal Reserve H.10 dollar-sterling rate),
tests the method on 1929-1959 and 1993-2024 data the source never saw, and adds the baselines it lacked (skewed t,
filtered historical simulation, gradient-boosted quantiles) scored by the joint VaR/ES loss FZ0. Reproduced: all 24
Table 2 counts fall within tolerance, none of the method's 19 calibration tests at 0.99 and above (1929 to 2024) is
rejected after Holm, and the conditional normal fails every cell at 0.99 and above. On the joint score the GPD tail
beats the empirical residual tail at 0.995 and 0.999 and stays within 0.0013 of it below, while Hansen's skewed t,
fitted to all 1,000 residuals, ties the method up to 0.995 and beats it at 0.999. On 14 more units the skewed t beats
the method from 0.975 up and passes every calibration test, where the method fails seven cells at 0.999; with a
2,000-day window the empirical tail ties the GPD at every level from 0.975. The volatility filter does most of the
work, and the theorem's tail is one way, among others, to extrapolate past the window's largest residuals. On the
elegance rubric the independent judge scores the method 8/14 (simplification, because the skewed t beats it beyond
noise) and GARCH-skt 10/14 (elegant): on this evidence GARCH-skt is the higher-scoring method.

## The problem

- **Prediction**: at the close of each trading day $t$, the VaR and ES for day $t+1$ of a long position, at levels
  $q \in \{0.99, 0.995\}$ (main) and $q \in \{0.95, 0.975, 0.999\}$ (sweep). With losses
  $x_t = -100\,\ln(1 + r_t/100)$ in percent ($r_t$ the simple return in percent; for an exchange rate $P_t$,
  $x_t = -100\,\ln(P_t/P_{t-1})$),
  $$\mathrm{VaR}^t_q = \inf\{x : P(X_{t+1} \le x \mid \mathcal{G}_t) \ge q\}, \qquad \mathrm{ES}^t_q = E\big[X_{t+1} \mid X_{t+1} > \mathrm{VaR}^t_q,\ \mathcal{G}_t\big],$$
  with $\mathcal{G}_t$ the returns up to and including day $t$, and $\alpha = 1 - q$ the tail probability.
- **Judged metric 1, calibration** (the source's metric). The hit on day $t+1$ is
  $I_{t+1} = \mathbb{1}\{x_{t+1} > \widehat{\mathrm{VaR}}^t_q\}$. Under correct forecasts the hits are i.i.d.
  Bernoulli($\alpha$) (McNeil and Frey, p. 289), so the violation count $V = \sum_{t \in T} I_{t+1}$ over the test
  days $T$ is $\mathrm{Bin}(|T|, \alpha)$. Unconditional coverage (Kupiec 1995) is tested with the exact two-sided
  binomial test
  $$p = \min\Big\{1,\ 2\min\big[P(B \le V),\ P(B \ge V)\big]\Big\}, \qquad B \sim \mathrm{Bin}(|T|, \alpha).$$
  Independence and conditional coverage (Christoffersen 1998) use the first-order Markov likelihood ratio: with
  $n_{ij}$ the number of days with hit $i$ followed by hit $j$, $\hat\pi_0 = n_{01}/(n_{00}+n_{01})$,
  $\hat\pi_1 = n_{11}/(n_{10}+n_{11})$ and $\hat\pi = V/|T|$,
  $$LR_{uc} = -2\ln\frac{(1-\alpha)^{|T|-V}\alpha^{V}}{(1-\hat\pi)^{|T|-V}\hat\pi^{V}}, \quad LR_{ind} = -2\ln\frac{(1-\hat\pi)^{n_{00}+n_{10}}\hat\pi^{n_{01}+n_{11}}}{(1-\hat\pi_0)^{n_{00}}\hat\pi_0^{n_{01}}(1-\hat\pi_1)^{n_{10}}\hat\pi_1^{n_{11}}}, \quad LR_{cc} = LR_{uc} + LR_{ind},$$
  with $0 \ln 0 = 0$ and p-values from 9,999 simulated Bernoulli($\alpha$) sequences of the same length (Monte Carlo
  test, Dufour 2006), because the $\chi^2$ approximation is poor with 8 to 80 violations.
- **Judged metric 2, joint VaR/ES score** (the candidate's addition). The FZ0 loss of Patton, Ziegel and Chen (2019,
  eq. 6), written for losses ($v = \widehat{\mathrm{VaR}}^t_q$, $e = \widehat{\mathrm{ES}}^t_q$, $e \ge v > 0$, both in
  percent):
  $$S(x_{t+1}; v, e) = \frac{\mathbb{1}\{x_{t+1} > v\}\,(x_{t+1} - v)}{\alpha\,e} + \frac{v}{e} + \ln e - 1.$$
  Its expectation is minimised by the true (VaR, ES) pair (Fissler and Ziegel 2016), and it is the only member of the
  Fissler-Ziegel class whose loss differences are homogeneous of degree zero (Patton, Ziegel and Chen, Proposition 1),
  so mean score differences are unit-free and can be averaged across series of different volatility. Lower is
  better.
- **Proxy metrics, reported beside them**: the pinball loss at $q$ (VaR alone), the mean forecast VaR and ES (the
  capital a calibrated method asks for), the longest run of consecutive hits.
- **Data**: all real. Daily US stock market returns 1926-07-01 to 2024-12-31 (25,901 days) and daily dollar-sterling
  rates 1971-01-04 to 2024-12-31 (13,541 rates after dropping US holidays). Simulated data appear only in the tests.
- **Constraints**: one-day horizon; information up to the close of day $t$; a rolling window of $n = 1000$ residuals
  re-estimated every day, as in the source; no look-ahead.

## The elegant solution

The two-stage method of McNeil and Frey (2000, Section 2), on negative log returns:

$$x_t = \mu_t + \sigma_t Z_t, \qquad \mu_t = \phi\,x_{t-1}, \qquad \sigma_t^2 = \alpha_0 + \alpha_1\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2, \qquad \varepsilon_t = x_t - \mu_t,$$

with $Z_t$ i.i.d. with mean 0, variance 1 and distribution function $F_Z$ (Eqs. 1, 4, 5; the mean has no intercept,
as in Eq. 5). Units: $x_t$, $\mu_t$, $\sigma_t$ in percent per day; $\phi$ and $\alpha_1$, $\beta$ unitless; $\alpha_0$
in percent squared.

1. **Filter.** On the window of the last $n + 1 = 1001$ losses (the first serves as the AR lag), maximise the Gaussian
   likelihood (pseudo-maximum likelihood: consistent and asymptotically normal without assuming normal innovations,
   Gourieroux 1997, cited on p. 278). Strict stationarity needs $E\ln(\beta + \alpha_1 Z^2) < 0$, implied by
   $\alpha_1 + \beta < 1$ (Eq. 6). Residuals $z_s = (x_s - \hat\mu_s)/\hat\sigma_s$ for the $n = 1000$ days of the
   window; one-step forecasts $\hat\mu_{t+1} = \hat\phi x_t$,
   $\hat\sigma^2_{t+1} = \hat\alpha_0 + \hat\alpha_1\hat\varepsilon_t^2 + \hat\beta\hat\sigma_t^2$.
2. **Tail.** Order the residuals $z_{(1)} \ge \dots \ge z_{(n)}$, set the threshold $u = z_{(k+1)}$ with $k = 100$, and
   fit the GPD
   $$G_{\xi,\beta_u}(y) = 1 - (1 + \xi y/\beta_u)^{-1/\xi}\ (\xi \ne 0), \qquad G_{0,\beta_u}(y) = 1 - e^{-y/\beta_u},$$
   by maximum likelihood to the excesses $y_i = z_{(i)} - u$, $i = 1, \dots, k$. The Pickands-Balkema-de Haan theorem
   (Balkema and de Haan 1974, Pickands 1975; Theorem 3.4.13 of Embrechts, Kluppelberg and Mikosch 1997, cited on
   p. 281) states that for every $F$ in the maximum domain of attraction of an extreme value distribution there is a
   scale $\beta(u)$ with $\lim_{u \to x_0}\sup_{0 \le y < x_0 - u}|F_u(y) - G_{\xi,\beta(u)}(y)| = 0$, where $F_u$ is
   the excess distribution over $u$ and $x_0$ the right endpoint. $\xi > 0$ gives power tails (Student t, Pareto),
   $\xi = 0$ exponential tails (normal), $\xi < 0$ a finite endpoint.
3. **Quantile and ES of the innovation** (Eqs. 9, 10, 16): for $q > 1 - k/n$,
   $$\hat F_Z(z) = 1 - \frac{k}{n}\Big(1 + \hat\xi\,\frac{z - u}{\hat\beta_u}\Big)^{-1/\hat\xi}, \qquad \hat z_q = u + \frac{\hat\beta_u}{\hat\xi}\Big[\Big(\frac{1 - q}{k/n}\Big)^{-\hat\xi} - 1\Big], \qquad \widehat{E}[Z \mid Z > z_q] = \frac{\hat z_q}{1 - \hat\xi} + \frac{\hat\beta_u - \hat\xi u}{1 - \hat\xi}.$$
4. **Forecast** (Eqs. 2, 3, 17): $\widehat{\mathrm{VaR}}^t_q = \hat\mu_{t+1} + \hat\sigma_{t+1}\hat z_q$ and
   $\widehat{\mathrm{ES}}^t_q = \hat\mu_{t+1} + \hat\sigma_{t+1}\widehat{E}[Z \mid Z > z_q]$.

- **Fitted quantities per window**: six parameters ($\phi, \alpha_0, \alpha_1, \beta, \xi, \beta_u$) and the threshold
  order statistic $u$, against $n = 1000$ residuals; $n$ and $k$ are fixed design constants taken from the source
  (k = 100 from its simulation on t(4) samples of 1,000, where the GPD quantile's mean squared error is flat for $k$
  above about 50; Section 2.3 and Fig. 5, p. 286).
- **What each parameter reads as**: $\phi$ the lag-1 autocorrelation of losses; $\alpha_1 + \beta$ the volatility
  persistence, with half-life $\ln 0.5/\ln(\alpha_1 + \beta)$ trading days; $\sqrt{\alpha_0/(1 - \alpha_1 - \beta)}$
  the long-run daily volatility in percent; $\xi$ the tail index (moments of order below $1/\xi$ are finite); the
  ES-to-VaR ratio of the innovation tends to $1/(1 - \xi)$ as $q \to 1$, against 1 for a normal tail (Section 4.2).
- **GPD estimation details**: maximise
  $\sum_i \big[-\ln\beta_u - (1 + 1/\xi)\ln(1 + \xi y_i/\beta_u)\big]$ over $\beta_u > 0$ and
  $\xi \in [-0.5, 0.95]$, starting from probability-weighted moments (Hosking and Wallis 1987); standard errors from
  the observed information. Maximum likelihood is consistent and asymptotically normal for $\xi > -1/2$ (Smith 1987,
  cited on p. 281), and the ES needs $\xi < 1$. Fits that end on a bound are counted and reported.
- **Assumptions and how the reproduction checks them** (THEORY needs the checks run on this data):
  (a) the residuals are i.i.d.: Ljung-Box with 10 lags on $z$ and $z^2$ in every 20th window, share of windows with
  p > 0.05; (b) stationarity: arch bounds the fit at $\hat\alpha_1 + \hat\beta \le 1$, so the check is the share of
  windows where the persistence constraint binds ($\hat\alpha_1 + \hat\beta \ge 0.999$); (c) the excesses follow the GPD:
  Kolmogorov-Smirnov distance of the excesses' probability-integral transforms under the fitted GPD, in the same
  windows (conservative, the parameters are estimated); (d) $\hat\xi < 1$ in every window.

## Baselines

All GARCH-family arms share the window (1,001 losses), the AR(1) mean without intercept, the GARCH(1,1) variance,
the daily refit and the warm start from the previous day's estimates. None of them is tuned on these data; EVT's $n$
and $k$ are the source's. The gradient-boosted arm receives all history and 30 tuning trials, so the tuning budget
leans towards the ML arm.

| Arm | Forecast | Why it is here |
|---|---|---|
| GARCH-N (conditional normal) | the PML fit above; $z_q = \Phi^{-1}(q)$, $E[Z \mid Z > z_q] = \varphi(z_q)/(1-q)$ | row of the source's Table 2; isolates the tail shape, since it shares EVT's filter |
| GARCH-t | AR(1)-GARCH(1,1) with standardised Student t innovations by ML; $z_q = \sqrt{(\nu-2)/\nu}\,t_\nu^{-1}(q)$, $E[Z \mid Z > z_q] = \sqrt{(\nu-2)/\nu}\,\frac{\nu + t_q^2}{\nu - 1}\,\frac{f_\nu(t_q)}{1 - q}$ with $t_q = t_\nu^{-1}(q)$ | row of Table 2; the source calls it a special case of its method with $\xi = 1/\nu$ (pp. 283-284) |
| GARCH-skt | the same with Hansen's (1994) skewed t by ML; $z_q$ from its quantile function, the ES by numerical integration $\frac{1}{1-q}\int_q^1 F_Z^{-1}(s)\,ds$ | a standard strong parametric model (Patton, Ziegel and Chen 2019, Section 2.4); it gives the normal-like centre a skewed heavy tail, the asymmetry the source credits to EVT (p. 283) |
| FHS (filtered historical simulation) | EVT's own PML filter; $\hat z_q = z_{(m+1)}$, $E[Z \mid Z > z_q]$ = mean of $z_{(1)}, \dots, z_{(m)}$, with $m = \lfloor n(1-q) \rfloor$ | Barone-Adesi, Giannopoulos and Vosper (1999); it differs from EVT only in the tail estimator, so EVT minus FHS measures what the theorem adds; Patton, Ziegel and Chen call it "perhaps the best existing model for ES" (Section 2.4) |
| Unconditional EVT | GPD with $k = 100$ on the 1,000 raw losses of the window; Eqs. 10 and 16 applied to $x$ | row of Table 2; the theorem without the filter |
| HS (historical simulation) | $x_{(m+1)}$ and the mean of $x_{(1)}, \dots, x_{(m)}$ over the 1,000 raw losses | the regulatory default; with FHS, EVT and unconditional EVT it completes the 2 x 2 design {filter, no filter} x {empirical tail, GPD tail} |
| GBM (gradient-boosted quantiles) | LightGBM quantile regression of $x_{t+1}$, details below | the ML arm the candidate names; Amjad and Ahmed (2026) find a neural quantile model behind FHS on 39 markets at 5 % |

**GBM details.** Fifteen features from losses up to day $t$: $x_t, \dots, x_{t-4}$; the mean of $|x|$ over 5, 22, 66
and 250 days; the standard deviation over 22, 66 and 250 days; the exponentially weighted standard deviation with
$\lambda = 0.94$ (RiskMetrics 1996); the largest loss over 22 and 250 days. Training on all history before the
forecast origin, refitted every 250 test days. VaR is the quantile at $q$, one model per level; ES is
$\widehat{\mathrm{VaR}}^t_q \times \hat r_q$, with $\hat r_q$ the mean of $x_{t+1}/\widehat{\mathrm{VaR}}^t_q$ over the
out-of-fold days of the tuning folds where $x_{t+1} > \widehat{\mathrm{VaR}}^t_q$, a constant ES-to-VaR ratio as in
the one-factor models of Patton, Ziegel and Chen ($\hat r_q$ computed at each search, per level, from the chosen
configuration's out-of-fold forecasts). Hyperparameters by random search, 30 trials: `num_leaves` in
{4, 8, 16, 32}, `learning_rate` log-uniform on [0.01, 0.1], `n_estimators` in [100, 1000], `min_child_samples` in
{50, 100, 200, 500}, `lambda_l2` in {0, 1, 10}; objective the mean pinball loss at $q = 0.99$ over three time-ordered
folds (the last three 2-year blocks before the unit's first test day, each fitted on all earlier data); one search
per series before each of its evaluation blocks, reused for every level; no row or feature subsampling and
`deterministic=True`, so a single seed gives the result. GBM runs on the replication and held-out units only
(1929 leaves too little history for it).

**Forecast hygiene for every arm.** VaR and ES are clipped below at 0.01 % and ES at VaR; clipped forecasts are
counted. A GARCH fit that fails to converge is retried from default starting values, then carries the previous day's
parameters forward; both events are counted per arm. A fit on the persistence bound
($\hat\alpha_1 + \hat\beta \ge 0.999$; $\hat\alpha_1 + \hat\gamma/2 + \hat\beta \ge 0.999$ for the GJR filter of
ablation 4) is kept and counted.

## Why it is elegant

Claimed pass, scored from the source by an independent judge (batch C, candidate C7) and re-checked here against the
rubric's current anchors. Changes: COST lowered from 2 to 1 (anchor 2 needs public data, pinned dependencies and one
command; the source supplies none of them, and the judge's 2 described the planned reproduction). Every other score
is kept with its evidence relocated in the source. Two corrections to the notes behind the candidate: the finder's
"BMW: 55 violations vs 74 for normal" is the DAX cell at 0.99 (BMW is 48 against 86, Table 2); and Kuester, Mittnik
and Paolella (2006) find in their abstract that "a hybrid method, combining a heavy-tailed GARCH filter with an extreme
value theory-based approach, performs best overall, closely followed by a variant on a filtered historical
simulation", where the judge's search summary named skewed t and FHS as the two best.

### Scorecard: GARCH filter + GPD tail (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | Gaussian pseudo-likelihood for the filter (Section 2.1) and GPD likelihood for the tail (Section 2.2); evaluated on the judged violation counts (Table 2, p. 291) and an ES test (Table 4, p. 295). Neither fit optimises a quantile or joint VaR/ES score. |
| THEORY | 2 | Pickands-Balkema-de Haan via Theorem 3.4.13 of Embrechts et al. (p. 281) fixes the tail form; stationarity condition Eq. 6 (p. 277). Checks on the data: correlograms of residuals and absolute residuals (Fig. 2, p. 279), Ljung-Box tests in selected periods (footnote 4), normal QQ plot (Fig. 3), GPD tail fit (Fig. 4, p. 283), threshold simulation (Fig. 5, p. 286). The checks cover one 1,000-day S&P 500 excerpt. |
| PARAMS | 1 | Six fitted parameters per window against n = 1000, each with a meaning; stability is weak for the tail: $\hat\xi$ = 0.224 with standard error 0.122 on k = 100 excesses (Table 1, p. 282), a relative error of 54 %. |
| READ | 2 | $\xi$ is the tail index, $\alpha_1 + \beta$ the volatility persistence; Table 3 (p. 293): ES-to-VaR ratio 1.42 at 0.99 under the fitted GPD against 1.15 under the normal, tending to 1.29 = 1/(1 - 0.224). |
| BASE | 1 | Table 2: the conditional normal is rejected in 11 of 15 cells, the method in none; the conditional t is never rejected either (all p >= 0.08), so the method ties the heavy-tailed parametric baseline. FHS and skewed t are absent from the source. |
| COST | 1 | Fully specified and cheap (Eqs. 4, 5, 10, 17; n = 1000, k = 100; minutes of CPU), with no code; the five series are vendor data (the gold series comes from the Bonn SFB 303 database, Acknowledgements). Public stand-ins exist for two of the five. |
| UNC | 2 | Violation counts are held-out coverage of one-sided quantiles, tested per cell with binomial p-values (Table 2); the ES is checked by a one-sided bootstrap test of exceedance residuals (Section 4.3, Table 4). |

Score: 10 / 14 (71 %). Verdict: elegant. Flags: none.
Red flags: none found; forecasts use the trailing window only, and all five series are reported. Caveats that touch
BASE and UNC: the method's own ES test rejects it for the S&P 500 at 0.99 and 0.995 (p = 0.01), the DAX at 0.995 and
gold at 0.99 (Table 4); the text says the conditional t was best "on two
occasions", while Table 2 as printed shows it closest to the expected count in three cells (0.95 gold, 0.99 BMW,
0.99 gold); binomial tests at 0.995 have little power (16 to 37 expected violations).
Open checks: the comparison against FHS, skewed t and a tuned ML model on the joint score (BASE); stability of
$\hat\xi$ and $\hat\alpha_1 + \hat\beta$ across windows (PARAMS); the residual and GPD diagnostics in every window
(THEORY); conditional coverage (UNC).

For contrast, the GBM arm on the same rubric scores 0 on PARAMS (hundreds of trees on 15 features) and 0 on READ
(1 with post-hoc explanations).

### Verified pass (independent judge, 2026-12-17)

The independent judge's two passes on this case's code and results, inserted as written apart from the rewordings
listed after each. The first pass (9/14) came before ablations 3, 4, 7 and 9; the final rescore after them (8/14,
verdict simplification by the BASE gate) is at the end of this subsection and replaces it.

#### Scorecard: GARCH filter + GPD tail, McNeil and Frey (pass: claimed beside verified)

| Code | Claimed | Verified | Evidence for the verified score |
|---|---|---|---|
| GOAL | 1 | 1 | The filter is fitted by Gaussian pseudo-likelihood and the tail by GPD likelihood (`filters.fit`, `tails.gpd_fit`). Neither fit optimises a quantile loss or FZ0. The method is evaluated on the judged metrics: Kupiec, Christoffersen and FZ0 (`run.cell`). Ablation 5 trains GARCH-FZ directly on FZ0. It ties EVT at 0.99 and 0.995 (held-out +0.0095 [-0.0101, +0.0279] and +0.0083 [-0.0241, +0.0393], `metrics_a5.json`), so direct optimisation buys nothing. |
| THEORY | 2 | 1 | The tail form comes from Pickands-Balkema-de Haan, and the code implements Eqs. 10 and 16. The plan's pre-set rule (every unit must pass) gives 1. In `metrics.json` `diagnostics`, Ljung-Box on z and z² passes together in 66 % (R-SP), 78 % (H-Mkt) and 48 % (P-Mkt) of sampled windows, against the 80 % required. The persistence bound binds in 6.1 % of P-Mkt windows and 5.2 % of H-GBP windows (limit 5 %). The KS check passes 100 % everywhere, but it is conservative, because the parameters are estimated on k = 100 points. That pass says little. The GPD tail is the weakest part of the theory: at 0.999 all five units run at 1.7 to 1.9 times nominal violations (EVT 14/7.4, 6/3.1, 13/7.9, 14/7.2, 13/8.5; `calibration_base.csv`). |
| PARAMS | 1 | 1 | Six fitted parameters per window against n = 1000, all with units. Median s.e. of ξ̂ is 0.096 to 0.105 (R-GBP 0.099 passes). The 5th-95th percentile range of persistence exceeds 0.05 in every unit except R-GBP (0.965 to 0.993, range 0.028). In P-Mkt it runs from 0.757 to 1.000. ξ̂ spans -0.33 to +0.30 across units. The pre-set rule gives 1. |
| READ | 2 | 2 | ξ is the tail index and α₁+β the persistence. The ES/VaR ratio 1/(1-ξ) is checked by arithmetic against the source's Table 3 (`test_table3_ratios`, 1.52, 1.42, 1.39, 1.29). A reader can predict how the output moves. Caveat: the median GPD ξ̂ sits near 0 to -0.14 while the 0.999 coverage implies a heavier tail. The reading is exact, but the estimate is biased low. |
| BASE | 1 | 1 | C7 follows the pre-set rule. The strongest competitor was chosen on R-SP and R-GBP: FHS at 0.99 (0.8183) and GARCH-skt at 0.995 (0.9697). On the held-out units EVT minus FHS at 0.99 is +0.0000 [-0.0060, +0.0057]. EVT minus skt at 0.995 is +0.0156 [-0.0013, +0.0318]. The upper end is above δ = 0.010, so the result is inconclusive and BASE is 1. EVT beats GARCH-N, unconditional EVT and HS beyond noise (Holm p < 0.001). It ties GARCH-t and beats the raw GBM, a weak ML arm: it was tuned only on the 0.99 pinball loss with 30 trials. At sweep level 0.999, skt beats EVT on five units: EVT minus skt is +0.096 [+0.030, +0.165] (unadjusted p = 0.01). That level is outside the pre-set C7 rule. Had it been inside, BASE would be 0. |
| COST | 1 | 1 | The reason changed from "no code" to the following. Public data, with sha256 checks in `fetch.py`. `uv.lock` exists, and `pyproject.toml` pins lower bounds only. The commands are `uv sync`, `fetch`, `pytest` and `run --part base` (593 s on 8 processes on a Ryzen 7 7700 desktop; no laptop timing), then one command per ablation. Ablations a3, a4, a7 and a9 have no measured time (estimate about 2.5 h). The two pod archives in `data/pod/` hold only the sync and fetch logs. `timings.txt` shows `fetch exit 1` after about 197 s in both runs, with a `TimeoutError` on the second file (the first file passed its hash check). So a rerun from public inputs failed twice on a cloud host. The Fama/French licence is revocable. |
| UNC | 2 | 2 | The pre-set rule applies: C2 matches (no cell rejected after Holm over 19 cells) and C8 matches (p > 0.05 in 5 of 5 units, smallest 0.058). The ES bootstrap test rejects EVT in R-SP at 0.99 and 0.995 (p = 0.018 and 0.011), as in the source. Limit: see red flag 1. |

**Score: claimed 10 / 14 (71 %), verified 9 / 14 (64 %).** Verdict: elegant, provisional until a3, a4, a7 and a9 land.
Flags: none of proxy-optimised; BASE gate not triggered. The only changed row is THEORY (2 to 1).

#### Contrast rows (verified pass only)

I did not read Hansen 1994, Barone-Adesi et al. 1999 or Patton et al. 2019 here, so I give no claimed pass for these
two arms. The scores come from this case's runs. COST is scored for the shared pipeline (1 for both).

| Code | GARCH-skt (Hansen skewed t) | FHS |
|---|---|---|
| GOAL | 1. ML on innovations, evaluated on violations and FZ0. | 1. The tail pair is the empirical minimiser of FZ0 on the residuals, but the scale comes from the Gaussian filter. |
| THEORY | 1. A named family with a power-law tail, so the 1/η tail-index link to the same theorem holds. No goodness-of-fit check of the skt innovations was run (`diagnostics` covers the Gaussian filter only). | 1. The method is consistent for the residual quantile (the filter's i.i.d. checks are the same as EVT's). It cannot extrapolate past the window. |
| PARAMS | 1. Six parameters (φ, ω, α, β, η, λ). Only median degrees of freedom are quoted in the write-up, with no spread, and `results/` does not hold them. | 1. Four filter parameters, no tail parameters. The filter's persistence range is wide (same as EVT). |
| READ | 2. η gives the tail index, λ the asymmetry, and the closed-form ES/VaR ratio follows. | 2. VaR = σ × (m+1)th largest residual; ES = the mean of the m largest. |
| BASE | 1. Held-out skt minus FHS: 0.99 -0.0077 [-0.0182, +0.0027]. At 0.995 it is -0.0345 [-0.0543, -0.0133] (p = 0.007, Holm 0.175). EVT minus skt is +0.0156 [-0.0013, +0.0318]. Five-unit EVT minus skt at 0.999 is +0.096 [+0.030, +0.165], unadjusted. A tie at the plan's levels and an unadjusted lead at 0.999 give 1 by the take-the-lower rule. | 0 at 0.995 and above. EVT minus FHS: held-out 0.995 -0.0189 [-0.0323, -0.0061] (Holm 0.253). Five-unit 0.995 -0.0117 [-0.0197, -0.0043] and 0.999 -0.0731 [-0.1006, -0.0483]. At 0.99 it ties both EVT and skt. Kupiec fails at 0.995 in 4 of 5 units (p = 0.011, 0.003, 0.042, 0.041). At 0.999 it fails in R-SP, H-Mkt and H-GBP (p = 0.0002, 0.0002, 0.014). |
| COST | 1 | 1 |
| UNC | 2. Every per-unit binomial cell at 0.99, 0.995 and 0.999 has p > 0.14. Christoffersen cc at 0.99 and 0.995 passes in 5 of 5 units; at 0.999 it fails in R-SP (0.010). Pooled market counts: 238 vs 239 expected at 0.99, 113 vs 119.5 at 0.995, 28 vs 23.9 at 0.999. Pooled sterling at 0.999: 10 vs 10.3 (my sums from `calibration_base.csv`, outside the plan's tests). The ES test rejects skt in R-SP at 0.99 and 0.995 (p = 0.021 and 0.008). | 1. By the same rule as EVT (C2 and C8): the C8 analogue passes in 5 of 5 units at 0.99 (smallest p = 0.053). The C2 analogue fails. R-SP at 0.999 has p = 0.0002, and 0.0002 × 19 is about 0.004, so it would be rejected after Holm over 19 cells. |
| **Score** | **9 / 14 (64 %), elegant.** Ties EVT in total. | **7 / 14 (50 %). BASE = 0 triggers the gate: verdict "simplification".** At 0.99 alone BASE would be 1 (a tie) and the total 8 / 14 (57 %), partly elegant. |

Reading the contrast: EVT and skt tie on the rubric. The Lessons claim that skt is "as good or better than the GPD on
100 of 1,000 residuals" holds: skt matches EVT up to 0.995 and wins at 0.999. FHS is the version of the method that
drops the tail theorem, and it loses the tail it was meant to price.

#### Red flags found in the code and write-up

1. **The C2 verdict depends on the family.** Holm over 19 cells passes, but 13 of those cells have power below 0.35
   even at the unadjusted level. If only the six pooled cells (the only ones with power) form the family, Holm rejects
   the market and sterling 0.999 cells (adjusted about 0.019 and 0.047). Pooled market at 0.995 is 145 vs 119.5
   (p = 0.025, unadjusted). The key claim "calibrated at 99 % and above" holds at 0.99 and 0.995. At 0.999 it holds by
   the rule alone, and the pooled data lean against it. This touches UNC and THEORY.
2. **A reading is stated before its own precondition is met.** "Theorem reading holds in part" requires ablations 3
   and 4 to leave the pattern in place. Window n and the GJR filter are pending.
3. **Unadjusted far-tail comparisons.** "EVT beats FHS beyond noise at 0.995" rests on a five-unit interval
   (p = 0.01) that is outside any Holm family. The held-out Holm p is 0.253. The five units are two series, so
   independence is limited.
4. **The competitor choice was a coin flip.** The margin of 0.001 to 0.002 decides FHS versus skt on R-SP and R-GBP.
   The write-up discloses this. A bad pick would have given EVT an easier BASE reading.
5. **FHS at 0.999 is degenerate.** With n = 1000, m = 1: VaR is the second-largest residual and ES the largest
   (`empirical_tail`). No smoothed or interpolated FHS was tried. "EVT beats FHS at 0.999" is partly a statement about
   that plain variant.
6. **Little diagnostic power.** The KS check passes 100 % by construction. Ljung-Box was sampled every 20th window.
7. **Two series, one seed.** The tail comparison rests on market and sterling; a9 would address this. Bootstrap seed
   is fixed, and the GBM search uses a single random-search seed.
8. **The tolerance is loose.** C1 allows ±2 binomial s.d. and 24 of 24 cells pass. This reproduces on proxies (CRSP
   value-weighted standing in for the S&P 500, H.10 with US holidays dropped). Only the qualitative pattern is
   reproduced.

No leakage found. `test_no_look_ahead` covers all arms including the GBM features. The GBM trains only on rows whose
target is known at the origin. Competitor selection uses the replication units only. The held-out units are scored
afterwards.

Case owner's note on red flag 1: the power figure holds at Holm's first step over 19 cells (p <= 0.0026), where no
single-unit cell exceeds about 0.30 against 1.3 times nominal; at the unadjusted 0.05 level R-SP at 0.99 has power
0.66 (Reproduction, Screen). The flag's conclusion stands.

Case owner's note on the GARCH-skt PARAMS cell: since this pass, `results/metrics_shape.json` (`run --part shape`)
holds the skewed t's degrees of freedom per unit with their 5th and 95th percentiles (medians 4.6 to 8.8; the 95th
percentile reaches 69 to 258 in R-SP, H-Mkt and H-GBP, where some windows are close to normal) and the placement of
the 1987 tail index among the R-SP windows.

#### Open checks

- **BASE and UNC:** run a9 (14 more units) with a pre-registered 0.999 level and a Holm family restricted to pooled
  cells.
- **THEORY:** a3 (window n) and a4 (GJR filter).
- **COST:** time `run --part base` on a 4-core laptop.
- **COST:** diagnose the pod fetch timeout. A fetch that fails on a cloud host weakens the "reproducible from public
  inputs" claim.

**Verdict:** elegant, 9 / 14 (64 %) verified, down from 10 / 14 claimed, and tied with GARCH-skt. FHS scores 7 / 14
and gets "simplification" at 0.995 and above.

**Weakest evidence:** BASE. C7 is inconclusive (half-width 0.017 at 0.995 against δ = 0.010). The write-up's far-tail
readings (EVT over FHS, EVT behind skt at 0.999) are unadjusted.

**Check that would settle it:** a9's 14 extra units, scored at 0.99, 0.995 and 0.999 with the pre-set C7 rule and a
pre-declared Holm family.

Reworded for the writing rules, meaning unchanged: one phrase of contrastive negation each in the BASE row (now "a
weak ML arm"), the COST row ("desktop; no laptop timing"), the GARCH-skt UNC cell of the contrast table ("outside the
plan's tests"), red flag 1 ("by the rule alone, and the pooled data lean against it") and red flag 8 ("standing in for
the S&P 500"). The judge's headings sit one level down under this subsection; the two "Case owner's notes" are the
only added text.

#### Final rescore after ablations 3, 4, 7 and 9 (independent judge, 2026-12-17)

##### Verification of the case owner's reports

All three reports match the files.

1. **a9, C7 rule at 0.995: confirmed.** `metrics_a9.json` `combined` gives EVT minus skt at 0.995 = +0.01445 [+0.00555, +0.02486].
   - The interval is above 0 and its upper end exceeds δ = 0.010, so the pre-set rule reads contradicted.
   - EVT minus skt is also above 0 beyond noise at 0.975 (+0.0038 [+0.0010, +0.0067]), 0.99 (+0.0077 [+0.0030, +0.0131]) and 0.999 (+0.089 [+0.043, +0.144]).
   - At 0.95 the interval's lower end is +0.00003, so it is borderline.
   - EVT minus FHS is below 0 at all five levels (0.99: -0.0040 [-0.0061, -0.0019]).
2. **a9, calibration at 0.999: confirmed.**
   - EVT's binomial p at 0.999 is below 0.05 in 13 of 14 units (only the Australian dollar, 0.057, is above).
   - I re-ran Holm over 42 cells on the stored p-values. The seven smallest, all at 0.999, pass their thresholds: CAD 4e-5, Telecom 5e-5, yen 1.1e-4, HiTec 3.6e-4, then Durables, Energy and Health at 1.2e-3. The eighth (Other, 2.2e-3) fails, and no 0.99 or 0.995 cell is small enough to interleave. That gives 7 rejected, matching `evt_holm_rejections_0.99_up: 7`.
   - GARCH-skt has no rejection. Its smallest 0.999 p is 0.0025 (CAD, 25 violations against 12.5 expected), against a Holm first-step threshold of 0.0012. Unadjusted, skt falls below 0.05 in three of 14 units at 0.999 (Telecom 0.043, CAD 0.0025, Australian dollar 0.030).
   - The expected 0.999 total of 294.8 is right. I did not re-sum the 517 observed EVT violations.
3. **a3, n = 2000 ties FHS: confirmed from 0.975 up, with one nuance at 0.95.**
   - `EVT_n2000-FHS_n2000` at 0.95 is +0.00004 [+0.00001, +0.00008]. The interval excludes 0, but the size is negligible.
   - At 0.975, 0.99, 0.995 and 0.999 every interval contains 0 (0.995: [-0.0099, +0.0007]; 0.999: [-0.0265, +0.0165]).
   - "Ties at every level" should therefore read "ties from 0.975". The README already says "from 0.975".
   - The n = 2000 comparison covers four units only.

##### Verified scorecard (pass: claimed, previous verified, final verified)

| Code | Claimed | Previous verified | Final verified | Evidence for the final score |
|---|---|---|---|---|
| GOAL | 1 | 1 | 1 | Unchanged. The filter and tail are fitted by likelihood; neither fit uses FZ0. Ablation 5 shows direct FZ0 optimisation buys nothing. |
| THEORY | 2 | 1 | 1 | Unchanged. The pre-set rule still gives 1. a3 weakens the case further. The GPD gain over the empirical tail disappears at n = 2000 (a short-window gain). The GPD tail under-predicts 0.999 losses on 14 new units (counts 1.5 to 2.4 times nominal). |
| PARAMS | 1 | 1 | 1 | Unchanged. The median standard error of ξ̂ is about 0.10. |
| READ | 2 | 2 | 2 | Unchanged. ξ and α₁+β keep their meanings. |
| BASE | 1 | 1 | **0** | See below. |
| COST | 1 | 1 | 1 | Unchanged. Public data and `uv.lock`, but the pod could not fetch from FRED and needed copied raw data. The README says the a3, a4, a7 and a9 timings were taken on the pod, and a9 took 134 s. |
| UNC | 2 | 2 | 2 | Kept at 2 by Axel's decision: the pre-set rule (C2 and C8 match on the five main units) governs. The judge proposed 1 for the out-of-sample 0.999 failure (see below). |

**Score: claimed 10/14 (71 %), previous verified 9/14 (64 %), final verified 8/14 (57 %).**

**Verdict: simplification** (BASE gate), which I recommend.

**BASE 1 to 0.** The strongest baseline, GARCH-skt, beats EVT beyond noise on the judged score in three places:
- a9: from 0.975 up on 14 units (above).
- a4, under the GJR filter, on the five main units: +0.0040 / +0.0041 / +0.0081 / +0.019 / +0.124, intervals above 0 at every level.
- Five units at 0.999: +0.096 [+0.030, +0.165].

The main-unit held-out test (C7) stays inconclusive at 0.99 and 0.995. The README itself maps the a9 outcome to BASE 0.
The rubric says a method that loses to a strong baseline beyond noise scores 0, and the gate then gives
"simplification". I take the lower score when hesitating.

Two caveats on this reading:
- The effect sizes at 0.99 and 0.995 are small, 0.008 to 0.015 of FZ0.
- The 14 units share calendars, so they are not independent. The block bootstrap uses the union calendar, which partly handles this.

**UNC: the judge proposed 2 to 1; kept at 2.** This is a judgement call.
- The pre-set rule (C2 and C8 match on the five units) still gives 2. If you hold to that rule, the total is 8/14 (57 %, partly elegant), and the gate still gives "simplification".
- I lowered it because the method's calibration claim fails out of sample at 0.999. EVT is rejected in 7 of 42 cells, and at 0.999 the pooled market and sterling cells on the main units are unadjusted rejections (p = 0.003 and 0.009).
- The rubric asks for calibrated uncertainty. On this evidence the method is calibrated only up to 0.995.

Decision (Axel, 2026-12-17): UNC follows the pre-set rule (C2 and C8 on the five main units) and stays 2; the judge
proposed 1 for the out-of-sample 0.999 failure. The final verified score is 8/14 (57 %), and the BASE gate gives
"simplification" either way.

##### Contrast rows (final, verified)

| Code | GARCH-skt (previous 9/14) | FHS (previous 7/14) |
|---|---|---|
| GOAL | 1 | 1 |
| THEORY | 1 | 1 |
| PARAMS | 1. Six parameters, and the spread of η is not in `results/`. | 1 |
| READ | 2 | 2 |
| BASE | **2** (was 1). It leads EVT beyond noise at 0.975 and above on 14 units (a9), at every level under GJR (a4), and at 0.999 on five units. It ties at 0.99 and 0.995 on the held-out main units. EVT ahead of FHS by the same a9 intervals implies skt ahead of FHS too, but I did not compute that comparison directly. | 0. EVT beats it beyond noise at 0.995 and 0.999 on five units and on 14 units. 33 of 42 calibration cells are rejected on the 14 new units. At n = 2000 it ties EVT from 0.975 (a3), so the failure is a short-window effect. |
| COST | 1 | 1 |
| UNC | 2. No rejection after Holm over 42 cells. Counts at 0.99, 0.995 and 0.999 are 3009, 1491 and 360. Three of 14 units fall below 0.05 unadjusted at 0.999, which keeps this a close call. | 1. It passes the Christoffersen conditional-coverage analogue at 0.99. It fails at 0.995 and above. |
| **Score** | **10/14 (71 %), elegant** | **7/14 (50 %), simplification** |

GARCH-skt now ranks above GARCH-EVT. It has the same parameter count, a closed-form tail, and better far-tail coverage
on new data.

Case owner's note: since the first pass, `results/metrics_shape.json` holds the 5th, 50th and 95th percentiles of the
skewed t's η per unit (the note under the first pass), and the 517 is the sum of the 14 per-unit EVT counts at 0.999
in `results/metrics_a9.json`.

##### Does the status "reproduced" still fit?

Yes, mechanically. The verdict rule reads "reproduced when C1 to C6 match". C1 to C8 are defined on the five main
units and still hold.
- The source's claims are checked at 0.95, 0.99 and 0.995 only; 0.999 is the case's own extension.
- a9 is an out-of-sample extension outside those claims.

Two wording risks remain for a reader who sees only the label:
- The README states C2 as "calibrated at 99 % and above". On the 14 new units that fails at 0.999. I suggest the C2 row say "99 % and 99.5 % hold on 19 cells and on 14 new units; 0.999 holds on the five main units by the Holm rule (p = 0.061) and fails on the new ones".
- The ablation row for a3 and the Lessons should keep the "from 0.975" wording.

The plan's own sentence in Limits ("the scores that read the ablations are the judge's to revise") is consistent with
this split.

**Verdict:** simplification (BASE gate). GARCH-EVT scores 8/14 verified (UNC kept at 2 by the pre-set rule), down
from 10/14 claimed. GARCH-skt scores 10/14 and the case is `reproduced` as a replication of the source.

**Weakest evidence:** UNC, which is a judgement call between 1 and 2. It turns on whether the pre-set C2 and C8 rule
or the 0.999 failure on new data governs; Axel's decision applied the pre-set rule. BASE is next, because the gate
rests on an ablation outside the pre-registered tests.

**Check that would settle it:** a pre-registered 0.999 test with one fixed Holm family, run on units that share no
calendar. Run that family for EVT and skt, and also compute a9's skt minus FHS and skt minus EVT directly under the
same bootstrap.

Reworded, meaning unchanged: the GOAL row ("fitted by likelihood; neither fit uses FZ0") and the weakest-evidence line
("an ablation outside the pre-registered tests"), one contrastive negation each. Changed for Axel's UNC decision: the
UNC row's final score (2, the judge's 1 noted), the score line (8/14, 57 %), the UNC heading ("proposed 2 to 1; kept
at 2"), the decision paragraph after the UNC bullets, and the totals in the verdict and weakest-evidence lines. The
judge's "## Three lines" heading became the three bold lines above, and his other headings sit two levels down. The
case owner's note is the only other added text.

## Results

Targets and tolerances, fixed before any model ran. Evaluation units (test days are the days whose forecast is
scored):

| Unit | Series | Test days | Count | Role |
|---|---|---|---|---|
| R-SP | French market, the source's S&P 500 window 1960-01-04 to 1993-06-30 | 1963-12-24 to 1993-06-30 (after the window's first 1,000 returns) | 7,428 | replication; the source has 7,414 |
| R-GBP | H.10 dollar-sterling, the source's window 1980-01-02 to 1996-05-31 | 1983-12-27 to 1996-05-31 | 3,124 | replication; the source has 3,274 |
| H-Mkt | French market | 1993-07-01 to 2024-12-31 | 7,932 | held out (after the source's sample) |
| H-GBP | H.10 dollar-sterling | 1996-06-03 to 2024-12-31 | 7,169 | held out |
| P-Mkt | French market | 1929-11-13 to 1959-12-31 | 8,540 | before the source's sample |

Each unit is a slice of one rolling run over the full series (market test days 1929-11-13 to 2024-12-31, 24,900 days;
sterling 1976-06-28 to 2024-12-31, 12,172 days); a forecast depends only on its trailing window, so slicing changes
nothing. Counts in the replication units are compared with the source after rescaling to its test length,
$\tilde V = V \times |T_{\text{source}}| / |T_{\text{repro}}|$.

- **C1, Table 2 rebuilt** (24 cells: 4 methods x 3 levels x 2 replication units). Statistic: $\tilde V$ per cell.
  Tolerance per cell: $|\tilde V - V_{\text{source}}| \le 2\sqrt{N q(1-q)}$ with $N$ the source's test length (two
  binomial standard deviations, room for a different index and vendor on the same days). Combined: the number of
  cells within tolerance.
- **C2, the key claim: the method is calibrated at 99 % and above.** Statistic: the exact two-sided binomial p-value
  of conditional EVT in 13 per-unit cells: R-SP and R-GBP at 0.99 and 0.995 (the source's cells), and H-Mkt, H-GBP and
  P-Mkt at 0.99, 0.995 and 0.999; plus exact binomial tests on the pooled market units (P-Mkt, R-SP, H-Mkt: 23,900
  days) and the pooled sterling units (R-GBP, H-GBP: 10,293 days) at 0.99, 0.995 and 0.999 (6 cells, disjoint days
  within a series), in the same Holm family (19 cells); report each cell's power against 1.3 times nominal. The
  per-unit cells alone would almost never reject at Holm's first step (p <= 0.05/19 = 0.0026): power 0.30 at R-SP
  0.99, 0.03 at R-GBP 0.995, 0.02 at H-GBP 0.999; the pooled cells reach 0.91 (market 0.99), 0.52 (market 0.995) and
  0.44 (sterling 0.99) at that step (screen, power bullet). Combined by Holm's step-down adjustment at family level
  0.05 over the 19 cells, with the unadjusted p-values reported. Matches when no cell is rejected after adjustment and
  each of the 4 replication cells has unadjusted p > 0.05 (the source's own verdicts: 0.91, 0.36, 0.72, 0.26).
  Contradicted when any cell is rejected after adjustment; partial when only a replication cell fails unadjusted.
- **C3, the conditional normal fails at 99 % and above.** Same test, GARCH-N, 10 cells at $q \in \{0.99, 0.995\}$ (4
  replication, 6 new). Matches when it has too many violations with p <= 0.05 in all 4 replication cells and in at
  least 5 of the 6 new cells. Contradicted when it is rejected in fewer than 5 of the 10.
- **C4, closest to the mark.** Among the four Table 2 methods, the one whose count is nearest the expected count
  $|T|\alpha$ (ties shared), in the 6 replication cells. The source: EVT closest or tied in 5 of these 6 (normal
  closest at 0.95 for sterling); its text claims 11 of 15 over all five series. Matches when EVT is closest or tied in
  at least 4 of 6.
- **C5, expected shortfall** (the source's test, Section 4.3). On violation days, exceedance residuals
  $r_{t+1} = (x_{t+1} - \widehat{\mathrm{ES}}^t_q)/\hat\sigma_{t+1}$ (raw $x_{t+1} - \widehat{\mathrm{ES}}^t_q$ for
  arms without $\hat\sigma$); one-sided bootstrap test of mean 0 against mean > 0 (Efron and Tibshirani 1993, p. 224):
  centre the residuals, resample them 9,999 times, compare the studentised mean, $p = (1 + \#\{t^* \ge t\})/10000$.
  Cells: EVT and GARCH-N in the 6 replication cells. Matches when GARCH-N has p < 0.01 in all 6, EVT has p > 0.05 in
  the 3 sterling cells, and EVT has p <= 0.10 in the R-SP cells at 0.99 and 0.995 (the source's finding that the ES
  of the index is underestimated).
- **C6, the shape of the tail around the 1987 crash.** The source's Table 1 comes from one 1,000-day S&P 500 window
  containing October 1987, dates unstated. Statistic: the median $\hat\xi$ over the 1,000 R-SP windows that contain
  1987-10-19 (forecast origins 1987-10-19 to 1991-10-01), for the loss tail and for the gain tail (GPD on $-z$).
  Matches when the loss median lies in $0.224 \pm 2 \times 0.122 = [-0.020, 0.468]$, the gain median in
  $-0.096 \pm 2 \times 0.090 = [-0.276, 0.084]$, and the loss $\hat\xi$ exceeds the gain $\hat\xi$ in more than half
  of the windows.
- **C7, the joint score against the strongest baseline** (the case's own test; it decides the verified BASE).
  Strongest competitor $C_\alpha$: among GARCH-t, GARCH-skt, FHS and GBM, the lowest mean FZ0 averaged over R-SP and
  R-GBP at that $\alpha$, chosen on the replication units before the held-out units are scored. Statistic: the
  equal-weight mean over H-Mkt and H-GBP of the per-unit mean of $S(\text{EVT}) - S(C_\alpha)$, at
  $\alpha \in \{0.01, 0.005\}$. Uncertainty: 90 % percentile interval from a moving-block bootstrap with blocks of 60
  business days drawn on the union calendar of the two units (the same dates for both, which keeps their crisis
  co-movement), 2,000 resamples; Diebold-Mariano t-statistics with Newey-West (20 lags) per unit beside it. Reading:
  interval below 0 at both levels, EVT beats (BASE 2); interval containing 0 at some level and above 0 at neither,
  a tie (BASE 1); above 0 at either level, EVT loses (BASE 0). Matches (the candidate's claim that EVT ties or beats)
  when the interval lies above 0 at neither level and its upper end lies below $+\delta$ at both, $\delta = 0.010$
  (the expected FZ0 cost of scaling a correct VaR and ES by about 1.08 under a standardised t(4)); contradicted when
  the interval lies above 0 at either level (the BASE 0 reading); inconclusive otherwise. Report the interval
  half-width. Power: under a standardised t(4), two forecasts 5 % apart in scale differ by 0.004 to 0.005 in expected
  FZ0 at both levels (checked by numerical integration), while the review's simulation over the 15,101 held-out days
  gives a 90 % half-width of 0.007 to 0.011, so a tie alone would admit any competitor within about 15 % of EVT; the
  margin $\delta$ bounds that. Every other pairwise difference is reported with Holm-adjusted p-values from the same
  bootstrap.
- **C8, conditional coverage** (the case's own test). Christoffersen $LR_{cc}$, EVT at 0.99, Monte Carlo p-values in
  the 5 units. Matches when p > 0.05 in at least 4 of 5.

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1 | violation counts, 24 cells, rescaled | Table 2, p. 291 (sub-table below) | 24 of 24 cells within tolerance; largest gap GARCH-N at R-SP 0.95 (352 rescaled against 384, tolerance 37.5); 23 of 24 binomial verdicts as printed (GARCH-t at R-SP 0.995 rejected here, p = 0.035, against 0.22) | at least 20 of 24 cells within $2\sqrt{Nq(1-q)}$ | match |
| C2 (key) | exact binomial p of conditional EVT, 19 cells (13 per unit, 6 pooled) | "On no occasion does our approach ... lead to rejection" (p. 290) | 99 % and 99.5 % hold on 19 cells and on 14 new units; 0.999 holds on the five main units by the Holm rule (p = 0.061) and fails on the new ones (ablation 9: 7 of 14 units rejected at 0.999 after Holm over 42 cells). Detail: none rejected after Holm; replication cells p = 0.78, 0.18, 0.80, 0.45; smallest Holm p 0.061 (pooled market at 0.999: 40 violations against 23.9 expected, unadjusted p = 0.003) | none rejected after Holm over 19 cells, and p > 0.05 in the 4 replication cells | match |
| C3 | exact binomial p of GARCH-N, 10 cells at 0.99 and 0.995 | rejected in 9 of 10 cells at q >= 0.99, all 4 replication cells at p = 0.00 (Table 2) | rejected for too many violations in all 10 cells, p < 0.001 in each; counts 1.6 to 3.1 times the expected ones | rejected (too many) in all 4 replication cells and at least 5 of 6 new cells | match |
| C4 | nearest count to expected, 6 replication cells | EVT closest or tied in 5 of 6 (Table 2); 11 of 15 overall (p. 290) | EVT closest or tied in 4 of 6 (GARCH-t closest at R-SP 0.95, unconditional EVT at R-GBP 0.95, a tie with it at R-GBP 0.99) | EVT closest or tied in at least 4 of 6 | match |
| C5 | ES exceedance-residual bootstrap test, 6 replication cells | EVT: sterling p = 0.28, 0.26, 0.62; S&P p = 0.06, 0.01, 0.01; normal p much below 0.01 (Table 4, p. 295; p. 294) | EVT: sterling p = 0.30, 0.14, 0.30; R-SP p = 0.079, 0.018, 0.011; GARCH-N p = 0.0001 in all 6 (the floor of 9,999 resamples) | normal p < 0.01 in all 6; EVT p > 0.05 in 3 sterling cells; EVT p <= 0.10 at R-SP 0.99 and 0.995 | match |
| C6 | median $\hat\xi$, 1,000 windows containing 1987-10-19 | losses 0.224 (s.e. 0.122), gains -0.096 (0.090) (Table 1, p. 282) | losses 0.257 (5th to 95th percentile 0.212 to 0.324), gains -0.122 (-0.169 to -0.052); loss above gain in 1,000 of 1,000 windows | loss in [-0.020, 0.468], gain in [-0.276, 0.084], loss > gain in most windows | match |
| C7 | mean FZ0 difference EVT minus strongest competitor, H-Mkt and H-GBP, $\alpha$ = 0.01 and 0.005 | case's own test; Kuester et al. 2006 (abstract): GARCH-EVT hybrid best, FHS variant close; Patton et al. 2019 (Section 5.2): at $\alpha$ = 0.01 GARCH-FZ best then FHS, EVT left out (footnote 6) | competitors chosen on R-SP and R-GBP: FHS at 0.01, GARCH-skt at 0.005; at 0.01 +0.0000 [-0.0060, +0.0057], at 0.005 +0.0156 [-0.0013, +0.0318] (half-widths 0.006 and 0.017; Diebold-Mariano t +1.39 and +0.88 at 0.005) | 90 % interval above 0 at neither level, upper end below +0.010 at both | inconclusive (upper end above +0.010 at 0.005); BASE 1 |
| C8 | Christoffersen $LR_{cc}$, EVT at 0.99, 5 units | case's own test (the source cites Christoffersen et al. 1998 in footnote 6) | Monte Carlo p = 0.94 (R-SP), 0.78 (R-GBP), 0.058 (H-Mkt), 0.23 (H-GBP), 0.95 (P-Mkt) | Monte Carlo p > 0.05 in at least 4 of 5 units | match (5 of 5) |

Verdict: `reproduced`. C1 to C6 match and C2 is not contradicted. The case's own tests: C7 is inconclusive with
BASE 1 under the rule fixed before the run (EVT ties FHS at 0.01 within 0.006 and trails GARCH-skt at 0.005 by a
difference the interval cannot separate from 0 or bound below +0.010); C8 and C2 both match, so UNC 2. The THEORY and
PARAMS rules of the Protocol give 1 and 1 (details under Results of the run). The independent judge's final verified
score, after the ablations, is 8/14 (57 %) with verdict simplification by the BASE gate: GARCH-skt beats the method
beyond noise on 14 more units (ablation 9) and under the GJR filter (ablation 4). On the same rubric GARCH-skt scores
10/14 (Why it is elegant, Verified pass).

C1 reproduced (counts on the reproduction's test days, rescaled count in brackets, against the source's count):

| Unit | q | Expected here | Cond. EVT | Cond. normal | Cond. t | Uncond. EVT |
|---|---|---|---|---|---|---|
| R-SP (T = 7428) | 0.95 | 371.4 | 379 (378.3) vs 366 | 353 (352.3) vs 384 | 378 (377.3) vs 404 | 393 (392.3) vs 402 |
| R-SP | 0.99 | 74.3 | 77 (76.9) vs 73 | 117 (116.8) vs 104 | 90 (89.8) vs 78 | 92 (91.8) vs 86 |
| R-SP | 0.995 | 37.1 | 46 (45.9) vs 43 | 71 (70.9) vs 63 | 51 (50.9) vs 45 | 50 (49.9) vs 50 |
| R-GBP (T = 3124) | 0.95 | 156.2 | 160 (167.7) vs 151 | 165 (172.9) vs 169 | 175 (183.4) vs 186 | 158 (165.6) vs 156 |
| R-GBP | 0.99 | 31.2 | 33 (34.6) vs 35 | 59 (61.8) vs 56 | 40 (41.9) vs 40 | 33 (34.6) vs 35 |
| R-GBP | 0.995 | 15.6 | 19 (19.9) vs 21 | 36 (37.7) vs 41 | 21 (22.0) vs 21 | 21 (22.0) vs 21 |

C1 targets (Table 2, p. 291). Expected counts as printed; tolerance $2\sqrt{Nq(1-q)}$ at the source's $N$.

| Unit | q | Expected | Cond. EVT | Cond. normal | Cond. t | Uncond. EVT | Tolerance (+/-) |
|---|---|---|---|---|---|---|---|
| R-SP (N = 7414) | 0.95 | 371 | 366 | 384 | 404 | 402 | 37.5 |
| R-SP | 0.99 | 74 | 73 | 104 | 78 | 86 | 17.1 |
| R-SP | 0.995 | 37 | 43 | 63 | 45 | 50 | 12.1 |
| R-GBP (N = 3274) | 0.95 | 164 | 151 | 169 | 186 | 156 | 24.9 |
| R-GBP | 0.99 | 33 | 35 | 56 | 40 | 35 | 11.4 |
| R-GBP | 0.995 | 16 | 21 | 41 | 21 | 21 | 8.1 |

The DAX, BMW and gold columns of Table 2 have no public stand-in with a clear licence; they stay fixed references
from the source.

Verdict rule: `reproduced` when C1 to C6 match; `not-reproduced` when C2 is contradicted; `partly-reproduced`
otherwise. C7 and C8 test the case's own extensions: they set the verified BASE and UNC and leave the status
unchanged.

### Results of the run

All numbers come from `results/metrics.json` (main comparison) and `results/metrics_<part>.json` (ablations); score
differences are equal-weight means over units of the per-unit mean FZ0 difference, with 90 % moving-block bootstrap
intervals (blocks of 60 business days, 2,000 resamples); negative means the first arm scores better.

**Held-out joint score, H-Mkt and H-GBP** (the C7 family; Holm over the 56 pairwise comparisons at 0.99 and 0.995):

| EVT minus | 0.99 | 0.995 |
|---|---|---|
| GARCH-N | -0.084 [-0.116, -0.051], Holm p < 0.001 | -0.168 [-0.230, -0.103], Holm p < 0.001 |
| GARCH-t | -0.010 [-0.022, +0.002] | -0.009 [-0.030, +0.011] |
| GARCH-skt | +0.008 [-0.001, +0.016] | +0.016 [-0.001, +0.032] |
| FHS | +0.000 [-0.006, +0.006] | -0.019 [-0.032, -0.006], unadjusted p = 0.011, Holm 0.25 |
| unconditional EVT | -0.302 [-0.468, -0.182] | -0.380 [-0.596, -0.222] |
| HS | -0.314 [-0.484, -0.187] | -0.413 [-0.642, -0.239] |
| GBM | -0.045 [-0.091, -0.010] | -0.041 [-0.107, +0.011] |

The competitor was chosen on R-SP and R-GBP by mean FZ0 before the held-out units were scored: at 0.99 FHS 0.8183,
GARCH-skt 0.8195, GARCH-t 0.8222, GBM 0.9636; at 0.995 GARCH-skt 0.9697, FHS 0.9720, GARCH-t 0.9745, GBM 1.0604. The
margins of 0.001 and 0.002 make the choice close to arbitrary; GARCH-skt is level with or ahead of EVT at both levels.
Block length moves the C7 intervals little (half-widths 0.0057 and 0.0170 at 20 days, 0.0064 and 0.0166 at 250,
against 0.0059 and 0.0165 at 60).

**Calibration far in the tail.** At 0.999 EVT's VaR is violated more often than nominal in all five units (R-SP 14
against 7.4 expected, R-GBP 6 against 3.1, H-Mkt 13 against 7.9, H-GBP 14 against 7.2, P-Mkt 13 against 8.5); pooled,
40 against 23.9 for the market (p = 0.003, Holm 0.061) and 20 against 10.3 for sterling (p = 0.009). GARCH-skt gives
28 and 10 on the same pooled days. GARCH-N is rejected in every cell at 0.975 and above in the held-out units.

**Diagnostics behind THEORY and PARAMS** (Ljung-Box, KS and the bound over every 20th window, as the rule reads
"over sampled windows"; standard error and percentiles over all windows of the unit):

| Unit | Ljung-Box z and z^2 both pass | z alone | z^2 alone | bound binds | KS passes | median s.e. of $\hat\xi$ | $\hat\alpha_1+\hat\beta$, 5th to 95th pct | $\hat\xi$, 5th / 50th / 95th pct | THEORY | PARAMS |
|---|---|---|---|---|---|---|---|---|---|---|
| R-SP | 66 % | 72 % | 93 % | 0 % | 100 % | 0.101 | 0.915 to 0.996 | -0.25 / -0.07 / 0.30 | 1 | 1 |
| R-GBP | 100 % | 100 % | 100 % | 0 % | 100 % | 0.099 | 0.965 to 0.993 | -0.22 / -0.14 / 0.11 | 2 | 2 |
| H-Mkt | 78 % | 99 % | 79 % | 0.3 % | 100 % | 0.105 | 0.903 to 0.995 | -0.27 / 0.03 / 0.17 | 1 | 1 |
| H-GBP | 97 % | 98 % | 99 % | 5.3 % | 100 % | 0.096 | 0.884 to 0.999 | -0.33 / -0.06 / 0.18 | 1 | 1 |
| P-Mkt | 48 % | 49 % | 91 % | 6.3 % | 100 % | 0.104 | 0.757 to 1.000 | -0.14 / 0.04 / 0.20 | 1 | 1 |

Under the rules fixed before the run (every unit must pass), THEORY 1 and PARAMS 1. The failures: serial correlation
left in the market residuals before 1993 (the AR(1) mean removes lag 1 only; the broad index's non-synchronous
trading spreads over several lags), volatility clustering left in $z^2$ in H-Mkt, the persistence bound binding in
more than 5 % of H-GBP and P-Mkt windows, and window-to-window ranges of persistence above 0.05 everywhere except
R-GBP. No GARCH fit failed, needed a retry or was carried forward; no $\hat\xi$ fit ended on a bound; no forecast was
clipped.

**Ablations** (score differences over all five units unless stated; levels 0.95 / 0.975 / 0.99 / 0.995 / 0.999):

| # | Arm | Result | Reading |
|---|---|---|---|
| 1 | filter gain, FHS minus HS | -0.162 / -0.196 / -0.256 / -0.294 / -0.402, all intervals below 0 | the filter carries most of the gain |
| 1 | GPD gain on filtered residuals, EVT minus FHS | -0.0013 [-0.0020, -0.0005] / +0.0001 / -0.0008 [-0.0044, +0.0027] / -0.012 [-0.020, -0.004] / -0.073 [-0.101, -0.048] | the GPD adds little up to 0.99 and a clear gain at 0.995 and 0.999 |
| 1 | GPD gain on raw losses, unconditional EVT minus HS | +0.0015 / -0.0019 / -0.012 / -0.021 / -0.070 | same pattern without the filter |
| 2 | EVT minus GARCH-skt | +0.0001 / +0.0026 / +0.0054 [-0.0014, +0.0129] / +0.011 [-0.001, +0.024] / +0.096 [+0.030, +0.165] | the skewed t ties EVT up to 0.995 and beats it at 0.999 |
| 2 | EVT minus GARCH-t | -0.0024 / -0.0062 [-0.0111, -0.0011] / -0.0079 / -0.0078 / +0.071 [+0.020, +0.120] | EVT ahead of the symmetric t up to 0.995, behind at 0.999 |
| 3 | $k$ = 50, 150, 200 minus $k$ = 100 | all intervals contain 0 except $k$ = 50 at 0.95 (+0.0013, where its threshold sits at the 0.95 quantile); at 0.999, $k$ = 200 gives -0.021 [-0.043, +0.001] | no sign of tuning to the source's $k$ |
| 3 | window $n$ = 500 and 2,000 minus $n$ = 1,000, same $k$ = 100 (four units; P-Mkt lacks 2,000 days of history) | EVT, $n$ = 500: +0.008 / +0.010 / +0.021 / +0.042 / +0.159, every interval above 0; $n$ = 2,000: -0.0001 / -0.0018 / -0.0046 / -0.0086 / -0.060 [-0.115, +0.007], every interval contains 0. EVT 0.999 violations: 70 / 47 / 35 at $n$ = 500 / 1,000 / 2,000 against 25.7 (p < 0.0001 / 0.0001 / 0.074) | a shorter window hurts at every level; a longer one helps at 0.999 without reaching significance |
| 3 | EVT minus FHS at the same window | $n$ = 500: -0.0010 / -0.0012 / -0.0074 [-0.0144, -0.0016] / -0.0052 [-0.0163, +0.0054] / -0.094 [-0.145, -0.047]; $n$ = 2,000: +0.00004 [+0.00001, +0.00008] / +0.0004 / -0.0012 / -0.0044 [-0.0099, +0.0007] / -0.0064 [-0.0265, +0.0165]; on the same four units at $n$ = 1,000 the point estimates are -0.0012 / -0.0008 / -0.0008 / -0.0122 / -0.060 | at $n$ = 2,000 FHS ties EVT at every level from 0.975: the GPD's gain over the empirical tail is a short-window gain |
| 4 | EVT on the GARCH-t residuals minus EVT | +0.0000 / +0.0002 / +0.0020 / +0.0050 [-0.0008, +0.0105] / +0.010 | the heavy-tailed filter of Kuester et al. changes nothing here |
| 4 | GJR filter minus symmetric filter, same tail | EVT -0.018 / -0.022 / -0.017 [-0.030, -0.003] / -0.004 / +0.033; FHS -0.019 / -0.021 / -0.013 [-0.027, +0.001] / -0.008 / +0.017; GARCH-skt -0.022 / -0.023 / -0.019 [-0.032, -0.005] / -0.010 / +0.010; intervals below 0 at 0.95 and 0.975 for all three, every interval contains 0 at 0.995 and 0.999 | leverage improves the filter up to 0.99 and changes nothing further out; the market's leverage term has median -0.17 on the gain side (a loss raises next-day variance more than a gain of the same size), sterling's -0.02; the GJR persistence bound binds in 6.3 % of market and 2.3 % of sterling windows |
| 4 | under the GJR filter, EVT minus FHS and EVT minus GARCH-skt | EVT-FHS -0.0007 / -0.0007 / -0.0042 [-0.0081, -0.0006] / -0.0082 [-0.0144, -0.0020] / -0.057 [-0.082, -0.031]; EVT-skt +0.0040 [+0.0013, +0.0069] / +0.0041 [+0.0003, +0.0080] / +0.0081 [+0.0014, +0.0151] / +0.019 [+0.006, +0.031] / +0.124 [+0.055, +0.193]; 0.999 violations over five units: EVT 66, GARCH-skt 41 against 34.2 | EVT keeps its lead over FHS at 0.995 and 0.999; the skewed t leads EVT at every level |
| 5 | EVT minus GARCH-FZ, held out | -0.0016 / +0.0031 / +0.0095 [-0.0101, +0.0279] / +0.0083 [-0.0241, +0.0393] / +0.153 [-0.016, +0.307]; over five units -0.0225 and -0.0133 at 0.95 and 0.975 (intervals below 0) | optimising FZ0 directly ties EVT at 0.99 and 0.995 and loses at 0.95 and 0.975; its counts are off (R-SP 47 against 74 at 0.99, H-GBP 49 against 72) |
| 6 | parameters refitted every 20 days minus daily, EVT | +0.0010 / +0.0013 / +0.0025 / +0.0038 / +0.0127, every interval contains 0 | daily re-estimation buys nothing measurable |
| 7 | current factor file (release 202610, cut at 2024-12-31) minus archived file, three market units | EVT-FHS at 0.99 / 0.995: -0.0001 / -0.0132 (archived -0.0001 / -0.0127); EVT-skt +0.0108 / +0.0206 (archived +0.0111 / +0.0218); every EVT count within 3 of the archived file's | the newer vintage revises some daily losses (largest change 0.86 percentage points) and moves nothing; on these three units the skewed t leads EVT at 0.99 and 0.995 with either file (intervals above 0) |
| 7 | sterling with the sign reversed (a holder of dollars), R-GBP and H-GBP | EVT-FHS -0.0077 [-0.0169, +0.0002] / -0.0131 [-0.0318, +0.0032]; EVT-skt +0.0083 [-0.0030, +0.0226] / +0.0142 [-0.0061, +0.0399]; R-GBP EVT at 0.999: 9 violations against 3.1 (p = 0.01) | both comparisons stay ties; the quote direction moves single 0.999 cells |
| 7 | P-Mkt with each Saturday compounded into the next trading day (7,382 test days to 1960-01-31) | EVT-FHS +0.0014 / -0.0203 [-0.0420, -0.0004]; EVT-skt +0.0253 [+0.0002, +0.0561] / +0.0402 [+0.0043, +0.0890] (six-day weeks: +0.0173 / +0.0321, intervals containing 0); EVT 78, 46, 10 violations against 73.8, 36.9, 7.4 | EVT stays calibrated; five-day weeks move the score towards the skewed t (different test days, so compared side by side only) |
| 8 | GBM on $x/\hat s$ minus GBM, held out | -0.013 / -0.019 / -0.050 [-0.084, -0.020] / -0.048 [-0.104, +0.003] | dividing by the EWMA volatility fixes most of the ML arm's loss |
| 8 | EVT minus scaled GBM, held out | +0.005 / +0.007 / +0.005 [-0.018, +0.022] / +0.007 [-0.027, +0.034] | a tie on the score, while its counts stay high (H-Mkt 113 against 79 at 0.99, R-SP 109 against 74) |
| 9 | 14 more units (10 industry portfolios from 1929-11-13, yen and Swiss franc from 1977, Canadian dollar from 1975, Australian dollar from 1987), refits every 5 days, combined like C7 | EVT-FHS -0.0007 / -0.0010 / -0.0040 [-0.0061, -0.0019] / -0.0098 [-0.0140, -0.0059] / -0.065 [-0.086, -0.045], every interval below 0; EVT-skt +0.0020 [+0.0000, +0.0044] / +0.0038 [+0.0010, +0.0067] / +0.0077 [+0.0030, +0.0131] / +0.0145 [+0.0055, +0.0249] / +0.089 [+0.043, +0.144], intervals above 0 from 0.975 | C7's pre-set rule on these units: competitor FHS at 0.99 (EVT ahead), competitor GARCH-skt at 0.995 (interval above 0), so the outcome is contradicted, which maps to BASE 0 |
| 9 | calibration on the 14 units: Holm over 42 per-unit binomial cells at 0.99, 0.995, 0.999 | EVT: 7 cells rejected, all at 0.999 (Durables, Energy, HiTec, Telecom, Health, yen, Canadian dollar); 0.999 counts 1.5 to 2.4 times nominal in every unit (517 against 294.8 summed); 3,167 against 2,948 at 0.99 and 1,663 against 1,474 at 0.995, none rejected. GARCH-skt: none rejected (3,009, 1,491, 360). FHS: 33 rejected; GARCH-N: 42 | on new data the GPD tail under-predicts 0.999 losses and the skewed t does not |

Readings fixed in the plan: the **theorem reading** fails its precondition. EVT beats FHS beyond noise at 0.995 and
0.999 with the base window (9 and 56 times its margin at 0.95; at 0.95 the two differ by 0.0013, small though outside
the interval), under the GJR filter (ablation 4) and on 14 more units (ablation 9); with a 2,000-day window
(ablation 3) the two tie at every level from 0.975, so ablation 3 does not leave the pattern in place. The **filter
reading** fails as stated (EVT and FHS differ at 0.995 and 0.999), though the filter's gain over HS is 5 times the
GPD's gain over FHS at 0.999 and at least 25 times at every lower level. The **direct-score reading** fails: GARCH-FZ
does not beat EVT beyond noise at any level.

## Reproduction

Status: reproduced (2026-12-17). Code in `src/garch_evt_tail_risk/` (`fetch`, `filters`, `tails`, `backtest`,
`evaluate`, `gbm`, `run`), tests in `tests/`, summaries and figures in `results/`, per-day forecasts cached in
`data/forecasts/` (ignored by git).

### Data

- **Market** (main): `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/F-F_Research_Data_Factors_daily_CSV.zip`,
  179,691 bytes, sha256 in the front matter, saved as `data/F-F_Research_Data_Factors_daily_CSV_202412.zip`. The
  archived release built from the December 2024 CRSP legacy (FIZ) files, linked from the library's main page as the
  historical FIZ data; its server date is 2025-05-22, and as the last release of a discontinued format it is expected
  to stay fixed. Inside:
  `F-F_Research_Data_Factors_daily.CSV`; skip the header lines, read the block that starts at the line
  `,Mkt-RF,SMB,HML,RF` up to the first blank line (the file ends with a copyright line). Dates `YYYYMMDD`; values in
  percent. Market return $r_t$ = Mkt-RF + RF; loss $x_t = -100\ln(1 + r_t/100)$.
- **Sterling** (main): `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSUK&cosd=1971-01-04&coed=2024-12-31`,
  250,315 bytes, sha256 in the front matter, saved as `data/DEXUSUK_1971-01-04_2024-12-31.csv`; two fetches on
  2026-12-16 gave the same hash. Columns `observation_date,DEXUSUK`; empty values are US holidays: drop them. Use
  rates from 1972-06-23 (sterling floats); loss $x_t = -100\ln(P_t/P_{t-1})$ with $P_t$ in dollars per pound (a
  holder of sterling), each return dated at its
  closing observation; a return across a holiday spans two days. FRED's series page timed out on a scripted request
  while this CSV endpoint answered in seconds: give the fetch a timeout and three retries.
- **Ablation data** (fetched by the same script, hashes checked on 2026-12-16):

| File | URL | Bytes | sha256 |
|---|---|---|---|
| 10 industry portfolios, daily, release 202412 | `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/10_Industry_Portfolios_daily_CSV.zip` | 918,943 | e2c3cb591feb794a2d22930dab5f487ea5f5c51ede7dd7a5703ada022ae8b36a |
| DEXJPUS (yen per dollar) | `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXJPUS&cosd=1971-01-04&coed=2024-12-31` | 248,765 | fea570052a8ef2d20590768112cb477140a8b3d6d775e344bcd882ca97754455 |
| DEXSZUS (francs per dollar) | same pattern, `id=DEXSZUS` | 250,315 | 8b4e608888d387bf60b979dbc09c1cb2374ea6f0c18cd34902de0678cbb0a470 |
| DEXCAUS (Canadian dollars per dollar) | same pattern, `id=DEXCAUS` | 250,351 | 01f090b1badfb57571349db53bb3fa138912dd6605556a300a46679d2bbf1e35 |
| DEXUSAL (dollars per Australian dollar) | same pattern, `id=DEXUSAL` | 250,273 | 17638707d5f239df3966fff8315ab467cbf74e20dda04bd8daf93fffd7138fed |
| Current factor file (vintage ablation) | `https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip` | 178,487 | 22ddbe90cb8a14084074524f6c5c2b7d64f79ae31c7575143cefc0e68e0199fa (changes with every monthly release: record the hash of the fetched copy) |

  Local copies: `data/10_Industry_Portfolios_daily_CSV_202412.zip`,
  `data/DEX{JPUS,SZUS,CAUS,USAL}_1971-01-04_2024-12-31.csv` and, for the current factor file,
  `data/live/F-F_Research_Data_Factors_daily_CSV.zip` (all listed with their hashes in the front matter).
  The industry file holds two blocks, `Average Value Weighted Returns -- Daily` (used) and `Average Equal Weighted
  Returns -- Daily`; the header carries a trailing space in `Hlth `, and missing values are coded -99.99 or -999
  (none occur). For the four extra rates, the loss is that of a holder of the foreign currency: $x = +100\ln(P_t/P_{t-1})$
  for the per-dollar quotes and $-100\ln(P_t/P_{t-1})$ for DEXUSAL.
- **Licences.** Fama/French: "we allow others to use it as academics would, to produce summary statistics, charts,
  and figures. We do not allow redistribution of the data in any form, including in software that is distributed"
  and "this permission may be rescinded in the future" (data_library.html, read 2026-12-16). The terms govern use and
  redistribution and leave the manner of download open; data stay in `data/` (ignored by git), and `results/` holds
  summary statistics and figures only. Per-day forecasts and losses go to `data/forecasts/` (ignored), because a
  per-day table of losses would redistribute the data. H.10 rates: "Public Domain: Citation Requested" on each FRED
  series page; cite the Board of Governors H.10 release.
- **Cleaning log**: the parser reports rows read, rows dropped (sterling holidays, rates before 1972-06-23) and the
  first and last date per series.

### Screen (run before any model, 2026-12-16)

A throwaway script read the files above; no model was fitted. Facts:

- **Market file (archive 202412)**: 25,901 daily rows, 1926-07-01 to 2024-12-31; no missing values, no duplicate
  dates; RF in three decimals. It includes 1,158 Saturday sessions up to 1952-05-24 (daily standard deviation 0.93 %
  on Saturdays against 1.35 % on weekdays before June 1952). Nine gaps longer than 4 calendar days; the longest end on
  1933-03-15 (12 days, the bank holiday; that day's return is +14.6 %) and 2001-09-17 (7 days).
- **Largest market losses** (simple return): 1987-10-19 -17.41 %, 2020-03-16 -11.99 %, 1929-10-29 -11.99 %,
  1929-10-28 -11.27 %, 1929-11-06 -9.73 %. The S&P 500 itself fell 20.47 % on 1987-10-19 (qz.com, source 24), so the
  proxy's worst day is milder than the source's.
- **R-SP window** (1960-01-04 to 1993-06-30): 8,428 returns, 7,428 test days against the source's 7,414 (14 more).
  Losses: standard deviation 0.82 %, skewness 1.70, excess kurtosis 41, lag-1 autocorrelation 0.19 (the
  non-synchronous trading of the broad value-weighted index), lag-1 autocorrelation of absolute losses 0.21.
- **H-Mkt** (1993-07-01 to 2024-12-31): 7,932 days, standard deviation 1.18 %, excess kurtosis 9.8, lag-1
  autocorrelation -0.07, of absolute losses 0.28. **P-Mkt**: 8,540 test days from 1929-11-13 (the October 1929 crash
  lies in the first window, outside the test days); 1932 and 1933 hold 37 days beyond 5 % in absolute value.
- **Data vintage**: the current file (built from CRSP 202610, 26,360 rows to 2026-10-30) differs from the archive in
  83 % of the 25,901 shared rows (RF now in two decimals, and the rebuild on the new CRSP format): mean absolute
  difference of the market return 0.0046 percentage points, largest 0.96 (1929-10-30), correlation 0.99994. Its hash
  changes monthly, hence the archive.
- **Sterling** (H.10, 1971-01-04 to 2024-12-31): 14,087 rows, 546 empty (US holidays), 13,540 returns; quoted to four
  decimals; zero returns 1.25 % overall (5.7 % in 1971 under the peg, at most 2.4 % per year after 1976). Gaps over
  4 days: 7, the longest 10 days ending 1971-08-23.
- **R-GBP window** (1980-01-02 to 1996-05-31): 4,124 returns, 3,124 test days against the source's 3,274. The window
  holds 4,284 weekdays and the source used 4,274 returns, so its series kept nearly every weekday where H.10 skips US
  holidays; counts are compared at the source's test length (rescaling above). Losses: standard deviation 0.69 %,
  excess kurtosis 2.7, skewness 0.04, lag-1 autocorrelation 0.07, of absolute losses 0.14.
- **H-GBP** (1996-06-03 to 2024-12-31): 7,169 days, excess kurtosis 9.6, largest loss 8.17 % on 2016-06-24.
- **Industries** (VW block): 25,901 rows, ten columns, no missing codes; worst days between -15.2 % and -20.1 %.
- **Power of the calibration test** (arithmetic on the binomial): at 0.995 on 3,124 days the exact test accepts 8 to
  24 violations around 15.6 expected, and detects a true rate 1.3 times nominal with probability 0.17; at 0.99 on
  7,428 days it accepts 58 to 92 (power 0.66 against 1.3 times nominal); at 0.999 on 7,169 to 8,540 days it accepts
  about 2 to 15 around 7 to 9 expected. Calibration tests alone separate only gross errors at 0.995 and 0.999, which
  is why C7 carries the BASE decision. Added 2026-12-17 after the review (same arithmetic): at Holm's first step over
  the 19 cells of C2 (p <= 0.0026), power against 1.3 times nominal is 0.30 at R-SP 0.99, 0.03 at R-GBP 0.995 and
  0.02 at H-GBP 0.999; the pooled market cells (23,900 days) give 0.99, 0.87 and 0.26 at 0.99, 0.995 and 0.999
  (0.91, 0.52 and 0.05 at Holm's first step), the pooled sterling cells (10,293 days) 0.81, 0.51 and 0.13 (0.44, 0.18
  and 0.02).
- **The source's test convention**: the exact two-sided binomial test defined above reproduces 59 of the 60 printed
  verdicts in Table 2 (p <= 0.05 counted as rejection, as on p. 290) and its p-values within 0.07; the exception is
  unconditional EVT for the DAX at 0.995, printed 0.05 against 0.063. No common convention (exact, mid-p, normal
  approximation, likelihood ratio) reproduces every printed p-value, so the targets use verdicts and counts.
- **Table 3 by arithmetic**: with $u = 1.215$, $\xi = 0.224$, $\beta_u = 0.568$ and $k/n = 0.1$, the formulas of
  step 3 give ES-to-VaR ratios 1.521, 1.419, 1.393 at 0.95, 0.99, 0.995 and the limit 1.289; the normal gives 1.254,
  1.146, 1.123. The source prints 1.52, 1.42, 1.39, 1.29 and 1.25, 1.15, 1.12, 1.00.

### Protocol

- **Rolling run**: for each series, every test day $t+1$ from the first day with 1,001 earlier returns to the last,
  fit each GARCH-family arm on the 1,001 losses ending at $t$ and forecast day $t+1$. Warm starts chain within
  contiguous chunks (8 per series, each starting cold), so results are deterministic given the chunking.
- **Levels**: 0.95, 0.975, 0.99, 0.995, 0.999 for every arm (GBM up to 0.995: at 0.999 it would learn from 20 or
  fewer training exceedances).
- **Calibration**: counts, exact binomial p-values, Christoffersen $LR_{ind}$ and $LR_{cc}$ with Monte Carlo
  p-values, per unit, level and arm, and the pooled cells of C2. Simulate the null of $LR_{ind}$ and $LR_{cc}$ once
  per (length, $\alpha$) and reuse it across arms, units and replications.
- **Joint score**: mean FZ0 per unit, level and arm; pairwise differences with the block bootstrap of C7.
- **ES test**: the source's exceedance-residual test (C5) for every arm (the source ran it for EVT and GARCH-N).
- **Diagnostics behind THEORY and PARAMS**: the assumption checks of the method section; the spread (5th, 50th,
  95th percentile) of $\hat\phi$, $\hat\alpha_1 + \hat\beta$, $\hat\xi$ and $\hat\beta_u$ across windows, and the
  median standard error of $\hat\xi$. Pass rules, fixed before any run and applied in every unit: THEORY 2 when, over
  sampled windows, Ljung-Box p > 0.05 for $z$ and $z^2$ (both in the same window) in at least 80 %, the constraint
  binds in at most 5 %, the KS check passes (p > 0.05 under the Kolmogorov distribution for $k = 100$, distance
  below 0.134) in at least 80 % and $\hat\xi < 1$ everywhere; else 1. PARAMS 2 when the median standard error of
  $\hat\xi$ is below 0.10 and the 5th-95th percentile range of $\hat\alpha_1 + \hat\beta$ per unit is below 0.05;
  else 1. With $k = 100$ the asymptotic standard error of $\hat\xi$, $(1 + \xi)/\sqrt{k}$ (Smith 1987), exceeds 0.10
  for every $\xi > 0$, so PARAMS 2 is expected only where the residual tail is light.
- **Figures**: the source's Fig. 7 for the market around October 1987 (violations of EVT, GARCH-N and unconditional
  EVT), the path of $\hat\xi$ per series, and the EVT minus FHS score difference against $q$.
- **Uncertainty**: exact binomial and Monte Carlo tests per cell; Holm over cells for C2; the bootstrap ES test; the
  moving-block bootstrap for score differences (block length 60 business days, sensitivity at 20 and 250).
- **Seeds**: bootstrap and Monte Carlo seeds fixed and stored in `results/metrics.json` with library versions and
  hardware.

### Ablations: one per explanation of why the method works or wins

| # | Explanation | Arm | Extra time (estimate) |
|---|---|---|---|
| 0 | Noise | the binomial, Monte Carlo and bootstrap intervals of C2 to C8 | none |
| 1 | The volatility filter does the work and the GPD adds nothing | the 2 x 2 design: HS, unconditional EVT, FHS, EVT; score and violation-rate gains of the filter and of the GPD, per level | none (main arms) |
| 2 | The theorem pays only far in the tail (Patton et al. footnote 6; Amjad and Ahmed at 5 %) | EVT minus FHS and EVT minus GARCH-skt score differences at each of the five levels | none |
| 3 | The threshold and window are tuned to the source's data | $k \in \{50, 100, 150, 200\}$ on the same residuals; $n \in \{500, 1000, 2000\}$ | 5 min for $k$; 20 min for $n$ |
| 4 | Asymmetry and leverage explain the tail | GJR-GARCH(1,1,1) (Glosten, Jagannathan and Runkle 1993) as the filter for GARCH-N, FHS, EVT and GARCH-skt; EVT on the residuals of the GARCH-t fit (the heavy-tailed filter of Kuester et al.) | 20 min |
| 5 | Optimising the judged score beats likelihood plus theorem | GARCH-FZ (Patton et al., Section 2.5.1): returns $Y = -x$, $\kappa_t^2 = 1 + \beta\kappa_{t-1}^2 + \gamma Y_{t-1}^2$, $v_t = a\kappa_t$, $e_t = b\kappa_t$ with $b < a < 0$, $(\beta, \gamma, a, b)$ minimising mean FZ0 on all history before the origin, refitted every 250 test days, 20 Nelder-Mead starts; best at $\alpha$ = 0.01 in their Section 5.2 | 30 min |
| 6 | Daily re-estimation is what makes it work | parameters refitted every 20 test days with $\sigma$ filtered daily (Amjad and Ahmed refit yearly) | 5 min |
| 7 | Data choices: index proxy, vintage, quote direction, half-day sessions | the current factor file; sterling with the sign reversed (a holder of dollars); P-Mkt with each Saturday return compounded into the following trading day | 20 min |
| 8 | The ML arm only lacks a volatility filter | GBM on $x_{t+1}/\hat s_t$ with $\hat s_t$ the exponentially weighted standard deviation, quantiles multiplied back by $\hat s_t$ | 15 min |
| 9 | Two series are too few | the 10 value-weighted industry portfolios and the four extra H.10 rates, parameters refitted every 5 test days, combined like C7 over 14 units | 1 h |

The theorem reading is supported if EVT beats FHS beyond noise at 0.995 and 0.999 while the two tie at 0.95
(ablation 2), with ablations 3 and 4 leaving that pattern in place. The filter reading is supported if FHS and EVT
tie at every level and both beat HS and unconditional EVT. The direct-score reading is supported if GARCH-FZ beats EVT
beyond noise.

### Tests (pytest, before the full run)

Simulations from the method's own family (GARCH filter, GPD tail) favour it; these tests check estimators and test
statistics against known truth, and play no part in the comparison.

- **GPD**: maximum likelihood recovers $(\xi, \beta_u) = (0.25, 0.6)$ from 20,000 i.i.d. GPD draws within three
  standard errors; on 1,000 samples of 1,000 draws from a t(4) distribution, the GPD estimator of the 0.99 quantile
  with $k = 100$ has a lower mean squared error than the empirical quantile $z_{(11)}$, as in the source's Fig. 5.
- **Table 3**: the quantile and ES formulas with the source's Table 1 parameters give 1.52, 1.42, 1.39 and 1.29 (GPD)
  and 1.25, 1.15, 1.12 and 1.00 (normal) to two decimals.
- **GARCH**: the PML fit recovers $(\phi, \alpha_0, \alpha_1, \beta) = (0.05, 0.02, 0.08, 0.90)$ from 20,000
  simulated days with standardised t(5) innovations within three robust standard errors; the forecast
  $\hat\sigma_{t+1}$ equals the recursion by hand.
- **Parametric tails**: the closed-form ES of the standardised t and the numerical ES of Hansen's skewed t match
  Monte Carlo averages from $10^7$ draws within 0.5 %.
- **Binomial test**: reproduces the source's Table 2 verdicts in 59 of the 60 cells (the documented exception above).
- **Christoffersen**: $LR_{uc}$, $LR_{ind}$ and $LR_{cc}$ equal hand-computed values on a fixed hit sequence; under
  i.i.d. Bernoulli(0.01) sequences of 5,000 days the Monte Carlo test rejects at 5 % in a share within the binomial
  99 % band around 0.05 (1,000 replications, all scored against one simulated null of 9,999 sequences).
- **FZ0**: on $10^6$ standard normal draws at $\alpha = 0.05$ the mean score is minimised on a grid at
  $(v, e) = (1.645, 2.063)$ in loss terms (Patton et al., Fig. 2); for t(4) draws the true (VaR, ES) scores below
  pairs shifted by plus or minus 5 %.
- **ES bootstrap test**: on exceedances drawn from an exact GPD with the forecast ES equal to the truth, the rejection
  rate at 5 % lies within the binomial 99 % band around 0.05 (500 replications).
- **No look-ahead**: changing every loss after day $t$ leaves every arm's forecast for $t+1$ unchanged, GBM features
  included.
- **Backtest machinery end to end**: on 8,000 days simulated from an AR(1)-GARCH(1,1) with standardised t(4)
  innovations, the oracle forecasts (true parameters) pass the binomial test at 0.99, and the rolling EVT backtest
  with refits every 50 days gives a 0.99 violation rate within the exact test's acceptance region.

Result (`tests/test_estimators.py`): all 14 tests pass, the 13 above (the Table 2 verdict test confirms 59 of 60 with
the DAX unconditional-EVT cell at 0.995 as the one exception) plus a round trip of the forecast cache, added after a
reload of nested engine output failed during ablation 7.

### Project and commands

A uv project in this folder (Python 3.12), package `garch_evt_tail_risk`, created with
`uv init --package --python 3.12 --name garch_evt_tail_risk --vcs none --author-from none .`. Dependencies, latest on
PyPI on 2026-12-16, each with Python 3.12 wheels for Windows and Linux: numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, arch
9.0.0 (`ARX(y, lags=1, constant=False)` with `GARCH(p=1, q=1)` and `Normal`, `StudentsT` or `SkewStudent`, Hansen's
skewed t), lightgbm 4.7.0; dev: pytest 9.2.0. Ljung-Box, the binomial, Christoffersen and FZ0 code are a few lines
each on numpy and scipy.

Modules: `fetch.py` (download, sha256 check against the front matter, parse, cleaning log), `filters.py` (arch fits,
fixed-parameter filter, FZ0, GARCH-FZ), `tails.py` (GPD, empirical, normal, Student t and Hansen skewed t quantiles and
ES), `backtest.py` (rolling engine, 8 contiguous chunks per series in parallel processes), `evaluate.py` (binomial,
Christoffersen, ES bootstrap, block bootstrap, Diebold-Mariano, Holm), `gbm.py`, `run.py` (main comparison and
ablations, one `--part` each). `GARCH_EVT_WORKERS` sets the number of processes (default 8).

```bash
uv sync
uv run python -m garch_evt_tail_risk.fetch                 # downloads data/, refuses a sha256 mismatch (11 s)
uv run pytest                                              # 14 tests (62 s)
uv run python -m garch_evt_tail_risk.run --part base       # main comparison: results/metrics.json, CSVs, figures (593 s)
uv run python -m garch_evt_tail_risk.run --part a5         # one ablation: results/metrics_a5.json (a3 ... a9)
uv run python -m garch_evt_tail_risk.run --part shape      # tail shapes from the base cache: results/metrics_shape.json
bash pod/run_on_pod.sh                                     # a3, a4, a7, a9 on a rented CPU pod, resumable
```

Wall times, all on the shared desktop (AMD Ryzen 7 7700, 8 logical CPUs visible to Python, 32 GB, Windows 11, Python
3.12.4; versions in `results/metrics.json`), with other cases' jobs running at the same time:

| Command | Wall time | Conditions |
|---|---|---|
| `fetch` (files already present, hashes checked) | 11 s | loaded machine, upper bound |
| `pytest` (14 tests, BLAS limited to 2 threads) | 62 s | loaded machine, upper bound |
| `run --part base` | 593 s (rolling engine 446 s, GBM 133 s, evaluation 14 s) | under the machine-wide CPU lock, 8 processes; the command waited a further 16 min for the lock |
| `run --part a5` (GARCH-FZ) | 373 s | loaded machine, upper bound, 8 processes |
| `run --part a6` (refit every 20 days) | 133 s | loaded machine, upper bound, 8 processes |
| `run --part a8` (scaled GBM) | 619 s | loaded machine, upper bound, 4 processes |
| `run --part shape` (reads the base cache) | 2 s | loaded machine, upper bound, 1 thread |

Ablations 3, 4, 7 and 9 ran on a rented RunPod CPU pod (cpu5c, 16 vCPU; Linux 6.8, Python 3.12.3, the same package
versions from `uv.lock`; 16 worker processes) through `bash pod/run_on_pod.sh`, with the raw data files copied from
this PC because FRED requests time out from the pod (the fetch still checked every sha256):

| Step | Wall time | Inside the part |
|---|---|---|
| `uv sync --frozen` / `fetch` | 4 s / 1 s | |
| `run --part a3` (window $n$) | 197 s | 29 s per window length |
| `run --part a4` (GJR filter) | 127 s | rolling engine 123 s |
| `run --part a7` (data choices) | 152 s | 83 s current file, 42 s sterling reversed, 24 s Saturdays compounded |
| `run --part a9` (14 more units) | 134 s | rolling engine 127 s |

### Compute budget

CPU only, 8 cores. Main comparison: three GARCH fits per test day (the PML fit shared by GARCH-N, FHS and EVT; GARCH-t;
GARCH-skt) over 37,072 test days, about 111,000 fits at an estimated 20 to 60 ms each, 5 to 15 minutes over 8
processes; about 75,000 GPD fits at a few ms each, a few minutes; GBM about 100 refits of 4 models (one per level)
plus four searches of 30 trials, an estimated 5 to 15 minutes with 8 threads; tests and bootstraps a few minutes
(the Christoffersen nulls are simulated once per length and level). Expected total 25 to 45 minutes, to be timed on
the first run (all fit times are estimates; nothing was fitted during the screen). If the
run exceeds an hour, the first cut is GBM refits every 500 test days. Ablations: about 2.5 hours in total (table
above).

Measured: the main comparison took 593 s (about 10 minutes) on 8 processes, under the estimate. A pilot measured
arch fits at 10 to 13 ms (Gaussian), 12 to 15 ms (Student t) and 16 to 24 ms (skewed t) per 1,001-day window, and a
GPD fit at 0.4 ms. LightGBM ran faster single-threaded than on 4 or 8 threads at these sizes (0.25 s against 1.1 to
1.8 s for 200 trees on 17,700 rows), so the GBM arm runs one process per unit.

### Risks

- **The S&P 500 proxy**: the CRSP value-weighted market is broader than the S&P 500, carries a lag-1 autocorrelation
  of 0.19 over 1960-1993, and fell 17.4 % on Black Monday against 20.47 %; R-SP counts and the ES result for the index
  (C5) may move for that reason alone.
- **The sterling calendar and quote**: H.10 noon rates in New York with US holidays skipped (3,124 test days against
  3,274); the source's vendor and quote direction are unstated (ablation 7 reverses the sign).
- **Low power at 0.995 and 0.999**: at 0.995 on 3,124 days the binomial test accepts counts from half to one and a
  half times the expected one; calibration claims can pass for poor models, and the score comparison (C7) carries the
  decision. The pooled cells of C2 restore power at 0.99 (0.99 for the market, 0.81 for sterling, against 1.3 times
  nominal at 0.05) and partly at 0.995; at 0.999 even the pooled cells stay weak (0.26 and 0.13).
- **Multiple testing**: 19 cells for C2 (13 per unit, 6 pooled), many pairwise score comparisons; Holm is applied
  where a claim pools cells.
- **Selection of the strongest competitor on the replication units**: a competitor that wins there may lose later;
  every pairwise comparison is reported as well.
- **Optimiser failures** in about 110,000 daily fits (flat skewed-t likelihoods, degrees of freedom drifting high):
  counted and reported per arm.
- **Half-day Saturday sessions before June 1952** in P-Mkt: lower variance on those days than the GARCH assumes.
- **The GBM's ES** is its VaR times a constant ratio estimated from the tuning folds' exceedances, about 15 at 0.99
  and 7 at 0.995 over the three 2-year folds, so the ratio is noisy at 0.995; no scoring function elicits ES alone
  (the point Amjad and Ahmed make for their neural ES), and the FZ0 score still ranks the pair it produces.
- **Licence**: Fama/French permission is revocable; the archive's frozen copy makes the numbers reproducible while it
  is served.

### Plan changes after independent review (before any run)

Review of 2026-12-16 (ReviewPlans1), applied 2026-12-17 before any code or model ran.

- Finding 1 (major): C2 adds 6 pooled binomial cells (market 23,900 days, sterling 10,293 days, at 0.99, 0.995, 0.999) to the Holm family, now 19 cells, with per-cell power against 1.3 times nominal reported; the screen's power bullet and the Risks list carry the recomputed powers.
- Finding 2 (major): C7 matches only when the interval lies above 0 at neither level and its upper end lies below +0.010 at both; the review's "inconclusive otherwise" is read strictly, so an interval above 0 at either level counts as contradicted (consistent with BASE 0); half-width and power statement added; BASE mapping unchanged.
- Finding 3 (major): verdict rule added after the C1 targets table (C1 to C6 decide the status, C2 contradicted gives `not-reproduced`, C7 and C8 set BASE and UNC only).
- Finding 4 (minor): assumption check (b) now counts windows where the persistence bound binds ($\hat\alpha_1 + \hat\beta \ge 0.999$); forecast hygiene keeps and counts fits on the bound and retries only failed fits.
- Finding 5 (minor): GBM's ES is VaR times a constant out-of-fold exceedance ratio, one model per level; the midpoint rule, which reached the 0.999375 quantile at q = 0.995, is gone; compute budget and the GBM risk updated.
- Finding 6 (minor): pass rules for THEORY and PARAMS fixed in the Protocol; where the review left it open, the stricter reading is taken (rules hold in every unit, and the Ljung-Box check needs $z$ and $z^2$ to pass in the same window); KS pass threshold stated (distance below 0.134 at k = 100).
- Finding 7 (minor): front-matter `data:` rewritten as a mapping with `files:` (8 files with path, URL, bytes, sha256, release); local paths named in the Data section; local hashes and sizes re-checked on 2026-12-17.
- Finding 8 (minor): the Christoffersen null is simulated once per (length, $\alpha$) and reused across arms, units and replications (Protocol and Tests).
- Finding 9 (minor): the row in the cases index `cases/README.md` is applied by the Lead, who owns that file.
- Finding 10 (nit): C7 reports other pairwise differences with Holm-adjusted p-values from the same bootstrap.
- Finding 11 (nit): rejection-rate checks in the Christoffersen and ES bootstrap tests use the binomial 99 % band.
- Tolerances changed: only C2 (Holm family of 19 cells) and C7 (margin $\delta$ = 0.010), as findings 1 and 2 require; every other tolerance stands.
- Verified UNC rule (set by the Lead, 2026-12-17, before any run): UNC 2 when both C8 (conditional coverage) and C2 (unconditional coverage, Holm family) match; UNC 1 when exactly one of them matches; UNC 0 when neither does.
- PARAMS note: with $k = 100$ the asymptotic standard error of $\hat\xi$, $(1 + \xi)/\sqrt{k}$, exceeds 0.10 for every $\xi > 0$, so PARAMS 2 under finding 6's rule is expected only where the residual tail is light.

## Lessons

From the run (numbers in Results of the run):

- The source holds on public stand-ins 26 years later: Table 2's counts come back within two binomial standard
  deviations in all 24 cells, the conditional normal fails in every cell at 0.99 and above, no calibration cell of the
  method is rejected after Holm, 1929-1959 and 1993-2024 included (unadjusted, H-GBP at 0.999 and three pooled cells at
  0.995 and 0.999 fall below 0.05), and the 1987 window gives $\hat\xi$ = 0.26 against the printed 0.224.
- The volatility filter does most of the work. Filtering cut the mean FZ0 by 0.16 to 0.40 at every level (FHS against
  HS, EVT against unconditional EVT); the GPD on top of the filter changed it by 0.0013 or less up to 0.99.
- The theorem pays where the window's order statistics run out, and a longer window buys the same: EVT beat FHS by
  0.012 at 0.995 and 0.073 at 0.999 on all five units with $n$ = 1,000, and by 0.010 and 0.065 on 14 more units; with
  $n$ = 2,000 the two tie at every level from 0.975 (four units). At 0.999 with $n$ = 1,000, FHS sets the VaR at the
  second-largest residual and the ES at the largest; at $n$ = 2,000 it has twice as many order statistics, and the
  gap closes. A 500-day window hurts both at every level.
- A heavy-tailed likelihood on all 1,000 residuals did as well or better than the GPD on 100 of them. Hansen's skewed
  t tied EVT up to 0.995, beat it at 0.999 (+0.096 [+0.030, +0.165]), passed every binomial cell at 0.99 and 0.995, and
  kept 0.999 violations near nominal (28 against 23.9 pooled for the market) where EVT's ran at 1.7 to 1.9 times
  nominal. The tail index from 100 exceedances is noisy (median standard error 0.10; 5th to 95th percentiles between
  -0.33 and 0.30 across units) and centred near 0, while the skewed t's median degrees of freedom (4.6 to 8.8 by unit)
  imply $\xi$ of 0.11 to 0.22 (`results/metrics_shape.json`).
- The 14 units of ablation 9 confirm it out of sample. There the skewed t beat EVT beyond noise from 0.975 up (+0.0145
  [+0.0055, +0.0249] at 0.995, +0.089 [+0.043, +0.144] at 0.999), so C7's pre-set rule applied to these units reads
  contradicted at 0.995; and after Holm over 42 per-unit calibration cells EVT is rejected in seven, all at 0.999
  (counts 1.5 to 2.4 times nominal in every unit), the skewed t in none. Under the GJR filter the skewed t also led EVT
  at every level on the five main units. C2 holds on the method's five units; out of sample, on the 14 new units, its
  0.999 calibration fails (seven units rejected after Holm, 517 violations against 294.8 expected), so the method is
  calibrated out of sample up to 0.995.
- On this evidence GARCH-skt is the higher-scoring method: same parameter count, a closed-form tail fitted to all
  1,000 residuals, and better far-tail coverage on new data. The independent judge's final rescore gives it 10/14
  (elegant) against 8/14 for GARCH-EVT (simplification by the BASE gate).
- A 2,000-day window brought EVT's 0.999 count on four units from 47 to 35 against 25.7 expected (p from 0.0001 to
  0.074): part of the far-tail miss comes from estimating the GPD and the filter on 1,000 days.
- Asymmetry belongs in the filter: the GJR filter lowered every arm's score by about 0.02 at 0.95 and 0.975 and by
  0.013 to 0.019 at 0.99, and changed nothing at 0.995 and 0.999; on the market a loss raises next-day variance more
  than a gain of the same size.
- The data choices held: the 202610 factor file (which revises some daily losses by up to 0.86 percentage points),
  sterling seen by a holder of dollars and Saturdays compounded into the next trading day moved counts by a few
  violations and left every comparison of EVT with FHS where it was; compounding Saturdays moved P-Mkt's score
  towards the skewed t.
- The 1987 window that the source shows is atypical: its median $\hat\xi$ of 0.26 sits at the 90th percentile of the
  R-SP windows (median -0.07; 89.7 % of R-SP windows lie below it, `results/metrics_shape.json`).
- A tree model without a volatility filter cannot follow volatility into a crisis: raw GBM had 1.5 to 2.7 times the
  nominal violations at 0.99 in three of four units. Dividing the target by an EWMA volatility cut its held-out FZ0 by
  0.05 at 0.99 and brought it level with EVT, while its counts stayed too high; the filter carries the result more
  than the learner.
- Neither daily re-estimation (refits every 20 days change nothing measurable) nor direct optimisation of the score
  (GARCH-FZ ties EVT at 0.99 and 0.995 and loses at 0.95 and 0.975) changes the ranking.
- The ES-to-VaR ratio of a power tail tends to $1/(1 - \xi) > 1$ and that of a normal tail to 1; at 0.99 the source's
  fitted tail gives 1.42 against 1.15 (Table 3, checked by arithmetic), so a normal ES understates tail losses even
  where its VaR is close.
- Filter first, then fit the tail: the theorem's i.i.d. setting fits standardised residuals better than raw returns
  (the source's pre-whitening argument, p. 284), and its unconditional EVT is violated several times in a row in
  stress periods (Fig. 7, p. 289).
- FZ0 loss differences are unit-free (Patton et al., Proposition 1), so joint VaR/ES scores average across assets with
  different volatility without rescaling.
- A violation test at 0.995 on 3,000 days detects only gross miscalibration (power 0.17 against a rate 1.3 times
  nominal): calibration is a gate, and a proper score ranks the models that pass it. Here EVT, GARCH-skt and FHS all
  pass conditional coverage at 0.99 in most units, and the score separates them only at 0.995 and beyond.
- Problem features that call for this pattern: a tail quantile beyond the resolution of the sample, a series whose
  dependence a simple filter removes, and a judged metric on tail calibration or tail size.

## Limits and open checks

- Two of the source's five series have public stand-ins, one of them a proxy (the broad market for the S&P 500); the
  DAX, BMW and gold columns stay fixed references from the source.
- Multi-day VaR (the source's Section 5 and Table 5) is out of scope.
- The source's binomial p-value convention is unknown; verdicts match the exact test in 59 of 60 cells.
- The source's text counts EVT closest "in 11 out of 15 cases" and the conditional t best "on two occasions"; Table 2
  as printed shows the t closest in three cells. C4 uses the table.
- Left for a later pass: CAViaR (Engle and Manganelli 2004) and the one-factor GAS model of Patton et al. (weaker than
  GARCH-FZ and FHS at $\alpha$ = 0.01 in their Table 10), regression-based ES backtests, and a neural quantile arm.
- A check that would change the verdict: EVT losing to FHS or GARCH-skt beyond noise on the joint score at 0.99 and
  0.995 (C7), or rejected after Holm in any of the 19 cells (C2). After the run: C2's closest cell is the pooled
  market at 0.999 (Holm p = 0.061), and C7 at 0.995 leans towards GARCH-skt (upper end +0.032). Ablation 9 runs that
  check on 14 more units and it goes against EVT: C7's rule reads contradicted at 0.995 there (EVT-skt +0.0145
  [+0.0055, +0.0249]), and seven of its 42 calibration cells fail after Holm, all at 0.999. The verdict stays
  reproduced because C1 to C8 are defined on the five units of the main comparison; the scores that read the
  ablations (BASE, UNC, THEORY) are the judge's to revise, and his final rescore set BASE to 0 (verified 8/14,
  simplification).
- Out-of-sample calibration fails at 0.999: on the 14 units of ablation 9, EVT's 0.999 VaR is violated 1.5 to 2.4
  times as often as nominal in every unit and is rejected after Holm in seven of them, while GARCH-skt is rejected in
  none. The key claim C2 holds at 0.999 only on the five main units, by the Holm rule (smallest Holm p = 0.061); UNC
  stays 2 because the pre-set rule reads C2 and C8 on those units (Axel's decision; the judge proposed 1).
- On this evidence GARCH-skt is the higher-scoring method (verified 10/14 against 8/14). Open check: GARCH-skt minus
  FHS on the 14 units under the shared bootstrap (EVT minus GARCH-skt is in `results/metrics_a9.json`).
- Ablation 9's ten industries share one calendar, so their violations cluster on the same crash days; the 42-cell Holm
  family treats them as separate tests, and a pooled binomial count over the 14 units would overstate the evidence.
- Ablation 9's four extra exchange rates have their first returns on 1973-03-20 (yen, Swiss franc), 1971-01-05
  (Canadian dollar, floating since 1970) and 1983-12-13 (Australian dollar), each after its float; with 1,000 days of
  history their test days start in 1975 to 1987, so no pegged period enters the scores.
- Ablations 3, 4, 7 and 9 ran on a rented CPU pod (`bash pod/run_on_pod.sh`, archive
  `/workspace/garch-evt-tail-risk_out.tgz`) from raw data copied from this PC, because FRED requests time out from the
  pod; the fetch checked the copies' sha256 against the front matter.

Deviations from the plan, and what they change:

- **GPD fit**: the plan named a local search from the probability-weighted-moment start; the code maximises the
  likelihood over a grid of the profile likelihood in $\theta = \xi/\beta_u$ (81 points plus the PWM estimate), then
  refines by Brent's method. It finds the global maximum within the bounds and matches `scipy.stats.genpareto.fit` to
  five digits on test samples.
- **Skewed t ES**: the plan named numerical integration; the code uses the closed form for the upper branch of Hansen's
  density, which equals arch's quantile function and matches $10^7$-draw Monte Carlo means within 0.5 % (test).
- **Christoffersen null**: Bernoulli sequences simulated through geometric gaps between hits, exact in distribution and
  checked against direct simulation (two-sample KS test) and by the size test.
- **GBM**: one process per unit with single-threaded LightGBM (faster at these sizes). The per-level ES-to-VaR ratio
  rests on 6 to 19 out-of-fold exceedances at 0.995 (R-SP 6, H-GBP 8, R-GBP 14, H-Mkt 19).
- **ES bootstrap test** with few exceedances: a resample of identical values gives an infinite studentised mean;
  this only arises in cells with a handful of violations (0.999), and the C5 cells hold at least 19.
- **C5's GARCH-N p-values** sit at the test's floor, 1/10,000, in all six cells.
- **C4** matches at its threshold (4 of 6 against the source's 5 of 6); the source's two unmatched cells here are
  GARCH-t closest at R-SP 0.95 and unconditional EVT at R-GBP 0.95.
- **Timings**: the main run's 593 s was measured under the machine-wide lock; the local ablation times (a5, a6, a8)
  were measured with other cases running and are upper bounds; a3, a4, a7 and a9 were timed on the pod.
- **Ablation 9** refits every 5 test days as planned; ablation 6 shows refits every 20 days change nothing measurable.

## Sources

1. McNeil, Frey, Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value
   approach, Journal of Empirical Finance 7 (2000) 271-300, [doi:10.1016/S0927-5398(00)00012-8](https://doi.org/10.1016/S0927-5398(00)00012-8),
   [PDF](https://faculty.washington.edu/ezivot/econ589/EVT_Mcneil_Frey_2000.pdf): the method (Eqs. 1 to 17), the
   threshold simulation (Section 2.3, Fig. 5), Tables 1 to 4, the claims quoted above.
2. Embrechts, Kluppelberg, Mikosch, Modelling Extremal Events for Insurance and Finance, Springer 1997: Theorem 3.4.13
   (cited by source 1). Balkema, de Haan, Annals of Probability 1974; Pickands, Annals of Statistics 1975.
3. Smith, Estimating tails of probability distributions, Annals of Statistics 15 (1987) 1174-1207: GPD maximum
   likelihood for $\xi > -1/2$ (cited by source 1).
4. Patton, Ziegel, Chen, Dynamic semiparametric models for expected shortfall (and Value-at-Risk), Journal of
   Econometrics 2019, [arXiv:1707.05108](https://arxiv.org/abs/1707.05108): FZ0 (eq. 6), Proposition 1, GARCH-FZ
   (Section 2.5.1), out-of-sample rankings (Section 5.2, Table 10), footnote 6 on EVT.
5. Fissler, Ziegel, Higher order elicitability and Osband's principle, Annals of Statistics 44 (2016) 1680-1707,
   [arXiv:1503.08123](https://arxiv.org/abs/1503.08123): joint elicitability of VaR and ES.
6. Nolde, Ziegel, Elicitability and backtesting: perspectives for banking regulation, Annals of Applied Statistics
   2017, [arXiv:1608.05498](https://arxiv.org/abs/1608.05498): comparative backtests with consistent scores.
7. Kuester, Mittnik, Paolella, Value-at-Risk prediction: a comparison of alternative strategies, Journal of Financial
   Econometrics 4 (2006) 53-89, [doi:10.1093/jjfinec/nbj002](https://doi.org/10.1093/jjfinec/nbj002), abstract on
   [EconPapers](https://econpapers.repec.org/RePEc:oup:jfinec:v:4:y:2006:i:1:p:53-89): GARCH-EVT hybrid best on NASDAQ,
   FHS variant close.
8. Amjad, Ahmed, Does machine learning beat the GARCH benchmark?, Economies 14(9) (2026) 379,
   [doi:10.3390/economies14090379](https://doi.org/10.3390/economies14090379): FHS breach rate 4.9 % at 5 %, the
   neural model passes conditional coverage in 4 of 39 markets, the GPD variant performs essentially like FHS at 5 %.
9. Barone-Adesi, Giannopoulos, Vosper, VaR without correlations for portfolios of derivative securities, Journal of
   Futures Markets 19 (1999) 583-602: filtered historical simulation.
10. Hansen, Autoregressive conditional density estimation, International Economic Review 35 (1994) 705-730: the
    skewed t.
11. Glosten, Jagannathan, Runkle, On the relation between the expected value and the volatility of the nominal excess
    return on stocks, Journal of Finance 48 (1993) 1779-1801: the GJR filter.
12. Kupiec, Techniques for verifying the accuracy of risk measurement models, Journal of Derivatives 3(2) (1995)
    73-84: unconditional coverage.
13. Christoffersen, Evaluating interval forecasts, International Economic Review 39 (1998) 841-862: independence and
    conditional coverage.
14. Dufour, Monte Carlo tests with nuisance parameters, Journal of Econometrics 133 (2006) 443-477: Monte Carlo
    p-values.
15. Efron, Tibshirani, An Introduction to the Bootstrap, Chapman and Hall 1993, p. 224: the bootstrap test of a mean
    used by source 1.
16. Kunsch, The jackknife and the bootstrap for general stationary observations, Annals of Statistics 17 (1989)
    1217-1241: the moving-block bootstrap. Holm, A simple sequentially rejective multiple test procedure,
    Scandinavian Journal of Statistics 6 (1979) 65-70.
17. Diebold, Mariano, Comparing predictive accuracy, Journal of Business and Economic Statistics 13 (1995) 253-263.
18. Hosking, Wallis, Parameter and quantile estimation for the generalized Pareto distribution, Technometrics 29
    (1987) 339-349: starting values for the GPD fit.
19. J.P. Morgan, RiskMetrics Technical Document, 4th edition, 1996: the decay 0.94 for daily volatility.
20. Engle, Manganelli, CAViaR: conditional autoregressive value at risk by regression quantiles, Journal of Business
    and Economic Statistics 22 (2004) 367-381.
21. Fama/French Data Library, [main page and terms](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
    [archive of release 202412](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html):
    the market and industry files, the usage terms quoted above.
22. Board of Governors of the Federal Reserve System, H.10 Foreign Exchange Rates, via FRED:
    [DEXUSUK](https://fred.stlouisfed.org/series/DEXUSUK) and the four rates of ablation 9; licence "Public Domain:
    Citation Requested".
23. arch 9.0.0 ([PyPI](https://pypi.org/project/arch/), [skewed t](https://arch.readthedocs.io/en/latest/univariate/generated/arch.univariate.SkewStudent.html))
    and LightGBM 4.7.0 ([PyPI](https://pypi.org/project/lightgbm/)).
24. Quartz, The 10 worst days in stock market history, [qz.com](https://qz.com/worst-days-in-stock-market-history):
    the S&P 500 fell 20.47 % on 1987-10-19.
