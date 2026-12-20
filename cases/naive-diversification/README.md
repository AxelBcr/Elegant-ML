---
title: "1/N against optimised portfolios: naive diversification judged out of sample"
slug: naive-diversification
status: not-reproduced
domain: portfolio choice
problem: "monthly allocation across N equity portfolios from rolling 120-month estimates, judged on out-of-sample Sharpe ratio, with certainty-equivalent return and turnover beside it"
sources:
  - doi:10.1093/rfs/hhm075 (DeMiguel, Garlappi, Uppal, Review of Financial Studies 22(5), 2009)
  - https://users.nber.org/~confer/2006/si2006/ap/uppal.pdf (2006 NBER version with the implementation appendix; archived at https://web.archive.org/web/20260108211245/https://users.nber.org/~confer/2006/si2006/ap/uppal.pdf)
  - Kan and Zhou, Optimal portfolio choice with parameter uncertainty, Journal of Financial and Quantitative Analysis 42, 2007 (draft https://cicfconf.org/past/cicf2005/paper/20050116040506.PDF)
  - https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
data:
  name: Kenneth R. French Data Library, monthly returns (10 industry portfolios, 25 size and book-to-market portfolios, Fama/French factors, momentum), 2005 and 2024 vintages
  url: https://web.archive.org/web/20051030003543id_/http://mba.tuck.dartmouth.edu:80/pages/faculty/ken.french/ftp/10_Industry_Portfolios_old.zip
  licence: "Custom terms of Fama and French: use 'as academics would, to produce summary statistics, charts, and figures' and do 'not allow redistribution of the data in any form' (data library page, read 2026-12-16). Fetched by script into the ignored data/ folder; results hold summary statistics only."
  sha256: 8cc8b5144c476ad4116dedafc7cd8afbde7b372450a2a4735b12a31c4a611dfd
  files:
    - path: data/v2005/10_Industry_Portfolios_old.zip
      url: https://web.archive.org/web/20051030003543id_/http://mba.tuck.dartmouth.edu:80/pages/faculty/ken.french/ftp/10_Industry_Portfolios_old.zip
      bytes: 102325
      sha256: 8cc8b5144c476ad4116dedafc7cd8afbde7b372450a2a4735b12a31c4a611dfd
      release: 200412 CRSP database, data 1926-07 to 2004-12
    - path: data/v2005/25_Portfolios_5x5_.zip
      url: https://web.archive.org/web/20051029233131id_/http://mba.tuck.dartmouth.edu:80/pages/faculty/ken.french/ftp/25_Portfolios_5x5_.zip
      bytes: 229586
      sha256: 513fe3022d0f0f4ef16bd7168fec0d9a97c9779fe38b84bd9c1e1aee4aab42ef
      release: 200508 CRSP database, data 1926-07 to 2005-08
    - path: data/v2005/F-F_Research_Data_Factors_TXT.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/Historical_Archives/08%202005%20Update/ftp/F-F_Research_Data_Factors_TXT.zip
      bytes: 11538
      sha256: 5788b202778d8249dfdc279590374f81f19432cd7576932d6df6ef8131a2c74a
      release: 200507 CRSP database, data 1926-07 to 2005-07
    - path: data/v2005/F-F_Momentum_Factor.zip
      url: https://web.archive.org/web/20051029233931id_/http://mba.tuck.dartmouth.edu:80/pages/faculty/ken.french/ftp/F-F_Momentum_Factor.zip
      bytes: 5323
      sha256: d9688cd1c11d789fcbeb35df65ca285e1cd289ea9e3a71fad541be5413522888
      release: 200509 CRSP database, data 1927-01 to 2005-09
    - path: data/v2005/10_Industry_Portfolios.zip
      url: https://web.archive.org/web/20051029235839id_/http://mba.tuck.dartmouth.edu:80/pages/faculty/ken.french/ftp/10_Industry_Portfolios.zip
      bytes: 105287
      sha256: a3e93abe4b8a7fa3aaed9444f9b46e93461d9ca53eea3f74a5c3aad2fa1310ce
      release: 200505 CRSP database, revised industry definitions (ablation 5 only)
    - path: data/v2024/10_Industry_Portfolios_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/10_Industry_Portfolios_CSV.zip
      bytes: 116861
      sha256: 1eb28f260f86ea45f67271a1587e5dd2bf7739809992f34fa566683f953a028f
      release: 202412 CRSP database (legacy FIZ format), data 1926-07 to 2024-12
    - path: data/v2024/25_Portfolios_5x5_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/25_Portfolios_5x5_CSV.zip
      bytes: 539073
      sha256: 001192d749700f39c423477a8c3202b0a486f9ab875f41143362e6158d40690f
      release: 202412 CRSP database (legacy FIZ format), data 1926-07 to 2024-12
    - path: data/v2024/F-F_Research_Data_Factors_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/F-F_Research_Data_Factors_CSV.zip
      bytes: 12995
      sha256: fc9e41cc3b66c62fa8f565a01fb4c8c0d7962c777303c46b8ab7102190b98ea2
      release: 202412 CRSP database (legacy FIZ format), data 1926-07 to 2024-12
    - path: data/v2024/F-F_Momentum_Factor_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/F-F_Momentum_Factor_CSV.zip
      bytes: 5539
      sha256: ddf2d51164f44ab1950837ab8469885e03e186a1f86c96f5297623b8b3c5c604
      release: 202412 CRSP database (legacy FIZ format), data 1927-01 to 2024-12
    - path: data/v2024/48_Industry_Portfolios_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/48_Industry_Portfolios_CSV.zip
      bytes: 473290
      sha256: 2c4117d02543f66882ce3abd7f83cf07f44a4ec77caf2701b8b6d4662df117cd
      release: 202412 CRSP database (legacy FIZ format), data 1926-07 to 2024-12 (ablation 4 only)
    - path: data/live/10_Industry_Portfolios_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/10_Industry_Portfolios_CSV.zip
      bytes: 119077
      sha256: 33f09b685ca024356d8240c4e9c7be3d4c445687a275714b9b94d64aefbb1ad1
      release: 202610 CRSP database (CIZ format), data to 2026-10; replaced monthly by the library
    - path: data/live/25_Portfolios_5x5_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_CSV.zip
      bytes: 549792
      sha256: 2620276e6c6bc05e53ced0e329e4285ade808c5f27e195e4bf4615a87e1b1e81
      release: 202610 CRSP database (CIZ format), data to 2026-10; replaced monthly by the library
    - path: data/live/F-F_Research_Data_Factors_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip
      bytes: 13094
      sha256: f1a8f8fbe751f733e5d4382744cbf0732160a288f10af8aba400867d8fa029ba
      release: 202610 CRSP database (CIZ format), data to 2026-10; replaced monthly by the library
    - path: data/live/F-F_Momentum_Factor_CSV.zip
      url: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip
      bytes: 5612
      sha256: ea83a1f0152077a624330ebe273e38b7e2c817c51950acf5365fd299b25ac60b
      release: 202610 CRSP database (CIZ format), data to 2026-10; replaced monthly by the library
score_claimed: 8/14
score_verified: 9/14
rubric: 0.1.1
updated: 2026-12-17
---

# 1/N against optimised portfolios: naive diversification judged out of sample

## At a glance

- **Verdict**: not-reproduced (elegant, lower edge of the band)
- **Score**: verified 9/14; claimed 8/14; rubric 0.1.1
- **Deciding choice**: mv-c uses convention A (the long-only tangency portfolio), the default of a choice rule fixed before the run; flips to partly-reproduced under convention B, fully invested with gamma = 1 (tested by rerun), where C4 holds at 1 and 1.
- **Regime**: four Fama-French datasets with a 120-month window and 377 out-of-sample months; the main run took 10 min 6 s on a loaded machine.
- **Main failure**: C4: under convention A, mv-c and bs-c beat 1/N on FF-1-factor and FF-4-factor with p at most 0.003, so K_max is 2 against the source's 1.
- **Checks**: script lint 0 errors, 1 warning for `live_vintage.json`, written only when the live files change (2026-12-20); judge 2026-12-17 (the verdict sits one HAC p-value, 0.0506, from the BASE gate)

## In one paragraph

Each month an investor splits wealth across N equity portfolios using the last 120 months of returns, and the
choice is judged on its out-of-sample Sharpe ratio, with certainty-equivalent return (CEQ) and turnover beside it.
The elegant solution estimates nothing: it holds 1/N of wealth in each asset and rebalances monthly. DeMiguel,
Garlappi and Uppal (RFS 2009) report that none of 14 optimising rules beats 1/N consistently across seven datasets,
and prove that sample mean-variance needs an estimation window of about 3,000 months to beat 1/N with 25 assets. This
case rebuilds the comparison on the four datasets built from the Fama-French library, with the 2005 data vintage for
the paper's sample and the 2024 vintage for twenty years after publication, adds Ledoit-Wolf minimum variance and
volatility timing as stronger baselines, and runs one ablation per competing explanation. The lesson to confirm: when
the moments to estimate are many against the window and the assets' Sharpe ratios are close, an optimiser's
estimation loss exceeds its diversification gain.

## The problem

- **Decision**: at the end of each month $t$, the weights $w_t \in \mathbb{R}^N$ of a portfolio of $N$ risky assets,
  held through month $t+1$, with $\mathbf{1}_N^\top w_t = 1$ (risky assets only; the T-bill is the reference for
  excess returns). Every rule sees only the previous $M = 120$ monthly excess returns (rolling window).
- **Judged metric**: the out-of-sample Sharpe ratio of strategy $k$ (RFS eq. 12),
  $$\widehat{SR}_k = \frac{\hat\mu_k}{\hat\sigma_k}, \qquad r_{k,t+1} = w_{k,t}^\top R_{t+1},$$
  with $R_{t+1}$ the vector of monthly excess returns (decimal per month), and $\hat\mu_k$, $\hat\sigma_k$ the sample
  mean and standard deviation of the $T-M$ out-of-sample returns $r_{k,t+1}$ ($T$ months of data). Its difference
  from 1/N is tested with the Jobson-Korkie statistic with Memmel's correction (Protocol). Beside it, as in the
  source:
  - CEQ (RFS eq. 14): $\widehat{CEQ}_k = \hat\mu_k - \tfrac{\gamma}{2}\hat\sigma_k^2$ with risk aversion
    $\gamma = 1$, in excess return per month;
  - turnover (RFS eq. 15): $\frac{1}{T-M}\sum_t \sum_{j=1}^{N} \lvert w_{k,j,t+1} - w_{k,j,t^+}\rvert$, with
    $w_{k,j,t^+}$ the weight just before rebalancing (after the month's returns have moved it), a share of wealth
    traded per month;
  - return-loss at proportional costs of 50 basis points (RFS eqs. 16-17): the extra monthly return strategy $k$
    needs to match 1/N's net Sharpe ratio; reported.
- **Data**: monthly value-weighted returns from the Kenneth R. French Data Library, all real. Simulated returns
  appear only in claim C6 (the source's market model, generating process in the Protocol) and in the tests. Five of
  the source's seven datasets come from this library (four with published tables; FF-3-factor is unreported); the S&P
  sector data (from R. Wessels) and the MSCI country indexes are private and stay as published references.
- **Constraints**: monthly rebalancing; frictionless Sharpe ratio and CEQ (costs enter only the return-loss);
  shortsales allowed except in the constrained arms; every knob fixed by its source, none tuned on the evaluation
  months.

| Dataset | $N$ | Assets (excess returns) | Paper sample | Files |
|---|---|---|---|---|
| Industry | 11 | 10 industry portfolios minus RF; Mkt-RF | 1963-07 to 2004-11 (497 months) | 10 industry, factors |
| MKT/SMB/HML | 3 | Mkt-RF, SMB, HML | same | factors |
| FF-1-factor | 21 | 20 size and book-to-market portfolios minus RF (the five largest-size portfolios dropped, as in Wang 2005); Mkt-RF | same | 25 portfolios, factors |
| FF-4-factor | 24 | the same 20; Mkt-RF, SMB, HML, UMD | same | 25 portfolios, factors, momentum |

Source: RFS Table 2 and Appendix A. FF-3-factor ($N = 23$: the 20 plus Mkt-RF, SMB, HML) is run and reported without
a target; the source calls its results "very similar" to FF-1-factor (Table 3 note).

## The elegant solution

**The rule** (RFS section 1.1): $w^{ew}_t = \tfrac{1}{N}\mathbf{1}_N$ at every rebalancing date. It has no parameter
and reads no data. It equals the mean-variance portfolio $\Sigma^{-1}\mu / \mathbf{1}^\top\Sigma^{-1}\mu$ under the
restriction $\mu \propto \Sigma\mathbf{1}_N$ (expected returns proportional to total risk), so it is the limit of
shrinking every estimated moment to a common structure.

**Why it can win: the expected loss from estimation** (RFS section 4, Proposition 1, proof in Appendix B, built on
Kan and Zhou 2007, eqs. 13-20). A mean-variance investor with utility $U(x) = x^\top\mu - \tfrac{\gamma}{2}x^\top\Sigma
x$ over the risky weights $x$ (the rest in the T-bill) attains $U(x^*) = S_*^2/(2\gamma)$ at $x^* = \Sigma^{-1}\mu /
\gamma$, where $S_*^2 = \mu^\top\Sigma^{-1}\mu$ is the squared monthly Sharpe ratio of the tangency portfolio. With
i.i.d. normal returns and the sample moments $\hat\mu = \frac1M\sum_t R_t$,
$\hat\Sigma = \frac1M\sum_t (R_t - \hat\mu)(R_t - \hat\mu)^\top$ (so $M\hat\Sigma \sim W_N(M-1, \Sigma)$), the plug-in
rule $\hat x = \hat\Sigma^{-1}\hat\mu/\gamma$ loses in expectation

$$L_{mv} = \frac{1}{2\gamma}\Big[(1-k)\,S_*^2 + h\Big], \qquad
k = \frac{M}{M-N-2}\Big(2 - \frac{M(M-2)}{(M-N-1)(M-N-4)}\Big), \qquad
h = \frac{N M (M-2)}{(M-N-1)(M-N-2)(M-N-4)},$$

while 1/N, held at its best scale, loses $L_{ew} = \frac{1}{2\gamma}(S_*^2 - S_{ew}^2)$ with
$S_{ew}^2 = (\mathbf{1}^\top\mu)^2 / (\mathbf{1}^\top\Sigma\mathbf{1})$. Sample mean-variance beats 1/N when
$k S_*^2 - S_{ew}^2 - h > 0$ (RFS eq. 26); the critical window $M^*$ is the smallest $M$ that satisfies it (eq. 22).
With only the mean unknown the loss is $N/(2\gamma M)$, and the condition reads $S_*^2 - S_{ew}^2 > N/M$: the monthly
diversification gain must exceed the number of means estimated divided by the window length. Calibrated to US equity
($S_* = 0.15$, $S_{ew} = 0.12$ per month), $M^*$ exceeds 3,000 months for $N = 25$ and 6,000 months for $N = 50$
(Figure 1, panel E).

**Assumptions**: returns i.i.d. over time and jointly normal with constant moments; 1/N's loss uses its best scale
(Appendix B, eqs. B5-B6), which removes market timing; the theorem concerns risky-plus-T-bill portfolios, while the
empirical tables evaluate normalised risky-only weights (RFS eq. 1). The screen shows fat tails and mild
autocorrelation in every series, so the theorem sets orders of magnitude and the empirical comparison carries the
claim.

**A second mechanism named by the source**: the assets are portfolios of stocks with low idiosyncratic volatility,
which narrows the gap between naive and optimal diversification; the source's simulations show the optimisers ahead
only when idiosyncratic volatility is very high (75 % a year, $N \approx 10$, $M > 120$: section 5.2 and footnote
23).

## Baselines

Every arm uses the same rolling window ($M = 120$), the same months, and knobs fixed by its source: zero tuning on
the evaluation months, the same budget 1/N gets. Notation for one window: $\hat\mu$ the sample mean; $\hat\Sigma$ the
covariance with divisor $M$ (maximum likelihood) unless stated; $\hat\mu_{min} = \hat\mu^\top\hat\Sigma^{-1}\mathbf{1}
/ \mathbf{1}^\top\hat\Sigma^{-1}\mathbf{1}$ the mean of the sample global minimum-variance portfolio. An unconstrained
rule gives a vector $x$, normalised to $w = x / \lvert\mathbf{1}^\top x\rvert$ (RFS eq. 1); scalar factors and
$\gamma$ cancel there.

| Code | Rule | Source | Why it is here |
|---|---|---|---|
| mv | $x = \hat\Sigma^{-1}\hat\mu$ | RFS 1.2 | plug-in Markowitz |
| bs | Jorion's Bayes-Stein means and covariance (below), $x = \hat\Sigma_{bs}^{-1}\hat\mu_{bs}$ | RFS 1.3.2, eqs. 4-5; NBER 2006 App. A.1 | shrinks the means toward $\hat\mu_{min}$ |
| min | $x = \hat\Sigma^{-1}\mathbf{1}$ | RFS 1.4.1 | drops the means |
| vw | Mkt-RF, weight 1, zero turnover | RFS 1.4.2 | the market |
| mv-c, bs-c | mv and bs with $x \ge 0$ (below) | RFS 1.5 | constraints act as shrinkage of the means |
| min-c | $\min_w w^\top\hat\Sigma w$ s.t. $\mathbf{1}^\top w = 1$, $w \ge 0$ | RFS 1.5; Jagannathan and Ma 2003 | the source's best optimiser |
| g-min-c | min-c with $w \ge \frac{1}{2N}\mathbf{1}$ | RFS 1.5 | halfway between min-c and 1/N |
| mv-min | Kan-Zhou three-fund rule (below) | RFS 1.6.1; NBER 2006 App. A.4; Kan and Zhou eqs. 63-67 | optimal mix of tangency and minimum variance under estimation risk |
| ew-min | $w = c\,\frac1N\mathbf{1} + d\,\hat\Sigma^{-1}\mathbf{1}$, $c + d\,\mathbf{1}^\top\hat\Sigma^{-1}\mathbf{1} = 1$ (below) | RFS 1.6.2; NBER 2006 App. A.5 | optimal mix of 1/N and minimum variance |
| lw-min (extension) | min with the Ledoit-Wolf covariance | Ledoit and Wolf 2004 (JMVA); scikit-learn `LedoitWolf` | covariance shrinkage, the family the source left out (RFS 1.5) |
| vt (extension) | $w_i = \hat\sigma_i^{-2} / \sum_j \hat\sigma_j^{-2}$ | Kirby and Ostdiek 2012, volatility timing with $\eta = 1$ | low-turnover rule from the main published critique |
| mv in sample | mv estimated on all $T$ months, evaluated on the same months (RFS eq. 13) | RFS Table 3 | estimation-free upper bound (look-ahead, reference only) |
| dm, mp | Pástor Data-and-Model ($\sigma_\alpha = 1\%$); MacKinlay-Pástor | RFS 1.3.3, 1.4.3 | published values only, as fixed references |

**Bayes-Stein** (Jorion 1986, as implemented in NBER 2006 App. A.1, eqs. A1-A5). With
$\tilde\Sigma = \frac{1}{M-N-2}\sum_s (R_s - \hat\mu)(R_s - \hat\mu)^\top$ and $\tilde\mu_{min}$ computed with
$\tilde\Sigma$:

$$\hat\phi = \frac{N+2}{(N+2) + M(\hat\mu - \tilde\mu_{min}\mathbf{1})^\top\tilde\Sigma^{-1}(\hat\mu - \tilde\mu_{min}\mathbf{1})}, \qquad \hat\tau = M\frac{\hat\phi}{1-\hat\phi},$$

$$\hat\mu_{bs} = (1-\hat\phi)\hat\mu + \hat\phi\,\tilde\mu_{min}\mathbf{1}, \qquad
\hat\Sigma_{bs} = \tilde\Sigma\Big(1 + \frac{1}{M+\hat\tau}\Big) + \frac{\hat\tau}{M(M+1+\hat\tau)}\,\frac{\mathbf{1}\mathbf{1}^\top}{\mathbf{1}^\top\tilde\Sigma^{-1}\mathbf{1}}.$$

**Constrained mean-variance** (mv-c, bs-c). RFS section 1.5 adds $x \ge 0$ to problem (2):
$x = \arg\max_{x \ge 0}\ x^\top\hat\mu - \tfrac12 x^\top\hat\Sigma x$ (`quadprog`), then $w = x/\mathbf{1}^\top x$. This
is the long-only tangency portfolio, independent of $\gamma$ (convention A). The 2005 working paper describes the
constraint as one "that prohibits short sales and/or borrowing", which reads as $x \ge 0$, $\mathbf{1}^\top x \le 1$
with $\gamma = 1$ (convention B). Choice rule, fixed now: compute the in-sample Sharpe ratio of mv-c under A and B on
Industry and MKT/SMB/HML (V2005) on both windows (all $T$ months and the 377 out-of-sample months); if exactly one
convention lands within 0.005 of both working-paper values (0.15995, WP Table 4 panel A; 0.27391, WP Table 6 panel A)
in either window, it is used for every target; otherwise A. A window where every $\hat\mu_i \le 0$ gives $x = 0$ under
A; that month uses the min-c weights and the run logs the count.

**Kan-Zhou three-fund rule** (mv-min), with the maximum-likelihood $\hat\Sigma$ (Kan and Zhou eq. 8):

$$\hat\psi^2 = (\hat\mu - \hat\mu_{min}\mathbf{1})^\top\hat\Sigma^{-1}(\hat\mu - \hat\mu_{min}\mathbf{1}), \qquad
\hat\psi_a^2 = \frac{(M-N-1)\hat\psi^2 - (N-1)}{M} + \frac{2(\hat\psi^2)^{(N-1)/2}(1+\hat\psi^2)^{-(M-2)/2}}{M\,B_{\hat\psi^2/(1+\hat\psi^2)}\big(\frac{N-1}{2}, \frac{M-N+1}{2}\big)},$$

$$x = \frac{\hat\psi_a^2}{\hat\psi_a^2 + N/M}\,\hat\Sigma^{-1}\hat\mu + \frac{N/M}{\hat\psi_a^2 + N/M}\,\hat\mu_{min}\,\hat\Sigma^{-1}\mathbf{1},$$

where $B_x(a,b) = \int_0^x y^{a-1}(1-y)^{b-1}dy$ is the unregularised incomplete beta function (`betainc(a, b, x) *
beta(a, b)` in scipy) and the leading factor $(M-N-1)(M-N-4)/(\gamma M(M-2))$ of WP eq. A14 cancels in the
normalisation. Compute the second term of $\hat\psi_a^2$ in logs (`betaln`, `log(betainc)`), which keeps it finite at
$M = 6000$; log any window with $\hat\psi_a^2 \le 0$.

**ew-min** (NBER 2006 App. A.5, eqs. A23-A29). The weights $c$, $d$ minimise the expected variance of
$c\frac1N\mathbf{1} + d\hat\Sigma^{-1}\mathbf{1}$ under the Wishart moments $E[W^{-1}]$, $E[W^{-2}]$ (Haff 1979),
subject to the weights summing to one. With $a = \mathbf{1}^\top\hat\Sigma\mathbf{1}$,
$b = \mathbf{1}^\top\hat\Sigma^{-1}\mathbf{1}$ (the appendix writes the true $\Sigma$; the plug-in uses the
maximum-likelihood $\hat\Sigma$) and $\kappa = M^2(M-2)/\big((M-N-1)(M-N-2)(M-N-4)\big)$:

$$d = \frac{(M-N-2)\,a\,b - N^2 M}{N^2(M-N-2)\,\kappa\,b - 2MN^2 b + (M-N-2)\,a\,b^2}, \qquad c = 1 - d\,b.$$

(Derived here from eq. A29 by the first-order condition; it matches the appendix's printed expression term by term.)

**lw-min**: $\hat\Sigma_{LW}$ = `sklearn.covariance.LedoitWolf().fit(window).covariance_` (target: scaled identity,
shrinkage intensity estimated in each window), $w = \hat\Sigma_{LW}^{-1}\mathbf{1} / \mathbf{1}^\top\hat\Sigma_{LW}^{-1}
\mathbf{1}$.

**vt**: the window's sample variances, $\eta = 1$ in Kirby and Ostdiek's family $w_i \propto \hat\sigma_i^{-2\eta}$;
their own estimation choices may differ, and this specification belongs to the case.

**Why these are the right comparison**: the source's own set, whose strongest members (min-c, g-min-c, ew-min) are the
strongest reasonable alternatives on these data; the covariance-shrinkage rule the source set aside on the strength of
Jagannathan and Ma's finding that the constrained sample covariance "performs almost as well" (RFS section 1.5); and
the timing rule from the critique that attributes 1/N's lead to the research design (Kirby and Ostdiek 2012).

## Why it is elegant

Scorecard of 1/N from the source alone. An independent judge scored it first (batch C report, candidate C3, claimed
pass, 10/14) from the 2005 working paper, because the published article was blocked (HTTP 403). It is re-checked here
against the published article (PDF copy), the 2006 NBER version and the rubric's current anchors and gates. Changes:
COST 2 to 1; UNC 1 to 0 after the independent plan review (finding 4); the evidence for THEORY and BASE now comes from
the published tables; the other scores stand.

### Scorecard: naive-diversification, 1/N (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 1 | 1/N "does not involve any optimization or estimation and completely ignores the data" (RFS 1.1); it is judged on out-of-sample Sharpe ratio, CEQ and turnover (RFS section 2, eqs. 12, 14, 15). Proposition 1 links the rule to expected CEQ under i.i.d. normal returns: an argument on the judged metric, with no optimisation of it. |
| THEORY | 1 | Proposition 1 is proved (RFS Appendix B) from Kan and Zhou's exact expected-utility formulas. Its assumptions go unchecked on the empirical data; the source itself: "This assumption is typically violated in the data" (footnote 16). The screen confirms: Jarque-Bera rejects normality for 33 of 33 series. |
| PARAMS | 2 | Zero fitted parameters: "a portfolio weight $w^{ew}_t = 1/N$ in each of the $N$ risky assets" (RFS 1.1). |
| READ | 2 | Equal weights, known before any data arrive; an expert predicts every output exactly. |
| BASE | 1 | RFS Table 3: 1/N ties the best optimiser on Industry (best ew-min 0.1576 against 0.1353, p = 0.21) and MKT/SMB/HML (best mv-min 0.2546 against 0.2240, p = 0.22), where no optimiser beats it beyond noise; it loses beyond noise on FF-1-factor to min, ew-min, mv-c and bs-c, and on FF-4-factor to min-c and g-min-c; it beats mv, bs and mv-min beyond noise on FF-1-factor. No optimiser wins on two datasets, so against any single strong baseline 1/N ties or wins in at least three of four: BASE 1, gate not triggered. The source: min-c's Sharpe ratio is "statistically superior to that of the 1/N strategy in only one of the seven empirical datasets" (introduction). |
| COST | 1 | Adjusted from 2. Monthly data and seconds of compute, with no code, no stated data vintage, two of six reported datasets private (S&P sectors from R. Wessels, MSCI indexes: Appendix A.1, A.3), and the implementation details in a separate appendix "available from the authors" (section 6), found here in the 2006 NBER version. Anchor 2 needs pinned inputs and one command. |
| UNC | 0 | Point weights; the JK-Memmel and delta-method p-values (Tables 3-4) belong to BASE. |

Score: 8 / 14 (57 %). Verdict: partly elegant. Flags: none from GOAL.
Red flags:
- Elegance by omission: the assets are already diversified portfolios, which favours 1/N (the source says so in its
  introduction and section 5.2). Touches BASE; ablation 4.
- Research design: Kirby and Ostdiek (2012, abstract) attribute 1/N's lead "largely" to a design "which focuses on
  portfolios that are subject to high estimation risk and extreme turnover". Touches BASE for the unconstrained arms;
  ablation 3.
- Overlapping evidence: the four public datasets cover the same months, so they are four views of one period.

Open checks: THEORY (assumption diagnostics; Proposition 1 calibrated per dataset, ablation 1); BASE (C4+ and C7 with
lw-min and vt, scored by the verified-BASE rule in Results; size of the JK-Memmel test on simulated data, HAC and
bootstrap intervals on the real data); COST (the case's one-command run). UNC stays 0: the rule issues point weights.

For contrast, min-c, the source's best optimiser, estimates $N(N+1)/2$ covariance entries per window (66 for
Industry, 300 for FF-4-factor) from 120 months and trades 1.1 to 3.9 times as much as 1/N (Table 5); it would score
PARAMS 1 at best.

### Verified pass (independent judge, 2026-12-17)

The independent judge's verified pass, quoted from its report. Two sentences of the HAC red flag are reworded to this
repository's writing rules; the rest is verbatim.

#### Scorecard: naive-diversification, 1/N (pass: claimed and verified)

I judged this case without having built or run it. I read the README, `results/` and `src/` and compared the numbers against them. I had no way to execute code, so I did not re-run anything. Run times come from the committed logs.

**Problem.** Monthly weights on N equity portfolios from a rolling 120-month window, judged on out-of-sample Sharpe ratio. CEQ and turnover are reported beside it.

**Objective lines.** The rule optimises nothing and ignores the data. It is judged on out-of-sample Sharpe ratio against 1/N, with the one-sided Jobson-Korkie test with Memmel's correction (JK-Memmel) plus Ledoit-Wolf HAC tests and a block bootstrap.

**Pre-set rules.** The plan's targets, the mv-c convention rule and the verified-BASE rule were committed before the run (commits `0cd1550` and `e2192ff`, run commit `9d85472`). The diff `e2192ff..9d85472` adds results only and changes no rule. I applied the plan's BASE rule as written.

| Code | Claimed | Verified | Evidence for the verified score |
|---|---|---|---|
| GOAL | 1 | 1 | 1/N optimises nothing. Proposition 1 links it to expected CEQ under i.i.d. normal returns (`theory.py`), an argument for the judged metric. |
| THEORY | 1 | 1 | **Prop. 1:** C5 gives 13 of 13 critical windows (`metrics.json` 2230-2338: 320, 633, 1260, 270, 534, 1061, 947, 1888, 1540, 3239, 6470, 1669, 3331). **Simulation:** the pattern reproduces (C6a 97 of 99 cells), and `test_critical_window_simulated_crossing` passes. **Data:** the assumptions fail (Jarque-Bera rejects normality for 33 of 33 series; lag-1 autocorrelation median 0.114). **Windows:** mv trails 1/N at M = 120 on all four datasets, FF-1-factor flips to +0.357 at M = 240, and FF-4-factor does not hold the flip (-0.114 at 360). |
| PARAMS | 2 | 2 | Zero fitted parameters (`strategies.py`: `out["1/N"] = one / n`). The window M = 120 and the asset menu are inputs, and the menu moves the ranking (ablation 5). |
| READ | 2 | 2 | Equal weights, known in advance. |
| BASE | 1 | 1 | **Plan rule (C7a, HAC, against min-c and lw-min):** `metrics.json` 13900-13915 gives BASE = 1. lw-min beats 1/N on FF-1-factor only (0.2403 against 0.151, HAC p = 0.00068). 1/N beats both on MKT/SMB/HML (lw-min HAC p = 0.0373). The gate stays off. See Open checks for how close it is. |
| COST | 1 | 2 | Code, 21 tests (18 s) and the sha256-pinned fetch are in the repo. `uv.lock` and exact pins in `pyproject.toml` fix the dependencies. `log_main.txt` records the main run at 10 min 6 s on a loaded desktop, and the ablations took 4 min 14 s. No manual step. Two scripted commands (`fetch`, then `run`) fill the "one command" anchor. The Internet Archive supplies the 2005 vintage. |
| UNC | 0 | 0 | Point weights. The JK, HAC and bootstrap rows belong to BASE. No coverage was checked on held-out data. Only the size of the tests was checked, on i.i.d. normal simulations. |

**Score.** Claimed 8 / 14 (57 %), partly elegant. Verified 9 / 14 (64 %), the lower edge of the "elegant" band. The gap is COST alone, from the code existing. The key claim did not move any score.

**Flags.** None from GOAL. The verdict depends on two boundary calls (BASE and COST).

#### Red flags found in the code and write-up

- **Timing and splits are clean.** `metrics.backtest` estimates month s on `ds.R[s-m:s]` and earns `ds.R[s]`. Nothing leaks. The in-sample mv and the "min oracle" rows are labelled reference only.
- **Convention B was chosen after seeing the targets.** The README discloses it as a sensitivity. That is the largest forking-paths item in the case.
- **The BASE gate is nearly triggered.** lw-min on C7a FF-4-factor has HAC p = 0.0506 and JK p = 0.0569. A p below 0.05 gives lw-min two wins, BASE = 0 and the "simplification" gate.
- **The baseline set in the BASE rule is narrow.** vt is outside it, yet vt beats 1/N on FF-1-factor (HAC p about 0.002) and on FF-4-factor in C7a by JK (p = 0.041; HAC 0.092). On the paper sample lw-min wins two datasets by every test, so the same rule applied there gives 0.
- **No multiplicity correction and overlapping datasets.** K_max counts one-sided p < 0.05 across 36 tests. The four datasets cover the same months. The README says both.
- **The HAC test is the plan's simple version.** It uses a Bartlett kernel with 5 lags, where the Ledoit-Wolf 2008 recommendation is a prewhitened quadratic-spectral kernel. The bootstrap is a percentile bootstrap, where they recommend a studentised one. Both are listed as open.
- **The screen has no committed code.** The normality, kurtosis and condition-number figures came from a deleted throwaway script. Only README text carries them. THEORY stays 1 either way.
- **C6b is noise-sensitive.** The A-convention "failure" at (10, 6000) is mv-c 0.1383 against 1/N 0.1325, a gap of 0.0058 against a Monte Carlo SE up to 0.0084.
- **ew-min in the simulation is unresolved.** It misses Table 6 at N = 25 and 50, M = 120 (0.1062 against 0.081, 0.1191 against 0.0496), while matching Table 3. The README lists it as open.
- **The C1d explanation is post hoc.** "The misses track the vintage" rests on one V2024 point (mv 0.148).

#### Status: follow the pre-set convention

Keep `status: not-reproduced`, and keep the sensitivity in the headline.

- **The rule was fixed first.** It fell through to its default, A, and the status rule then gave "contradicted".
- **The outcome does not depend on the tolerance.** A lands on MKT/SMB/HML at 0.2739 against 0.27391 and misses Industry by 0.0059 against the 0.005 limit. A looser tolerance would still choose A.
- **The out-of-sample fit of B is a post-hoc fit.** It matches Table 3 within 0.008 in 8 of 8 cells and Table 5 in 24 of 24, but it was selected after the targets were known.
- **Both conventions are open.** The working paper's in-sample panel follows A and its out-of-sample tables follow B. The article's text gives A.
- **The convention flips only C4 and C7a.** No further correction changes the status. The mv-c, bs-c, C1c, C3b, C6b and C7a rows all depend on it.
- **The label should carry both readings.** Use "not-reproduced (pre-set mv-c convention A); partly-reproduced under convention B, the source's own out-of-sample form". The README's Results status already says this. The cases index should show both.

#### Contrast rows: Ledoit-Wolf minimum variance (verified pass)

I picked lw-min. It beats 1/N beyond noise on the paper sample on 2 of 4 datasets by JK, HAC and bootstrap, and on 1 of 4 over 1973-2024 and over 2005-2024. min-c wins only on FF-4-factor (paper sample) and nowhere in C7a. mv-c wins twice under A but is not a minimum-variance rule.

| Code | 1/N | lw-min | Evidence for lw-min |
|---|---|---|---|
| GOAL | 1 | 1 | It minimises variance and is judged on Sharpe ratio, a proxy evaluated on the judged metric. |
| THEORY | 1 | 1 | Ledoit-Wolf 2004 shrinkage with a scaled-identity target. Its i.i.d. and moment assumptions fail on these returns. |
| PARAMS | 2 | 0 | It estimates N(N+1)/2 covariance entries (66 to 300) from 120 months and relies on one shrinkage intensity per window. The intensity's spread is unreported. `test_lw_min_identity` only checks the Σ = I case. |
| READ | 2 | 1 | The tilt toward low-variance, low-correlation assets reads clearly. The signs and sizes of individual weights do not. |
| BASE | 1 | 1 | Beats 1/N on 2 of 4 paper-sample datasets: FF-1-factor 0.2724 against 0.1622 and FF-4-factor 0.3480 against 0.1755. In C7a it wins 1 of 4 (FF-4-factor HAC p = 0.0506). It loses CEQ at γ = 1 on FF-4-factor (0.00243 against 0.00718, p = 0.020; p = 0.0037 in C7a). Turnover is 17.2 times 1/N's on FF-1-factor and 4.7 times on FF-4-factor. At 50 basis points the return-loss is still negative (-0.0028 and -0.0008). |
| COST | 2 | 2 | `LedoitWolf().fit(window)` costs seconds. |
| UNC | 0 | 0 | Point weights. |

lw-min scores 6 / 14 (43 %), partly elegant, against 1/N's 9 / 14. The gap comes from PARAMS and READ. For one contrast, min-c scores PARAMS 1 at best and its Sharpe wins are confined to FF-4-factor.

#### Verdict

1. **Verdict:** elegant at the lower edge of the band (9 / 14). It becomes "simplification" if one HAC p-value on lw-min drops from 0.0506 below 0.05. The status stays `not-reproduced` under pre-set convention A, with the convention-B result reported beside it.
2. **Weakest evidence:** BASE. The rule counts C7a only, and the verdict sits one HAC p-value from the gate.
3. **Check that would settle it:** re-run the C7a Sharpe-difference tests for lw-min and vt with the Ledoit-Wolf 2008 recommended HAC kernel and a studentised bootstrap, and count the datasets where 1/N loses.

### Checks after the verified pass

The judge's open checks for BASE and COST, run on 2026-12-17 after the verified pass. They leave the status and the
verified score as they are.

**1, BASE: C7a with the inference Ledoit and Wolf (2008) recommend** (`check_lw2008`, `results/check_lw2008.json`).
Same 618 months (1973-07 to 2024-12, V2024) and the same returns as C7a; the plan's Bartlett p-values come out equal
to `metrics.json`. Two further tests of the Sharpe-ratio difference: the HAC test with VAR(1) prewhitening (Andrews and
Monahan 1992, singular values capped at 0.97), the quadratic-spectral kernel with Andrews' (1991) AR(1) plug-in
bandwidth and the $T/(T-4)$ factor of Ledoit and Wolf's code; and their studentised circular block bootstrap (4,999
resamples, the original-world standard error from that HAC, the bootstrap-world one from the resampled blocks).
Ledoit and Wolf choose the block length by calibration; this check reports block lengths of 4, 6, 8, 10 and 12 months.
p-values are one-sided in the direction of the difference, as the BASE rule reads them; size tests on simulated null
pairs cover both new tests (`tests/test_inference.py`).

| Dataset | Arm | Sharpe ratio (1/N) | HAC, Bartlett (plan) | HAC, prewhitened QS | Studentised bootstrap, blocks 4 to 12 |
| --- | --- | --- | --- | --- | --- |
| Industry | min-c | 0.167 (0.155) | 0.283 | 0.296 | 0.293 to 0.300 |
| Industry | lw-min | 0.171 (0.155) | 0.270 | 0.289 | 0.284 to 0.292 |
| Industry | vt | 0.162 (0.155) | 0.066 | 0.076 | 0.073 to 0.081 |
| MKT/SMB/HML | min-c | 0.126 (0.172) | 0.031 | 0.028 | 0.029 to 0.047 |
| MKT/SMB/HML | lw-min | 0.133 (0.172) | 0.037 | 0.034 | 0.035 to 0.055 |
| MKT/SMB/HML | vt | 0.133 (0.172) | 0.016 | 0.015 | 0.014 to 0.028 |
| FF-1-factor | min-c | 0.161 (0.151) | 0.267 | 0.256 | 0.258 to 0.266 |
| FF-1-factor | lw-min | 0.240 (0.151) | < 0.001 | < 0.001 | < 0.001 to 0.001 |
| FF-1-factor | vt | 0.160 (0.151) | 0.002 | 0.012 | 0.004 to 0.005 |
| FF-4-factor | min-c | 0.220 (0.159) | 0.072 | 0.064 | 0.059 to 0.070 |
| FF-4-factor | lw-min | 0.230 (0.159) | 0.051 | 0.055 | 0.053 to 0.067 |
| FF-4-factor | vt | 0.169 (0.159) | 0.092 | 0.077 | 0.079 to 0.091 |

- 1/N loses beyond noise on one dataset of four, FF-1-factor, to lw-min and to vt, under all three tests and every
  block length; min-c beats it on none.
- The cell next to the gate moves away from 0.05: lw-min on FF-4-factor goes from 0.0506 (Bartlett) to 0.055
  (prewhitened QS) and 0.053 to 0.067 (bootstrap). vt on FF-4-factor stays between 0.077 and 0.092.
- 1/N beats min-c and lw-min on MKT/SMB/HML under the prewhitened QS test and the bootstrap with blocks up to 8
  months; with 10- and 12-month blocks lw-min's p-value reaches 0.050 and 0.055.
- BASE by the plan's rule is 1 under each test, and 1 again with vt added to the rule's baseline set; the gate stays
  off. With two-sided p-values, Ledoit and Wolf's form (twice the HAC values; `p_two` for the bootstrap), 1/N still
  loses on FF-1-factor only, and its MKT/SMB/HML wins over min-c and lw-min rise above 0.05; BASE stays 1.
- The judge's point on the paper sample stands: there lw-min beats 1/N on FF-1-factor and FF-4-factor by every test in
  Results, so the same rule applied to 1963-2004 gives 0. The plan fixed C7a as the BASE sample.

**2, COST: a fresh copy.** The case folder copied to a temporary folder without `data/`, `results/` and `.venv/`,
then `uv sync` and the two documented commands, on the shared desktop with 6 worker processes, the default (loaded
machine, upper bound):

| Command | Wall time | Notes |
| --- | --- | --- |
| `uv sync` | 3.6 s | warm uv cache |
| `fetch` | 33 s | ten fixed files, byte counts and sha256 equal to the front matter; four live files, release 202610, hashes equal to the front matter |
| `run` | 22 min 47 s | parts base 30.4, base_B 6.7, c6 259.1, c6_B 201.9, c7 58.3 s (9 min 16 s); start-up and the final step (targets, tables, figures) took the other 13 min 31 s while four other cases' runs saturated the machine, and 25 s when repeated alone |

`targets.json` and the four CSV tables came out byte-identical to the committed `results/`, and every part of
`metrics.json` equal apart from wall times. Part c7 of `run` reads `data/live/`, which `fetch` used to skip
(`fetch --live` was listed as optional), so a fresh copy needed `fetch --live` as a third command; `fetch` now
downloads the live files when `data/live/` lacks them, and the fresh copy above ran that version. Once the library
publishes its next monthly release, a fresh copy gets new live files and the live rows (reported without targets)
change; every target uses the fixed vintages.

## Results

Status: not reproduced under the plan's fixed rules (run 2026-12-17); partly reproduced with the source's own form of
the constrained mean-variance rule (convention B, a sensitivity identified after the run). Targets and tolerances were
fixed on 2026-12-16, before any strategy statistic was computed. The independent plan review then computed 1/N, vw
and mv in sample on V2005 and the 13 critical windows of C5 (values in the plan changes, end of Reproduction); those
cells are known before the run, so C1a, C2a, C3a and C5 serve as pipeline checks. Every reproduced number below comes
from `uv run python -m naive_diversification.run` and `... run --ablations` (file `results/metrics.json`; the targets
with their misses in `results/targets.json`; per-cell tables in `results/table3_sharpe.csv` to
`results/table6_simulated.csv`).

### Claims

- **C1, Sharpe ratios (RFS Table 3)**: the out-of-sample Sharpe ratio of each arm on each public dataset, paper
  sample, V2005 data. Statistic: the absolute difference from the published value, per cell, with a tolerance per arm
  group (the more an arm leans on estimated means, the more a small data revision moves it); plus the significance
  class against 1/N (above with one-sided $p < 0.05$, below with $p < 0.05$, or neither).
- **C2, CEQ (Table 4)**: the same for $\widehat{CEQ}$ with $\gamma = 1$.
- **C3, turnover (Table 5 panel A)**: 1/N's absolute turnover; every other arm's turnover relative to 1/N's; and the
  ordering "in all cases the turnover for the portfolios from the optimizing models is much higher than for the
  benchmark 1/N strategy" (section 3.3).
- **C4, key claim: no optimising rule is consistently better than 1/N** (abstract: "none is consistently better than
  the 1/N rule in terms of Sharpe ratio, certainty-equivalent return, or turnover"). Statistic: for each optimising
  arm $k$ of the source (mv, bs, min, mv-c, bs-c, min-c, g-min-c, mv-min, ew-min), $K_k$ = the number of the four
  public datasets where its metric exceeds 1/N's with one-sided JK-Memmel (Sharpe) or delta-method (CEQ) $p < 0.05$;
  $K_{max} = \max_k K_k$. The source's own tables give $K_{max} = 1$ for Sharpe (min, mv-c, bs-c, ew-min on
  FF-1-factor; min-c, g-min-c on FF-4-factor) and $K_{max} = 1$ for CEQ (mv-c on FF-1-factor, $p = 0.03$; bs-c there
  at $p = 0.05$, which the source counts as significant). C4 holds when
  $K_{max} \le 1$ for both metrics and is contradicted when either reaches 2. C4+ reports the same statistic with
  lw-min and vt added.
- **C5, Proposition 1 (Figure 1 and section 4 text)**: the critical windows $M^*$ (case: mean and covariance
  unknown), 13 statements.
- **C6, simulated market model (Table 6)**: Sharpe ratios of the arms for $N \in \{10, 25, 50\}$ and
  $M \in \{120, 360, 6000\}$; and the pattern that only mv, bs and mv-min beat 1/N, at $N = 10$, $M = 6000$.
- **C7, extension after publication**: $K_{max}$ on the 2024 legacy vintage, (a) out-of-sample months 1973-07 to
  2024-12 and (b) 2005-01 to 2024-12 (months the authors never saw). The source makes no claim here; C4 is carried
  forward as a prediction. C7+ adds lw-min and vt. The live files (to 2026-10) give a sensitivity row.

**How per-unit results combine**: the unit is a (dataset, arm) cell. C1-C3 and C6a count the cells within tolerance
(match at 80 % of the cells or more, misses listed). C4 and C7 count significant wins per arm across datasets and take
the maximum, as the source reads its tables. The four datasets share their months, so no p-value is pooled across
them; a mean Sharpe difference across datasets is reported as a description.

**Uncertainty**: the source's tests (one-sided JK-Memmel for Sharpe, delta method for CEQ) decide C1e, C2e, C4 and C7.
Beside them: Ledoit-Wolf (2008) HAC p-values and 90 % paired circular block-bootstrap intervals for every Sharpe and
CEQ difference against 1/N, and $K_{max}$ recomputed with the HAC p-values (Protocol, step 6).

**Verdict rule**: reproduced when C1-C6 all match and C4 holds; partly reproduced when C4 holds and some of C1-C3, C5,
C6 miss; not reproduced when C4 is contradicted on the paper sample or most targets miss. C7 is an extension: it
enters the verified BASE score and leaves the reproduction verdict unchanged. Verified BASE, fixed now, from C7a with
HAC p-values against min-c and lw-min: 0 and the gate when either beats 1/N with $p < 0.05$ in two or more of the four
datasets; 2 when 1/N beats both with $p < 0.05$ in two or more datasets and trails in none; 1 otherwise.

### Targets (fixed 2026-12-16, before any run)

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1a | Sharpe: 1/N and vw (5 cells) | Table 3 rows 1/N, vw | 1/N 0.1353, 0.2321, 0.1622, 0.1755; vw 0.1133; 5 of 5 | at most 0.010 in at least 4 of 5 | yes |
| C1b | Sharpe: min, min-c, g-min-c, ew-min (16 cells) | Table 3 | 14 of 16; misses: min and ew-min on FF-4-factor, 0.0460 and 0.0498 (source -0.0183, -0.0161) | at most 0.020 in at least 13 of 16 | yes |
| C1c | Sharpe: mv-c, bs-c (8 cells) | Table 3 | convention A: 4 of 8; misses: both arms on MKT/SMB/HML (0.2256, 0.2458) and FF-4-factor (0.3497, 0.3476). Convention B: 8 of 8 | at most 0.030 in at least 7 of 8 | no (B: yes) |
| C1d | Sharpe: mv, bs, mv-min (12 cells) | Table 3 | 9 of 12; misses: the three arms on FF-4-factor, 0.0938, 0.0892, 0.0862 (source 0.1841, 0.1791, 0.1757) | at most 0.080 in at least 10 of 12 | no |
| C1e | Sharpe significance class against 1/N (10 arms incl. vw, 40 cells) | Table 3 p-values | convention A: 36 of 40; misses: mv-c on Industry, MKT/SMB/HML and FF-4-factor, bs-c on FF-4-factor. Convention B: 39 of 40 | same class in at least 32 of 40 | yes |
| C2a | CEQ: 1/N and vw (5 cells) | Table 4 | 1/N 0.0050, 0.0041, 0.0073, 0.0072; vw 0.0042; 5 of 5 | at most 0.0005 in at least 4 of 5 | yes |
| C2b | CEQ: min, min-c, g-min-c, ew-min (16) | Table 4 | 16 of 16 | at most 0.0010 in at least 13 of 16 | yes |
| C2c | CEQ: mv-c, bs-c (8) | Table 4 | 8 of 8 under either convention | at most 0.0015 in at least 7 of 8 | yes |
| C2d | CEQ: mv, bs, mv-min (12) | Table 4 | 12 of 12 | where the published value is at least 0.01 in absolute value: same sign and within a factor of 10; elsewhere abs. diff. at most 0.003; in at least 10 of 12 | yes |
| C2e | CEQ significance class against 1/N (40 cells) | Table 4 p-values | 38 of 40; misses: bs and mv-min on FF-4-factor fall below 1/N at $p = 0.027$ (source 0.06, 0.07) | same class in at least 32 of 40 | yes |
| C3a | 1/N turnover (4 cells) | Table 5: 0.0216, 0.0237, 0.0162, 0.0198 | 0.0217, 0.0237, 0.0163, 0.0199; 4 of 4 | within 10 % (relative) in all 4 | yes |
| C3b | turnover relative to 1/N: min, min-c, g-min-c, ew-min, mv-c, bs-c (24) | Table 5 panel A | convention A: 19 of 24; misses: mv-c and bs-c on MKT/SMB/HML and FF-4-factor, bs-c on FF-1-factor (A trades 1.3 to 12.5 times 1/N there, the source 3.7 to 17.3). Convention B: 24 of 24 | within 25 % (relative) in at least 20 of 24 | no (B: yes) |
| C3c | turnover relative to 1/N: mv, bs, mv-min (12) | Table 5 panel A | 11 of 12; miss: mv on Industry, 18,577 (source 606,594) | within a factor of 10 in at least 10 of 12 | yes |
| C3d | every optimising arm trades more than 1/N (9 arms, 36 cells) | section 3.3 | 35 of 36; g-min-c on MKT/SMB/HML trades 0.9996 times 1/N (source 1.09) | holds in all 36 | no |
| **C4** | **$K_{max}$, Sharpe; CEQ (paper arms, four datasets)** | **1; 1 (Tables 3-4)** | **convention A: 2; 1 (mv-c and bs-c above 1/N on FF-1-factor and FF-4-factor, $p \le 0.003$). Convention B: 1; 1** | **holds when both at most 1; contradicted when either at least 2** | **contradicted (B: holds)** |
| C5 | critical windows $M^*$ (13 statements, table below) | Figure 1, section 4 | 13 of 13: A 320, 633, 1260; B 270, 534, 1061; C 947, 1888; D 1540; E 3239, 6470; F 1669, 3331 | exact values within 2 %; "more than X": X at most $M^*$, below 2X; "about X": within 20 %; all 13 | yes |
| C6a | Table 6 Sharpe ratios, 5-path mean (11 arms x 9 settings = 99 cells) | Table 6 | 97 of 99 under either convention; misses: ew-min at (25, 120) and (50, 120), 0.1062 and 0.1191 (source 0.0810, 0.0496) | abs. diff. at most 0.020 in at least 80 of 99 | yes |
| C6b | cells where an arm beats 1/N (5-path mean, mv (true) excluded) | mv, bs, mv-min at $N = 10$, $M = 6000$ only | convention A: mv, bs, mv-min, mv-c and bs-c at (10, 6000). Convention B: mv, bs, mv-min at (10, 6000) | identical set | no (B: yes) |
| C7a | $K_{max}$, V2024, out-of-sample 1973-07 to 2024-12 | prediction from C4 | convention A: 2; 1 (mv-c and bs-c above 1/N on FF-1-factor and FF-4-factor). Convention B: 1; 1 | at most 1 for both metrics | no (B: yes) |
| C7b | $K_{max}$, V2024, out-of-sample 2005-01 to 2024-12 | prediction from C4 | 1; 1 under either convention | at most 1 for both metrics | yes |
| C4+, C7+ | $K_{max}$ with lw-min and vt added | prediction | C4+: 2; 1 (lw-min and vt above 1/N on FF-1-factor and FF-4-factor); C7+ (a): 2; 1 (vt on FF-1-factor and FF-4-factor); C7+ (b): 1; 1 | same rule, reported | reported |

Every number, and C4, uses the common out-of-sample months (convention P1); the WP's in-sample panel for 1/N and vw
uses the same months (its 1/N mean 0.00595, variance 0.00193 and Sharpe 0.13531 are the 1973-07 to 2004-11 values).
mv in sample (Sharpe and CEQ) is reported without a target, under three windows: estimates and evaluation on all $T$
months (eq. 13), both on the 377 out-of-sample months, and estimates on all $T$ months with evaluation on the 377.
P-values are one-sided, $p = 1 - \Phi(\lvert z\rvert)$: every p-value in Tables 3-4 is at most 0.50,
and the working paper lists 0.50000 for 1/N against itself [INFERENCE from the tables].

### Verdict

**Not reproduced** under the plan's rules, because C4 is contradicted on the paper sample; one rule carries the
contradiction. The mv-c convention rule, fixed before the run, found neither convention within 0.005 of both
working-paper in-sample values (A: 0.1659 and 0.2739 on the 377 months, 0.1524 and 0.2501 on all $T$; B: 0.1626 and
0.2218, 0.1496 and 0.2256; targets 0.15995 and 0.27391) and fell to its default, A, the long-only tangency portfolio.
Under A, mv-c and bs-c beat 1/N beyond noise on FF-1-factor (Sharpe ratio 0.2085 and 0.2083 against 0.1622,
JK-Memmel $p = 0.003$, HAC $p \le 0.005$, 90 % bootstrap intervals of the difference 0.017 to 0.080 for mv-c and
0.018 to 0.080 for bs-c) and on FF-4-factor (0.3497 and 0.3476 against 0.1755, $p = 0.002$, intervals 0.096 to
0.259 for mv-c and 0.094 to 0.256 for bs-c), so $K_{max} = 2$.

The source's out-of-sample tables follow convention B, the working paper's constraint "that prohibits short sales
and/or borrowing" ($x \ge 0$, $\mathbf{1}^\top x \le 1$, $\gamma = 1$): with B, mv-c and bs-c land within 0.008 of
Table 3 in all 8 cells, within 25 % of Table 5's relative turnover in all 8, and in the source's significance class in 7
of 8. With B, C1c, C3b, C4 (1; 1), C6b and C7a match, and the verdict reads **partly reproduced**, with C1d (the
mean-based arms on FF-4-factor) and C3d (one near tie) missing. The working paper's in-sample panel follows A
(MKT/SMB/HML 0.27388 against 0.27391), so the source used both constraint forms for one rule, and a reader who
rebuilds mv-c from the article's text (problem 2 with $x \ge 0$) gets A. B stands as a sensitivity because it was
identified from the targets after the run.

Beyond the paper's rules, both extensions beat 1/N on the same two datasets under either convention: lw-min
(FF-1-factor 0.2724, $p < 0.001$; FF-4-factor 0.3480, $p = 0.002$) and vt (0.1737, $p = 0.007$; 0.2059,
$p < 0.001$), with HAC p-values at most 0.011 and bootstrap intervals above zero, so C4+ gives 2. On Industry and
MKT/SMB/HML no rule beats 1/N beyond noise. For CEQ, $K_{max} = 1$ on the paper sample under either convention (mv-c
and bs-c on FF-1-factor). The three tests (JK-Memmel, HAC, block bootstrap) disagree only on five borderline cells,
with p-values from 0.027 to 0.073; every win counted above passes all three.

Verified BASE by the plan's rule (C7a, HAC p-values on the Sharpe ratio against min-c and lw-min): **1**. lw-min beats
1/N on FF-1-factor (0.240 against 0.151, HAC $p = 0.001$) and on no other dataset; 1/N beats both on MKT/SMB/HML (HAC
$p = 0.031$ and 0.037); the gate stays off.

### Reproduced values (V2005, out-of-sample months 1973-07 to 2004-11)

Sharpe ratio per month, convention A unless named; in parentheses the one-sided JK-Memmel and HAC p-values against
1/N. FF-3-factor carries no target. The last row gives mv in sample under the three windows of Protocol step 5.

| Arm | Industry | MKT/SMB/HML | FF-1-factor | FF-3-factor | FF-4-factor |
| --- | --- | --- | --- | --- | --- |
| 1/N | 0.1353 | 0.2321 | 0.1622 | 0.1677 | 0.1755 |
| mv | 0.0589 (0.151; 0.101) | 0.1990 (0.265; 0.277) | 0.0107 (0.015; 0.016) | 0.1594 (0.454; 0.449) | 0.0938 (0.130; 0.083) |
| bs | 0.0606 (0.156; 0.104) | 0.2401 (0.423; 0.430) | 0.0225 (0.022; 0.025) | 0.1646 (0.482; 0.480) | 0.0892 (0.118; 0.071) |
| min | 0.1541 (0.310; 0.304) | 0.2473 (0.326; 0.347) | 0.2753 (0.008; 0.016) | 0.0537 (0.048; 0.081) | 0.0460 (0.027; 0.058) |
| vw | 0.1133 (0.009; 0.015) | 0.1133 (0.001; 0.003) | 0.1133 (0.011; 0.020) | 0.1133 (0.009; 0.016) | 0.1133 (0.003; 0.007) |
| mv-c | 0.0869 (0.056; 0.050) | 0.2256 (0.444; 0.447) | 0.2085 (0.003; 0.005) | 0.2543 (0.047; 0.066) | 0.3497 (0.002; <0.001) |
| bs-c | 0.0920 (0.073; 0.054) | 0.2458 (0.366; 0.375) | 0.2083 (0.003; 0.004) | 0.2525 (0.051; 0.071) | 0.3476 (0.002; <0.001) |
| min-c | 0.1425 (0.406; 0.406) | 0.2473 (0.326; 0.347) | 0.1534 (0.326; 0.320) | 0.2538 (0.045; 0.068) | 0.3593 (<0.001; <0.001) |
| g-min-c | 0.1451 (0.313; 0.311) | 0.2451 (0.348; 0.367) | 0.1597 (0.409; 0.407) | 0.2601 (0.003; 0.007) | 0.3027 (<0.001; <0.001) |
| mv-min | 0.0618 (0.160; 0.106) | 0.2381 (0.442; 0.448) | 0.0472 (0.047; 0.051) | 0.1670 (0.496; 0.495) | 0.0862 (0.110; 0.063) |
| ew-min | 0.1567 (0.216; 0.206) | 0.2511 (0.247; 0.277) | 0.2588 (0.003; 0.009) | 0.0570 (0.051; 0.085) | 0.0498 (0.029; 0.061) |
| lw-min | 0.1486 (0.345; 0.338) | 0.2515 (0.259; 0.287) | 0.2724 (<0.001; 0.003) | 0.2269 (0.138; 0.153) | 0.3480 (0.002; 0.001) |
| vt | 0.1435 (0.056; 0.073) | 0.2157 (0.281; 0.297) | 0.1737 (0.007; 0.011) | 0.1883 (0.004; 0.018) | 0.2059 (<0.001; 0.002) |
| mv-c, convention B | 0.0653 (0.025; 0.036) | 0.1052 (0.009; 0.018) | 0.1984 (0.022; 0.027) | 0.1869 (0.242; 0.232) | 0.2036 (0.262; 0.259) |
| bs-c, convention B | 0.0820 (0.058; 0.066) | 0.1434 (0.045; 0.067) | 0.1973 (0.023; 0.029) | 0.1994 (0.164; 0.176) | 0.2109 (0.215; 0.210) |
| mv in sample (all $T$; 377 months; $T$ then 377) | 0.2051; 0.2161; 0.2031 | 0.2501; 0.2739; 0.2726 | 0.4755; 0.5252; 0.4977 | 0.4792; 0.5289; 0.4967 | 0.5200; 0.5613; 0.5358 |

![Table 3 against the reproduction, Sharpe ratio per arm and dataset](results/fig_sharpe.png)

CEQ per month ($\gamma = 1$), delta-method p-value against 1/N in parentheses ($\gamma = 2, 3, 5, 10$ and the
return-loss at 50 basis points are in `results/metrics.json` and `results/table5_turnover.csv`):

| Arm | Industry | MKT/SMB/HML | FF-1-factor | FF-3-factor | FF-4-factor |
| --- | --- | --- | --- | --- | --- |
| 1/N | 0.00498 | 0.00411 | 0.00728 | 0.00707 | 0.00718 |
| mv | -4.9139 (<0.001) | 0.00396 (0.442) | -1.0315 (<0.001) | 0.0127 (0.261) | -0.0477 (0.007) |
| bs | -2.0721 (<0.001) | 0.00400 (0.439) | -0.2465 (<0.001) | 0.0128 (0.202) | -0.0281 (0.027) |
| min | 0.00513 (0.463) | 0.00385 (0.327) | 0.00988 (0.124) | 0.00021 (0.003) | 0.00018 (0.002) |
| vw | 0.00421 (0.040) | 0.00421 (0.479) | 0.00421 (0.003) | 0.00421 (0.005) | 0.00421 (0.003) |
| mv-c | 0.00315 (0.109) | 0.00390 (0.398) | 0.00934 (0.009) | 0.00512 (0.188) | 0.00666 (0.410) |
| bs-c | 0.00321 (0.095) | 0.00403 (0.453) | 0.00931 (0.009) | 0.00511 (0.187) | 0.00665 (0.409) |
| min-c | 0.00465 (0.397) | 0.00385 (0.327) | 0.00599 (0.108) | 0.00395 (0.081) | 0.00509 (0.170) |
| g-min-c | 0.00480 (0.415) | 0.00379 (0.287) | 0.00659 (0.138) | 0.00609 (0.282) | 0.00677 (0.398) |
| mv-min | -1.5886 (<0.001) | 0.00402 (0.450) | -0.0516 (0.001) | 0.0129 (0.190) | -0.0271 (0.027) |
| ew-min | 0.00517 (0.434) | 0.00389 (0.322) | 0.00925 (0.129) | 0.00022 (0.003) | 0.00020 (0.002) |
| lw-min | 0.00482 (0.453) | 0.00388 (0.328) | 0.00948 (0.104) | 0.00132 (0.009) | 0.00243 (0.020) |
| vt | 0.00513 (0.270) | 0.00339 (0.072) | 0.00761 (0.113) | 0.00660 (0.228) | 0.00679 (0.281) |
| mv-c, convention B | 0.00213 (0.087) | 0.00303 (0.243) | 0.00907 (0.029) | 0.00749 (0.373) | 0.00773 (0.390) |
| bs-c, convention B | 0.00308 (0.154) | 0.00361 (0.345) | 0.00886 (0.042) | 0.00738 (0.417) | 0.00765 (0.406) |

Turnover: 1/N's absolute monthly turnover, then each arm's relative to 1/N's:

| Arm | Industry | MKT/SMB/HML | FF-1-factor | FF-3-factor | FF-4-factor |
| --- | --- | --- | --- | --- | --- |
| 1/N (absolute) | 0.0217 | 0.0237 | 0.0163 | 0.0186 | 0.0199 |
| mv | 18577.06 | 2.58 | 10999.29 | 586.76 | 1009.87 |
| bs | 59654.67 | 1.57 | 6128.91 | 529.22 | 787.61 |
| min | 20.97 | 1.02 | 45.08 | 6.84 | 6.52 |
| vw | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| mv-c | 7.60 | 1.48 | 13.76 | 4.34 | 3.41 |
| bs-c | 6.59 | 1.30 | 12.49 | 4.48 | 3.53 |
| min-c | 2.48 | 1.02 | 4.11 | 1.62 | 1.69 |
| g-min-c | 1.47 | 1.00 | 1.92 | 1.54 | 1.68 |
| mv-min | 15744.24 | 1.68 | 6631.58 | 500.62 | 730.05 |
| ew-min | 15.23 | 1.02 | 33.80 | 6.82 | 6.50 |
| lw-min | 5.92 | 0.99 | 17.24 | 4.93 | 4.70 |
| vt | 1.06 | 0.96 | 1.02 | 1.25 | 1.25 |
| mv-c, convention B | 7.13 | 3.60 | 18.38 | 17.13 | 13.89 |
| bs-c, convention B | 6.91 | 3.55 | 17.09 | 13.02 | 11.85 |

Logged windows: the normalisation $\lvert\mathbf{1}^\top x\rvert$ fell below 1 % of its median in 1 window on Industry
and 11 on FF-1-factor (mv, bs and mv-min alike); no window had every $\hat\mu_i \le 0$ (no min-c fallback) and none
had $\hat\psi_a^2 \le 0$. C5 beyond the 13 statements, $M^*$ for $N = 10, 20, \dots, 100$ and the two partial cases
per panel are in `results/metrics.json` (panel E: $M^* = 1301$ at $N = 10$ to 12,932 at $N = 100$).

### Extension after publication (C7, V2024)

Sharpe ratio per month and JK-Memmel p-value against 1/N, (a) out-of-sample 1973-07 to 2024-12 (618 months) /
(b) 2005-01 to 2024-12 (240 months):

| Arm | Industry | MKT/SMB/HML | FF-1-factor | FF-4-factor |
| --- | --- | --- | --- | --- |
| 1/N | 0.155 / 0.181 | 0.172 / 0.096 | 0.151 / 0.133 | 0.159 / 0.133 |
| mv | -0.043 (<0.001) / -0.032 (0.015) | 0.079 (0.052) / 0.124 (0.383) | -0.036 (<0.001) / 0.174 (0.310) | 0.116 (0.218) / 0.018 (0.083) |
| bs | -0.041 (<0.001) / -0.027 (0.015) | 0.089 (0.074) / 0.138 (0.324) | -0.035 (<0.001) / 0.201 (0.187) | 0.116 (0.217) / 0.016 (0.082) |
| min | 0.162 (0.415) / 0.163 (0.367) | 0.122 (0.015) / -0.028 (<0.001) | 0.241 (0.005) / 0.223 (0.046) | -0.005 (0.001) / -0.043 (0.026) |
| vw | 0.141 (0.026) / 0.179 (0.431) | 0.141 (0.132) / 0.179 (0.018) | 0.141 (0.257) / 0.179 (0.033) | 0.141 (0.150) / 0.179 (0.038) |
| mv-c | 0.129 (0.141) / 0.187 (0.433) | 0.187 (0.324) / 0.167 (0.066) | 0.186 (0.006) / 0.157 (0.163) | 0.262 (0.004) / 0.167 (0.238) |
| bs-c | 0.132 (0.170) / 0.187 (0.434) | 0.178 (0.421) / 0.138 (0.181) | 0.191 (0.002) / 0.156 (0.176) | 0.260 (0.005) / 0.167 (0.233) |
| min-c | 0.167 (0.289) / 0.200 (0.288) | 0.126 (0.020) / -0.021 (<0.001) | 0.161 (0.260) / 0.167 (0.079) | 0.220 (0.056) / 0.022 (0.022) |
| g-min-c | 0.169 (0.166) / 0.200 (0.179) | 0.149 (0.116) / 0.032 (<0.001) | 0.158 (0.202) / 0.150 (0.081) | 0.237 (<0.001) / 0.134 (0.477) |
| mv-min | -0.040 (<0.001) / -0.023 (0.015) | 0.090 (0.076) / 0.140 (0.318) | -0.033 (<0.001) / 0.211 (0.137) | 0.115 (0.213) / 0.013 (0.077) |
| ew-min | 0.170 (0.266) / 0.178 (0.469) | 0.135 (0.023) / -0.003 (<0.001) | 0.228 (0.002) / 0.209 (0.027) | -0.002 (0.001) / -0.041 (0.026) |
| lw-min | 0.171 (0.281) / 0.188 (0.441) | 0.133 (0.024) / -0.006 (<0.001) | 0.240 (<0.001) / 0.209 (0.032) | 0.230 (0.057) / 0.026 (0.062) |
| vt | 0.162 (0.074) / 0.187 (0.264) | 0.133 (0.013) / 0.028 (<0.001) | 0.160 (0.002) / 0.139 (0.008) | 0.169 (0.041) / 0.116 (0.009) |
| mv-c, convention B | 0.105 (0.043) / 0.172 (0.422) | 0.139 (0.189) / 0.179 (0.048) | 0.177 (0.049) / 0.134 (0.485) | 0.171 (0.327) / 0.124 (0.392) |
| bs-c, convention B | 0.120 (0.101) / 0.182 (0.494) | 0.158 (0.342) / 0.175 (0.049) | 0.182 (0.021) / 0.146 (0.310) | 0.177 (0.265) / 0.130 (0.473) |

$K_{max}$ (Sharpe; CEQ): (a) 2; 1 under A, the same with HAC p-values, 1; 1 under B, 2; 1 with lw-min and vt (vt on
FF-1-factor and FF-4-factor); (b) 1; 1 in every variant (min, ew-min, lw-min and vt each win on FF-1-factor only). On
2005-2024 1/N holds its ground against every optimiser, while the market (vw) beats it on MKT/SMB/HML, FF-1-factor and
FF-4-factor ($p$ from 0.018 to 0.038). Live CIZ files (202610 release, 1973-07 to 2026-10): 2; 2 under A (mv-c also
wins on CEQ twice), 1; 0 under B.

### Ablations

**0, noise.** HAC p-values give the same $K_{max}$ as JK-Memmel (2; 1 on the paper sample); the three tests split only
on the five borderline cells named in the verdict. The tests' size checks on simulated i.i.d. normal data pass
(Tests). The gaps that decide C4 and C4+ are beyond noise by every test.

**1, estimation error in the means.** Proposition 1 calibrated per dataset ($S_*$ = mv in sample on all $T$, $S_{ew}$ =
1/N on all $T$), and mv minus 1/N in Sharpe ratio by window (JK-Memmel p):

| Dataset | $S_*$ | $S_{ew}$ | $M^*$ | $M^*$, means only | $M = 60$ | 120 | 240 | 360 | expanding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Industry | 0.205 | 0.125 | 471 | 414 | -0.047 (0.241) | -0.076 (0.151) | -0.040 (0.304) | -0.174 (0.046) | -0.159 (0.018) |
| MKT/SMB/HML | 0.250 | 0.207 | 179 | 151 | -0.078 (0.118) | -0.033 (0.265) | -0.006 (0.462) | -0.068 (0.237) | +0.001 (0.491) |
| FF-1-factor | 0.475 | 0.143 | 190 | 102 | -0.169 (0.006) | -0.152 (0.015) | +0.357 (<0.001) | +0.316 (0.006) | -0.109 (0.068) |
| FF-4-factor | 0.520 | 0.156 | 197 | 98 | +0.050 (0.235) | -0.082 (0.130) | +0.009 (0.457) | -0.114 (0.191) | -0.139 (0.030) |

Every $M^*$ exceeds the paper's 120 months, and mv trails 1/N at $M = 120$ on all four datasets, as predicted. Past
$M^*$, FF-1-factor flips to a large win (+0.357 at 240 months, +0.316 at 360); MKT/SMB/HML reaches a tie; FF-4-factor
stays level or behind; Industry ($M^* = 471$) stays behind at every window. mv's CEQ falls below 1/N's at $M = 120$ on
Industry, FF-1-factor and FF-4-factor and ties on MKT/SMB/HML. Each window evaluates different months (from
1968-07 at $M = 60$ to 1993-07 at $M = 360$), and the in-sample $S_*$ overstates the true one, so these $M^*$ are lower
bounds. The mechanism shows cleanly on one dataset (FF-1-factor) and in the $M = 120$ losses; the window sweep alone
does not separate it from period effects on the other three.

**2, estimation error in the covariances.** Information ladder; Sharpe ratio, monthly volatility and JK-Memmel p
against 1/N:

| Rung | Industry | MKT/SMB/HML | FF-1-factor | FF-4-factor |
| --- | --- | --- | --- | --- |
| 1/N (none) | 0.135, 4.40 % | 0.232, 1.84 % | 0.162, 5.38 % | 0.176, 4.73 % |
| vt (variances) | 0.144, 4.19 %; 0.056 | 0.216, 1.63 %; 0.281 | 0.174, 5.14 %; 0.007 | 0.206, 3.62 %; <0.001 |
| lw-min (shrunk covariance) | 0.149, 3.71 %; 0.345 | 0.251, 1.59 %; 0.259 | 0.272, 3.74 %; <0.001 | 0.348, 0.70 %; 0.002 |
| min-c (constrained) | 0.143, 3.76 %; 0.406 | 0.247, 1.61 %; 0.326 | 0.153, 4.59 %; 0.326 | 0.359, 1.45 %; <0.001 |
| min (sample covariance) | 0.154, 3.80 %; 0.310 | 0.247, 1.61 %; 0.326 | 0.275, 3.86 %; 0.008 | 0.046, 0.41 %; 0.027 |
| min, evaluation-month covariance (look-ahead) | 0.137, 3.60 %; 0.475 | 0.269, 1.59 %; 0.097 | 0.291, 3.36 %; 0.002 | -0.022, 0.37 %; 0.002 |

Every covariance rung has lower volatility than 1/N and vt, and the look-ahead rung the lowest everywhere. The Sharpe
ratio follows only on the FF datasets: on FF-1-factor it rises with lw-min (0.272) and min (0.275) while min-c stays
level with 1/N (0.153); on FF-4-factor it peaks with min-c (0.359) and lw-min (0.348) and collapses with the sample
covariance (0.046). On Industry and MKT/SMB/HML every rung ties 1/N. "lw-min and min-c above min" holds on FF-4-factor
and is a tie elsewhere. The look-ahead rung has a negative Sharpe ratio on FF-4-factor: correlation information buys
variance, and the Sharpe ratio gains only where the low-variance portfolio also earns a positive mean.

**3, research design.** mv, bs and mv-min as total portfolios with the T-bill as complement, scaled to 1/N's in-window
expected return (Sharpe ratio, JK-Memmel p against 1/N):

| Dataset | 1/N | mv normalised | mv target | bs target | mv-min target | T-bill months | near-zero $\mathbf{1}^\top x$ windows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Industry | 0.135 | 0.059 | 0.031 (0.047) | 0.058 (0.083) | 0.068 (0.101) | 40 | 1 |
| MKT/SMB/HML | 0.232 | 0.199 | 0.226 (0.452) | 0.260 (0.250) | 0.259 (0.255) | 0 | 0 |
| FF-1-factor | 0.162 | 0.011 | 0.287 (0.034) | 0.234 (0.143) | 0.284 (0.031) | 2 | 11 |
| FF-4-factor | 0.176 | 0.094 | 0.380 (0.001) | 0.355 (0.004) | 0.360 (0.003) | 0 | 0 |

The target-return versions close the whole gap on MKT/SMB/HML, FF-1-factor and FF-4-factor and pass 1/N beyond noise
on FF-4-factor (all three) and FF-1-factor (mv and mv-min); on Industry they stay behind. Their CEQ stays below 1/N's
on every dataset (Industry 0.0004 to 0.0012 against 0.0050; FF-4-factor 0.0046 to 0.0064 against 0.0072), so the
design reading holds for the Sharpe ratio on the FF datasets and leaves the CEQ ranking to estimation error.

**4, diversified assets with low idiosyncratic risk.** The market model with every asset's idiosyncratic volatility
fixed at 20 % or 75 % a year (5-path means, the shocks shared between the two levels):

| $N$, idiosyncratic volatility, $M$ | 1/N | min-c | min | ew-min | g-min-c | mv-c | mv | mv (true) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10, 20 %, 120 | 0.134 | 0.125 | 0.113 | 0.126 | 0.125 | 0.109 | 0.001 | 0.145 |
| 10, 20 %, 360 | 0.134 | 0.125 | 0.115 | 0.119 | 0.124 | 0.118 | 0.007 | 0.144 |
| 10, 75 %, 120 | 0.081 | 0.140 | 0.137 | 0.136 | 0.116 | 0.072 | -0.001 | 0.145 |
| 10, 75 %, 360 | 0.081 | 0.141 | 0.139 | 0.139 | 0.116 | 0.098 | 0.021 | 0.144 |
| 25, 20 %, 120 | 0.140 | 0.117 | 0.082 | 0.117 | 0.131 | 0.116 | 0.002 | 0.145 |
| 25, 20 %, 360 | 0.139 | 0.117 | 0.089 | 0.101 | 0.131 | 0.124 | -0.001 | 0.144 |
| 25, 75 %, 120 | 0.106 | 0.133 | 0.122 | 0.126 | 0.124 | 0.076 | 0.000 | 0.145 |
| 25, 75 %, 360 | 0.105 | 0.138 | 0.132 | 0.133 | 0.128 | 0.091 | 0.001 | 0.144 |

At 20 % 1/N leads every estimating rule; at 75 % the minimum-variance rules (min, min-c, ew-min) pass it by 0.016 to
0.060 in Sharpe ratio at both sizes and both windows, while mv stays near zero. The optimisers gain on 1/N as
idiosyncratic risk rises, as the source's footnote 23 reports. On 48 industries plus Mkt-RF (V2024, out of sample
1979-07 to 2024-12, 546 months) only vt beats 1/N (0.169 against 0.159, $p = 0.025$); g-min-c (0.183, $p = 0.068$)
and min-c (0.174, $p = 0.29$) lead without significance, and mv, bs and mv-min fall below 1/N beyond noise.

**5, data vintage.**

| Vintage | 1/N Sharpe (Industry, MKT/SMB/HML, FF-1, FF-4) | mv-c (A) Sharpe | $K_{max}$ Sharpe; CEQ | with lw-min, vt | lowest rank correlation with V2005 |
| --- | --- | --- | --- | --- | --- |
| V2005 | 0.1353, 0.2321, 0.1622, 0.1755 | 0.0869, 0.2256, 0.2085, 0.3497 | 2; 1 | 2; 1 | 1.000 |
| V2005-alt industries | 0.1333, 0.2321, 0.1622, 0.1755 | 0.0902, 0.2256, 0.2085, 0.3497 | 2; 1 | 2; 1 | 0.962 |
| V2005, size/book-to-market to 2004-12 | 0.1370, 0.2333, 0.1637, 0.1769 | 0.0881, 0.2267, 0.2099, 0.3505 | 2; 1 | 2; 1 | 0.999 |
| V2024 | 0.1361, 0.2342, 0.1618, 0.1750 | 0.0964, 0.2345, 0.2042, 0.3610 | 2; 1 | 3; 1 | 0.962 |
| live CIZ (202610) | 0.1354, 0.2347, 0.1613, 0.1745 | 0.0942, 0.2381, 0.2023, 0.3621 | 2; 1 | 3; 1 | 0.971 |

$K_{max}$ and the ranking of the 13 arms survive every vintage (rank correlation at least 0.962); on the 2024 and
live data vt beats 1/N on three of four datasets. 1/N moves by at most 0.004 across vintages, so its MKT/SMB/HML gap
to Table 3 (0.2321 against 0.2240) persists on every vintage. The FF-4-factor mean-based arms move most: mv gives
0.094 on V2005, 0.148 on V2024 and 0.086 on the live files (Table 3: 0.1841; the three FF-4-factor cells fall within
the C1d tolerance on V2024), so the C1d misses track the vintage of the FF-4-factor inputs, the dataset on which the
working paper and the article also disagree.

**6, one period.** C7 above: on 2005-2024 1/N meets $K_{max} = 1$, and on 1973-2024 mv-c, bs-c (A) and vt beat it on
two datasets.

### Simulated market model (C6)

Sharpe ratio per month, mean over 5 paths of 24,000 months (convention A unless named; the largest Monte Carlo
standard error of a cell is 0.0084):

| Arm | 10, 120 | 10, 360 | 10, 6000 | 25, 120 | 25, 360 | 25, 6000 | 50, 120 | 50, 360 | 50, 6000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1/N | 0.1347 | 0.1341 | 0.1325 | 0.1395 | 0.1389 | 0.1374 | 0.1426 | 0.1419 | 0.1397 |
| mv (true) | 0.1446 | 0.1440 | 0.1419 | 0.1446 | 0.1440 | 0.1419 | 0.1446 | 0.1440 | 0.1419 |
| mv | -0.0008 | 0.0130 | 0.1358 | 0.0030 | -0.0030 | 0.1288 | 0.0033 | 0.0037 | 0.1219 |
| bs | -0.0019 | 0.0162 | 0.1364 | 0.0030 | -0.0027 | 0.1296 | 0.0036 | 0.0042 | 0.1235 |
| min | 0.1048 | 0.1065 | 0.1072 | 0.0709 | 0.0779 | 0.0780 | 0.0549 | 0.0644 | 0.0677 |
| mv-c | 0.1114 | 0.1206 | 0.1383 | 0.1152 | 0.1213 | 0.1364 | 0.1183 | 0.1242 | 0.1362 |
| bs-c | 0.1132 | 0.1243 | 0.1384 | 0.1146 | 0.1203 | 0.1365 | 0.1176 | 0.1237 | 0.1356 |
| min-c | 0.1207 | 0.1214 | 0.1205 | 0.1166 | 0.1179 | 0.1160 | 0.1259 | 0.1258 | 0.1243 |
| g-min-c | 0.1279 | 0.1282 | 0.1268 | 0.1307 | 0.1310 | 0.1292 | 0.1362 | 0.1369 | 0.1352 |
| mv-min | -0.0027 | 0.0189 | 0.1363 | 0.0032 | -0.0022 | 0.1294 | 0.0039 | 0.0054 | 0.1233 |
| ew-min | 0.1183 | 0.1113 | 0.1075 | 0.1062 | 0.0895 | 0.0787 | 0.1191 | 0.0841 | 0.0687 |
| mv-c, convention B | 0.0999 | 0.1103 | 0.1237 | 0.0991 | 0.1107 | 0.1315 | 0.0979 | 0.1104 | 0.1321 |
| bs-c, convention B | 0.1071 | 0.1175 | 0.1261 | 0.1092 | 0.1186 | 0.1328 | 0.1124 | 0.1197 | 0.1341 |

Largest gap to Table 6 per arm: 1/N 0.007, mv (true) 0.006, mv 0.009, bs 0.010, min 0.018, mv-c 0.014 (B 0.013),
bs-c 0.009 (B 0.006), min-c 0.013, g-min-c 0.006, mv-min 0.019, ew-min 0.070. The paths' factor Sharpe ratio averages
0.142 to 0.145 against the population 0.144, while the source's single draw gives 0.1477, which explains most of the
uniform shortfall of 1/N and mv (true) [INFERENCE]. At (10, 6000) mv-c and bs-c under A edge past 1/N (0.1383 and
0.1384 against 0.1325), which breaks C6b; under B they stay below (0.1237, 0.1261), as in Table 6.

### Source values: four public datasets (RFS Tables 3-5)

Sharpe ratio per month, one-sided p-value against 1/N in parentheses (Table 3):

| Arm | Industry | MKT/SMB/HML | FF-1-factor | FF-4-factor |
|---|---|---|---|---|
| 1/N | 0.1353 | 0.2240 | 0.1623 | 0.1753 |
| mv in sample | 0.2124 | 0.2851 | 0.5098 | 0.5364 |
| mv | 0.0679 (0.17) | 0.2186 (0.46) | 0.0128 (0.02) | 0.1841 (0.45) |
| bs | 0.0719 (0.19) | 0.2536 (0.25) | 0.0138 (0.02) | 0.1791 (0.48) |
| min | 0.1554 (0.30) | 0.2493 (0.23) | 0.2778 (0.01) | -0.0183 (0.01) |
| vw | 0.1138 (0.01) | 0.1138 (0.00) | 0.1138 (0.01) | 0.1138 (0.00) |
| mv-c | 0.0678 (0.03) | 0.1084 (0.02) | 0.1977 (0.02) | 0.2024 (0.27) |
| bs-c | 0.0819 (0.06) | 0.1514 (0.09) | 0.1955 (0.03) | 0.2062 (0.25) |
| min-c | 0.1425 (0.41) | 0.2493 (0.23) | 0.1546 (0.35) | 0.3580 (0.00) |
| g-min-c | 0.1451 (0.31) | 0.2467 (0.25) | 0.1615 (0.47) | 0.3028 (0.00) |
| mv-min | 0.0772 (0.21) | 0.2546 (0.22) | -0.0079 (0.01) | 0.1757 (0.50) |
| ew-min | 0.1576 (0.21) | 0.2503 (0.17) | 0.2608 (0.00) | -0.0161 (0.01) |
| dm (fixed reference) | 0.0581 (0.14) | 0.0016 (0.00) | 0.0004 (0.01) | 0.2355 (0.17) |
| mp (fixed reference) | 0.0533 (0.04) | -0.0002 (0.00) | 0.1238 (0.08) | 0.1230 (0.03) |

CEQ per month, $\gamma = 1$, one-sided p-value against 1/N in parentheses (Table 4):

| Arm | Industry | MKT/SMB/HML | FF-1-factor | FF-4-factor |
|---|---|---|---|---|
| 1/N | 0.0050 | 0.0039 | 0.0073 | 0.0072 |
| mv in sample | 0.0106 | 0.0047 | 0.0300 | 0.0304 |
| mv | -0.7816 (0.00) | 0.0045 (0.31) | -2.7142 (0.00) | -0.0829 (0.01) |
| bs | -0.3157 (0.00) | 0.0043 (0.32) | -0.6504 (0.00) | -0.0362 (0.06) |
| min | 0.0052 (0.45) | 0.0039 (0.45) | 0.0100 (0.12) | -0.0002 (0.00) |
| vw | 0.0042 (0.04) | 0.0042 (0.44) | 0.0042 (0.00) | 0.0042 (0.00) |
| mv-c | 0.0023 (0.10) | 0.0030 (0.28) | 0.0090 (0.03) | 0.0075 (0.42) |
| bs-c | 0.0031 (0.15) | 0.0038 (0.46) | 0.0088 (0.05) | 0.0074 (0.44) |
| min-c | 0.0047 (0.40) | 0.0039 (0.45) | 0.0060 (0.12) | 0.0051 (0.17) |
| g-min-c | 0.0048 (0.41) | 0.0038 (0.40) | 0.0067 (0.17) | 0.0070 (0.45) |
| mv-min | -0.2337 (0.00) | 0.0044 (0.28) | -0.0875 (0.00) | -0.0318 (0.07) |
| ew-min | 0.0052 (0.42) | 0.0039 (0.43) | 0.0093 (0.12) | -0.0002 (0.00) |
| dm (fixed reference) | -0.0319 (0.01) | -0.0084 (0.04) | -0.0296 (0.00) | 0.0110 (0.11) |
| mp (fixed reference) | 0.0014 (0.05) | -0.0026 (0.04) | 0.0054 (0.09) | 0.0053 (0.10) |

Turnover: 1/N's absolute monthly turnover, then each arm's turnover relative to 1/N's (Table 5 panel A; vw is 0
everywhere; panel B, the return-loss at 50 basis points, is reported without a target):

| Arm | Industry | MKT/SMB/HML | FF-1-factor | FF-4-factor |
|---|---|---|---|---|
| 1/N (absolute) | 0.0216 | 0.0237 | 0.0162 | 0.0198 |
| mv | 606594.36 | 2.83 | 10466.10 | 3553.03 |
| bs | 10621.23 | 1.85 | 11796.47 | 3417.81 |
| min | 21.65 | 1.11 | 45.47 | 6.83 |
| mv-c | 7.17 | 4.12 | 17.53 | 13.82 |
| bs-c | 7.22 | 3.65 | 17.32 | 13.07 |
| min-c | 2.58 | 1.11 | 3.93 | 1.76 |
| g-min-c | 1.52 | 1.09 | 1.78 | 1.70 |
| mv-min | 9927.09 | 2.61 | 4292.16 | 4857.19 |
| ew-min | 15.66 | 1.11 | 34.10 | 6.80 |

### Source values: Proposition 1 (C5)

Critical window $M^*$ in months for mean and covariance unknown (RFS section 4, text on Figure 1):

| Panel | $S_*$ | $S_{ew}$ | $N = 25$ | $N = 50$ | $N = 100$ |
|---|---|---|---|---|---|
| A | 0.40 | 0.20 | more than 200 | about 600 | more than 1200 |
| B | 0.40 | 0.10 | 270 | 530 | 1060 |
| C | 0.20 | 0.10 | about 1000 | about 2000 | |
| D | 0.20 | 0.05 | | over 1500 | |
| E | 0.15 | 0.12 | more than 3000 | more than 6000 | |
| F | 0.15 | 0.08 | more than 1600 | more than 3200 | |

While transcribing eqs. 25-27, panel A and panel B at $N = 25$ were evaluated by hand as a transcription check (320
and 270 months); the tolerances above follow the paper's wording. The independent plan review evaluated all 13: A 320,
633, 1260; B 270, 534, 1061; C 947, 1888; D 1540; E 3239, 6470; F 1669, 3331; every statement holds.

### Source values: simulated market model (C6, RFS Table 6)

Monthly Sharpe ratio; columns $(N, M)$:

| Arm | 10, 120 | 10, 360 | 10, 6000 | 25, 120 | 25, 360 | 25, 6000 | 50, 120 | 50, 360 | 50, 6000 |
|---|---|---|---|---|---|---|---|---|---|
| 1/N | 0.1356 | 0.1356 | 0.1356 | 0.1447 | 0.1447 | 0.1447 | 0.1466 | 0.1466 | 0.1466 |
| mv (true) | 0.1477 | 0.1477 | 0.1477 | 0.1477 | 0.1477 | 0.1477 | 0.1477 | 0.1477 | 0.1477 |
| mv | -0.0019 | 0.0077 | 0.1416 | 0.0027 | 0.0059 | 0.1353 | 0.0078 | -0.0030 | 0.1212 |
| bs | -0.0021 | 0.0087 | 0.1416 | 0.0031 | 0.0074 | 0.1363 | 0.0076 | -0.0035 | 0.1229 |
| min | 0.1113 | 0.1181 | 0.1208 | 0.0804 | 0.0911 | 0.0956 | 0.0491 | 0.0676 | 0.0696 |
| mv-c | 0.0970 | 0.1121 | 0.1276 | 0.1011 | 0.1150 | 0.1315 | 0.1111 | 0.1194 | 0.1355 |
| bs-c | 0.1039 | 0.1221 | 0.1317 | 0.1095 | 0.1222 | 0.1350 | 0.1162 | 0.1251 | 0.1381 |
| min-c | 0.1284 | 0.1324 | 0.1335 | 0.1181 | 0.1227 | 0.1248 | 0.1224 | 0.1277 | 0.1292 |
| g-min-c | 0.1289 | 0.1312 | 0.1320 | 0.1311 | 0.1336 | 0.1348 | 0.1364 | 0.1402 | 0.1415 |
| mv-min | -0.0029 | 0.0106 | 0.1414 | 0.0087 | 0.0172 | 0.1361 | 0.0016 | -0.0068 | 0.1229 |
| ew-min | 0.1116 | 0.1184 | 0.1211 | 0.0810 | 0.0918 | 0.0964 | 0.0496 | 0.0684 | 0.0706 |
| dm (fixed reference) | 0.0725 | 0.1475 | 0.1464 | 0.0133 | 0.1473 | 0.1457 | 0.0201 | 0.0380 | 0.1430 |
| mp (fixed reference) | 0.1171 | 0.1349 | 0.1354 | 0.1265 | 0.1442 | 0.1446 | 0.1312 | 0.1460 | 0.1465 |

## Reproduction

Status: run on 2026-12-17 (code in `src/naive_diversification/`, tests in `tests/`, outputs in `results/`).

### Data

All files come from the Kenneth R. French Data Library (front matter: URL, bytes, sha256, CRSP release of each).
Returns are percent per month (divide by 100); missing values are coded -99.99 or -999.

| Vintage | Files | Use |
|---|---|---|
| V2005 (paper vintage) | 10 industries from the 200412 CRSP release (`10_Industry_Portfolios_old.zip`, created 2005-02-11, Wayback capture of 2005-10-30); 25 size/book-to-market (200508); factors (200507, French's own archive); momentum (200509) | targets C1-C4 on 1963-07 to 2004-11 |
| V2005-alt | 10 industries from the 200505 release (revised industry definitions) | ablation 5 |
| V2024 (legacy FIZ archive, static) | 10 industries, 25 size/book-to-market, factors, momentum, 48 industries; data to 2024-12 | C7, ablations 4 and 5 |
| Live (CIZ, 202610 release) | 10 industries, 25 size/book-to-market, factors, momentum; data to 2026-10 | sensitivity row of C7 and ablation 5 |

Assembly and cleaning (in code, every drop logged with counts):
- Read the first block of each file: "Average Value Weighted Returns -- Monthly" for portfolio files, the monthly
  block for factors and momentum (the annual block follows a blank line). 2005 files are whitespace-separated text
  (`.txt` in the zip); 2024 and live files are comma-separated, with padded column names (strip them).
- The 25 portfolios are ordered size-major (small to big), book-to-market minor (low to high); drop columns 21-25 (the
  largest size quintile: `Big`/`ME5`, all five book-to-market groups).
- The momentum column is `UMD` in 2005 and `Mom` in 2024 and live.
- Excess returns: industry and size/book-to-market portfolios minus `RF` of the same month; Mkt-RF, SMB, HML and UMD
  as published (already in excess of RF, or zero-cost).
- Paper sample 1963-07 to 2004-11 for every dataset (RFS Table 2). Appendix A.5 ends the size/book-to-market data in
  2004-12: run as a sensitivity in ablation 5.
- Expected drops: none inside the windows; the 48-industry file misses `Hlth` until 1969-06 (72 cells), so ablation 4
  starts in 1969-07.
- Committed outputs are summary statistics only (no monthly return series, no weight paths), because the terms forbid
  redistribution "in any form".

`fetch.py` downloads the V2005, V2005-alt and V2024 files with retries and exponential backoff (the Wayback Machine
answered HTTP 429 twice during the screen), checks bytes and sha256, and refuses a mismatch. `fetch.py --live`
downloads the four live files into `data/live/`; the library replaces them every month, so on a hash mismatch it keeps
the new files, writes their hashes and the CRSP release named in their header to `results/live_vintage.json`, and the
run labels every live result with that release.

### Screen (2026-12-16, before any model)

A throwaway script in the system temp folder (deleted afterwards) downloaded the files, hashed them and described
them; it formed no portfolio and computed no strategy statistic.

- 14 zip files, 2,289,392 bytes in total; each opens and parses. Every series used covers 1963-07 to 2004-11 (497
  months) with no missing value; V2024 covers 1963-07 to 2024-12 (738 months); the live files reach 2026-10 (760
  months), header "created using the 202610 CRSP database".
- Licence, quoted from the library page: "Gene Fama and I provide the data on this site for our academic colleagues.
  Since it is available, we allow others to use it as academics would, to produce summary statistics, charts, and
  figures. We do not allow redistribution of the data in any form, including in software that is distributed. You may
  use the data if your use is consistent with these guidelines. Please be forewarned that this permission may be
  rescinded in the future." A scripted download into an ignored folder and published summary statistics fit these
  terms.
- The industry definitions changed in 2005. On 1963-07 to 2004-11, the 200412 release and the 200505 release differ
  by 0.53 percentage points (pp) per month on average (max 14.9 pp); Durbl correlates at 0.888 across them, the other
  nine at 0.973 or more. The 200412 release against the 2024 archive: 0.31 pp on average, Durbl correlation 0.905,
  the others 0.980 or more. The source's data end in 2004-11, so the 200412 release is the closest public vintage.
- Factors: French's 2005-07 archive and the Wayback 2005-09 copy agree to 0.01 pp. Against the 2024 archive, Mkt-RF
  moved by 0.10 pp per month on average (max 0.67), SMB by 0.12 (max 1.47), HML by 0.23 (max 3.61); RF is unchanged
  (max 0.02 pp). UMD (200509) against Mom (2024): 0.06 pp (max 1.75).
- The 20 size/book-to-market portfolios used: 200508 release against the 2024 archive, 0.35 pp per month on average
  (max 7.7), minimum correlation 0.986.
- Legacy against CIZ: the 2024 archive and the live files differ on the industries by 0.054 pp per month on average
  (max 2.46, minimum correlation 0.9989). Since January 2025 the library builds returns from CRSP's CIZ files, where
  "monthly returns are compounded daily returns with dividends reinvested on their ex-dates" (library page).
- RF on the paper sample: mean 0.478 pp per month (0.06 to 1.35). Monthly volatility: industries 4.12 to 6.71 pp,
  the 20 size/book-to-market portfolios 4.66 to 8.24 pp.
- Shape of the 33 monthly excess-return series of the paper sample (10 industries, 20 size/book-to-market portfolios,
  Mkt-RF, SMB, HML): Jarque-Bera rejects normality for all 33 ($p < 0.01$); excess kurtosis median 2.56 (1.04 to
  5.58); lag-1 autocorrelation median 0.114 (-0.022 to 0.248). The i.i.d.-normal assumption behind Proposition 1 and
  the JK-Memmel test fails here, hence the HAC and bootstrap rows.
- Conditioning of the 120-month sample covariance over the 378 rolling windows of the paper sample: Industry
  ($N = 11$) median condition number 4,325 (max 12,732), as Mkt-RF is close to a combination of the ten industries;
  FF-1-factor ($N = 21$) 1,670 (2,561); FF-4-factor ($N = 24$) 16,298 (29,270). Inverting these matrices produces the
  extreme mean-variance weights the source reports (WP Table 4: mv weight on Mkt-RF from -9,971 to 7,732).
- 48 industries (ablation 4): only `Hlth` has missing values, up to 1969-06 (72 cells).
- FRED (series TB3MS, for a 90-day T-bill sensitivity) timed out twice from the screening machine; the check moves to
  open checks.

### Protocol

1. **Datasets**: as in the problem table, V2005, paper sample 1963-07 to 2004-11 ($T = 497$).
2. **Timing**: for each out-of-sample month $s = M+1, \dots, T$ (months counted from 1), estimate on months $s-M$ to
   $s-1$, form the weights, earn $r_s = w^\top R_s$. That gives $T - M = 377$ returns, 1973-07 to 2004-11, for every
   arm (convention P1).
3. **Estimators**: as in Baselines. Solve linear systems by Cholesky factorisation; log the windows where
   $\lvert\mathbf{1}^\top x\rvert$ falls below 1 % of its median across windows (the normalisation explodes there) and
   keep them, as the source does.
4. **Metrics**: Sharpe ratio, CEQ ($\gamma = 1$; $\gamma \in \{2, 3, 5, 10\}$ reported), turnover, return-loss
   ($c = 0.005$, eqs. 16-17). Weights before rebalancing:
   $w_{j,s^+} = w_{j}(1 + rf_s + R_{j,s}) / \lvert\sum_i w_{i}(1 + rf_s + R_{i,s})\rvert$ (a zero-cost factor held as
   an asset earns RF on its collateral plus its return; the absolute value keeps the sign of the weight sum). Turnover
   sums the $T-M-1$ rebalancing trades between consecutive out-of-sample months and divides by $T - M$, as eq. 15
   writes; the initial purchase is excluded.
5. **Conventions**: P1 for every arm and every target; mv in sample per eq. 13 (estimates and evaluation on all $T$
   months, $\widehat{SR}^{IS} = \hat\mu^\top\hat w / \sqrt{\hat w^\top\hat\Sigma\hat w}$), reported without a target
   beside two variants (estimates and evaluation on the $T - M$ out-of-sample months; estimates on all $T$ months with
   evaluation on the $T - M$); mv-c convention by the rule in Baselines.
6. **Inference**, per (dataset, arm) against 1/N on the same months:
   - JK-Memmel (RFS footnote 16): $\hat z = (\hat\sigma_n\hat\mu_i - \hat\sigma_i\hat\mu_n)/\sqrt{\hat\vartheta}$,
     $\hat\vartheta = \frac{1}{T-M}\big(2\hat\sigma_i^2\hat\sigma_n^2 - 2\hat\sigma_i\hat\sigma_n\hat\sigma_{i,n} +
     \tfrac12\hat\mu_i^2\hat\sigma_n^2 + \tfrac12\hat\mu_n^2\hat\sigma_i^2 - \frac{\hat\mu_i\hat\mu_n}{\hat\sigma_i
     \hat\sigma_n}\hat\sigma_{i,n}^2\big)$, $p = 1 - \Phi(\lvert\hat z\rvert)$.
   - CEQ delta method (footnote 18): $f = (\hat\mu_i - \tfrac{\gamma}{2}\hat\sigma_i^2) - (\hat\mu_n -
     \tfrac{\gamma}{2}\hat\sigma_n^2)$, $\mathrm{Var}(f) = \frac{1}{T-M}\big[\hat\sigma_i^2 + \hat\sigma_n^2 -
     2\hat\sigma_{i,n} + \tfrac{\gamma^2}{4}(2\hat\sigma_i^4 + 2\hat\sigma_n^4 - 4\hat\sigma_{i,n}^2)\big]$,
     $p = 1 - \Phi(\lvert f\rvert/\sqrt{\mathrm{Var}(f)})$.
   - Robust: Ledoit-Wolf (2008) HAC test on the Sharpe difference (delta method on the first two moments of both
     return series, Bartlett kernel, bandwidth $\lfloor 4((T-M)/100)^{2/9}\rfloor$), the same construction for CEQ; and
     paired circular block bootstrap of the months (block length 12, 5,000 resamples, seed 20261216), percentile 90 %
     intervals for the Sharpe and CEQ differences.
7. **Key claim**: $K_k$ and $K_{max}$ from the JK-Memmel and delta-method p-values (C4); the same with HAC p-values,
   reported beside it.
8. **Extension (C7)**: V2024 on 1963-07 to 2024-12 ($T = 738$, 618 out-of-sample months from 1973-07); the
   post-publication slice uses the out-of-sample months 2005-01 to 2024-12 (240), each still estimated on its previous
   120 months; live files to 2026-10 ($T = 760$) as a sensitivity row.
9. **Proposition 1 (C5)**: $M^*$ by scanning $M = N+5, N+6, \dots$ until $kS_*^2 - S_{ew}^2 - h > 0$ first holds, for
   panels A-F and $N \in \{10, 20, \dots, 100\}$; the two partial cases (mean unknown: $M^* = N/(S_*^2 - S_{ew}^2)$;
   covariance unknown: $kS_*^2 > S_{ew}^2$) reported beside it.
10. **Simulated market model (C6, RFS section 5.1)**: the $N$ assets are the factor plus $N - 1$ assets
    $R_{a,t} = \beta R_{b,t} + \varepsilon_t$ ($\alpha = 0$); factor excess return i.i.d.
    $\mathcal{N}(0.08/12, 0.16^2/12)$; $\beta$ evenly spaced from 0.5 to 1.5; $\varepsilon_t \sim \mathcal{N}(0,
    \mathrm{diag}(\sigma_i^2/12))$ with annual idiosyncratic volatilities $\sigma_i \sim U[0.10, 0.30]$ drawn once per
    path; $T = 24{,}000$ months; $M \in \{120, 360, 6000\}$; mv (true) uses the true $\mu$ and $\Sigma$. One factor
    path per seed is shared by the three values of $N$ (Table 6 gives mv (true) 0.1477 for every $N$); 5 seeds
    (20261216 to 20261220). The source's risk-free rate (2 % a year, standard deviation 2 %) leaves excess returns
    unchanged and is left out. Rolling sums give $\hat\mu$ and $\hat\Sigma$, recomputed from scratch every 1,000 months.

### Ablations: one per competing explanation

| # | Explanation | Arm | What supports it | Run time |
|---|---|---|---|---|
| 0 | Noise | the inference rows themselves: JK-Memmel, HAC, block bootstrap; $K_{max}$ under each | decides whether any gap needs explaining | in the main run |
| 1 | Estimation error in the means (the source's account) | windows $M \in \{60, 120, 240, 360\}$ and an expanding window for mv, bs, mv-min, min against 1/N; Proposition 1 calibrated per dataset ($S_*$ = mv in sample, $S_{ew}$ = 1/N on all $T$ months) to give $M^*$ against $M = 120$; C6 as the known-truth version | mv's gap to 1/N narrows as $M$ grows; mv's CEQ falls below 1/N's where $M < M^*$ | 2 min |
| 2 | Estimation error in the covariances, and the value of correlation information | an information ladder: 1/N (none), vt (variances only), lw-min and min-c (regularised covariance), min (sample covariance), min with the covariance of the evaluation months (look-ahead oracle, diagnostic only) | lw-min and min-c above min; a large gap from min-c up to the oracle | 1 min |
| 3 | Research design: tangency targeting and the $\lvert\mathbf{1}^\top x\rvert$ normalisation (Kirby and Ostdiek 2012) | total portfolios of mv, bs and mv-min with the T-bill as complement, scaled to a target expected return equal to 1/N's in-window estimate: $x = \frac{\hat\mu_{ew}}{\hat\mu^\top\hat\Sigma^{-1}\hat\mu}\hat\Sigma^{-1}\hat\mu$ for mv, and each rule's own direction scaled to the same target for bs and mv-min (T-bill only when $\hat\mu_{ew} \le 0$, count logged); the count of near-zero-denominator months | the target-return versions close most of the gap to 1/N, beyond noise | 1 min |
| 4 | Diversified assets with low idiosyncratic risk (the source's second account) | C6's market model with idiosyncratic volatility 20 % against 75 % a year ($N = 10, 25$; $M = 120, 360$); 48 industry portfolios plus Mkt-RF (V2024, from 1969-07) | optimisers gain on 1/N as idiosyncratic risk rises (source, footnote 23) | 20 min |
| 5 | One data vintage | the paper sample on V2005, V2005-alt industries, size/book-to-market data to 2004-12, V2024 and live CIZ | $K_{max}$ or the ranks change across vintages | 1 min |
| 6 | One period | C7a, C7b | 1/N falls behind after 2004 | in the main run |

The source's account (estimation error in the means) is supported when ablation 1 shows the predicted pattern while
ablation 3 leaves the ranking intact; the design reading is supported when ablation 3 closes the gap.

### Tests (pytest, simulated data with known truth, before the full run)

- **Kan-Zhou expected utility**: for i.i.d. normal returns ($N = 5$, $M \in \{60, 120\}$, $S_* = 0.2$), the mean
  utility of $\hat x = \hat\Sigma^{-1}\hat\mu/\gamma$ over 20,000 samples matches $\frac{k S_*^2}{2\gamma} -
  \frac{NM(M-2)}{2\gamma(M-N-1)(M-N-2)(M-N-4)}$ within 3 Monte Carlo standard errors; with $\Sigma$ known it matches
  $\frac{S_*^2}{2\gamma} - \frac{N}{2\gamma M}$.
- **Critical window**: at $N = 5$, $S_* = 0.4$, $S_{ew} = 0.2$, the simulated expected utilities of sample
  mean-variance and of optimally scaled 1/N cross between $M^* - 10$ and $M^* + 10$.
- **Critical windows of C5**: the scan of Protocol step 9 returns the 13 values computed by the independent plan
  review: A 320, 633, 1260; B 270, 534, 1061; C 947, 1888; D 1540; E 3239, 6470; F 1669, 3331.
- **JK-Memmel size and variance**: two i.i.d. normal series with equal Sharpe ratios (correlation 0.8, $T = 377$,
  4,000 replications): the variance formula matches the simulated variance of $\hat\sigma_n\hat\mu_i -
  \hat\sigma_i\hat\mu_n$ within 10 %, and the one-sided rejection rate at 5 % lies inside its 99 % binomial interval;
  the same for the CEQ test and for the HAC test.
- **Bayes-Stein**: with equal true means, the average $\hat\phi$ exceeds 0.5 and the bs weights lie closer to the
  minimum-variance weights than the mv weights do; a hand-worked $N = 3$ example reproduces $\hat\mu_{bs}$ and
  $\hat\Sigma_{bs}$.
- **Kan-Zhou estimator**: $(M-N+1)\hat\psi^2/(N-1)$ follows $F_{N-1, M-N+1}(M\psi^2)$ (Kan and Zhou eq. 65;
  Kolmogorov-Smirnov $p > 0.01$ over 5,000 draws); $B_x(a,b)$ equals numerical quadrature to $10^{-10}$ relative; the
  log-space term stays finite at $M = 6000$.
- **Quadratic programmes**: with diagonal $\Sigma$, min-c equals inverse-variance weights, and mv-c with equal means
  equals them too; g-min-c with bound $1/N$ returns 1/N; every solution satisfies its KKT conditions to $10^{-8}$.
- **ew-min**: with $\Sigma = \sigma^2 I$, $w = 1/N$; on simulated windows, the closed-form $(c, d)$ minimises the
  Monte Carlo expected variance (eq. A29) over a grid of $d$.
- **lw-min**: data drawn with $\Sigma = I$ give weights within 0.02 of 1/N at $M = 120$, $N = 10$.
- **Turnover**: a buy-and-hold portfolio has zero turnover; 1/N's turnover on a two-asset example equals the
  hand-computed drift.
- **Market-model simulator**: on one path of 24,000 months, the factor mean, the betas (by regression) and the
  idiosyncratic volatilities fall inside Bonferroni-adjusted 99 % intervals (level 1 − 0.01/K per check for K checks).
- **Parsers**: on the downloaded files, 497 rows per series for 1963-07 to 2004-11, column counts 10, 25, 4, 1, and
  the first row of each file equal to the values printed in its header block.

### Project and commands

A uv project in this folder, Python 3.12, package `naive_diversification`; dependencies checked on PyPI on 2026-12-16:
numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, quadprog 0.1.14 (Goldfarb-Idnani active set, Windows
and Linux wheels for CPython 3.12), pytest 9.2.0 (dev); matplotlib (3.11, pinned in `uv.lock`) draws the figures.

```bash
cd cases/naive-diversification
uv init --package --python 3.12 --name naive_diversification --vcs none --author-from none .
uv add numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 scikit-learn==1.10.0 quadprog==0.1.14 matplotlib
uv add --dev pytest==9.2.0

uv sync
uv run python -m naive_diversification.fetch          # V2005, V2005-alt, V2024 (bytes and sha256 checked); live files when missing
uv run python -m naive_diversification.fetch --live   # optional: replaces the live CIZ files, records their hashes
uv run python -m naive_diversification.run            # C1-C7 and the mv-c convention B rows, writes results/
uv run python -m naive_diversification.run --ablations
uv run python -m naive_diversification.run --part base --part abl3   # any subset: base, base_B, c6, c6_B, c7, abl1-abl5
uv run python -m naive_diversification.check_lw2008   # after the verified pass: C7a with Ledoit-Wolf (2008) inference
uv run pytest
```

Modules: `fetch.py`, `data.py` (parsers, dataset assembly), `strategies.py` (every arm's weights from one window),
`metrics.py` (rolling backtest, Sharpe, CEQ, turnover, return-loss), `inference.py` (JK-Memmel, delta method, HAC,
bootstrap), `theory.py` (Proposition 1), `simulate.py` (market model), `source.py` (the published values),
`run.py` (parts, targets, tables, figures), `check_lw2008.py` (the check after the verified pass, written to
`results/check_lw2008.json`). Each run updates `results/metrics.json` part by part (with hardware and
wall times) and rewrites `results/targets.json` (every target with its reproduced value, match flag and misses, plus
the convention B rows), four CSV tables (published against reproduced, per cell), `fig_sharpe.png` (Table 3 against
the reproduction) and `fig_windows.png` (ablation 1); `results/log_*.txt` keep the console output with wall times.
Committed outputs hold summary statistics only.

**Run on 2026-12-17** (AMD Ryzen 7 7700, 8 logical processors, 32 GB, Windows 11, Python 3.12.4; 6 worker processes
for the simulations). The committed run shared the machine with other cases' jobs, so its wall times are upper bounds
on a loaded machine (`results/log_*.txt`):

| Command | Parts (seconds) | Wall time, loaded machine, upper bound |
| --- | --- | --- |
| `fetch` | hash check of the 10 fixed files (already present) | about 1 s |
| `run` | base 23.0, base_B 14.6, c6 284.7, c6_B 178.9, c7 44.2 | 10 min 6 s |
| `run --ablations` | abl1 2.2, abl2 0.9, abl3 0.5, abl4 184.4, abl5 52.7 | 4 min 14 s |
| `pytest` | 21 tests; 22 after the verified pass | 20 s; 3 min 35 s for the 22 (one BLAS thread, saturated machine) |
| `check_lw2008` (after the verified pass) | C7a with Ledoit-Wolf (2008) inference | 20 s |

An earlier run of the same code that held the machine-wide CPU lock took 3 min 38 s for base, c6 and c7 (parts 7.4,
189.1 and 15.5 s) and 1 min 51 s for the ablations; its logs were replaced by the committed run.

### Compute budget

CPU only. The empirical comparison (four datasets, 14 arms, 377 months; the extension; inference with 5,000 bootstrap
resamples) takes under 2 minutes. C6 dominates: 5 paths x 3 values of $N$ x about 65,500 windows x 4 constrained arms
is about 3.9 million small quadratic programmes, near 20 minutes on one core, so the run spreads the paths over the
cores. Expected main run: 15 to 30 minutes on an 8-core laptop. Ablations: about 30 minutes, mostly the 75 %
idiosyncratic-volatility simulation. Measured (table above): 10 min 6 s for the main run with the convention B rows
and 4 min 14 s for the ablations on a loaded machine; 3 min 38 s (without the B rows) and 1 min 51 s while holding the
CPU lock. quadprog solves a 50-asset programme in about a millisecond, well under the plan's estimate.

### Risks

- **Vintage**: the authors' download (data to 2004-11) is unarchived; the closest public files are the 200412
  (industries), 200507 (factors), 200508 (size/book-to-market) and 200509 (momentum) releases. Appendix A.5 says the
  size/book-to-market dataset "is the one used by Wang (2005)", possibly an older cut than French's 2005 files.
- **The source disagrees with itself**: the working paper and the article give different values for the same
  data-only statistics on FF-4-factor (1/N 0.16749 against 0.1753; mv in sample 0.52372 against 0.5364), and
  different unconstrained mv results on Industry (-0.03634 against 0.0679, after the switch to normalised weights).
- **Risk-free rate**: the source names the 90-day T-bill; 1/N with the library's 1-month RF reproduces Table 3 within
  0.0002 on Industry and the FF datasets, so the library's RF is used.
- **Fragile arms**: mv, bs and mv-min depend on windows where $\mathbf{1}^\top\hat\Sigma^{-1}\hat\mu$ nears zero;
  their tolerances are wide on purpose and their significance classes carry the comparison.
- **Inference**: fat tails and autocorrelation (screen) make the JK-Memmel p-values approximate; $K_{max}$ counts
  significant wins without a multiplicity correction, as the source does; the post-2004 slice (240 months) has low
  power (standard error of a monthly Sharpe ratio about 0.065).
- **Overlap**: the four datasets share their months, so agreement across them is weaker evidence than four samples.
- **Wayback**: the paper vintage depends on the Internet Archive; the fetch retries, and the hash guards the bytes.
- **Licence**: the permission "may be rescinded"; the case commits no data and no monthly series.

### Plan changes after independent review (before any run)

Made on 2026-12-17 from the independent plan review (1 blocker, 3 major, 6 minor, 2 nit findings); no code had run.

- Finding 1 (blocker): convention P0 (1/N and vw scored on all $T$ months) is gone; every arm and every target, 1/N
  and vw included, uses the 377 out-of-sample months (P1), the window of the working paper's in-sample 1/N panel
  (Targets, conventions paragraph, in the review's words).
- Finding 1: the "Evaluation-window mismatch" red flag is deleted from the scorecard.
- Finding 1: the P0 ablation (old 5) is deleted; old ablations 6 and 7 are now 5 and 6 (front matter, Data table and
  Data notes follow), and the reading of the source's account rests on ablation 3 alone.
- Finding 1: the P0 clauses of Protocol step 5, of Limits and of source 3's description are deleted.
- Findings 1, 2 and 12: the Results status records the values the review computed before the run, all on V2005: on
  the 377 months, 1/N Sharpe 0.1353 (Industry), 0.1622 (FF-1-factor), 0.1755 (FF-4-factor), vw 0.1133, 1/N CEQ
  0.0050, 0.0041, 0.0073, 0.0072 and 1/N turnover 0.0217, 0.0237, 0.0163, 0.0199 (dataset order of the tables); mv in
  sample (finding 2); the 13 critical windows of C5.
- Finding 2 (major): C1a and C2a hold 1/N and vw only (5 cells each, match in at least 4 of 5, tolerances 0.010 and
  0.0005 kept); mv in sample (Sharpe and CEQ) is reported without a target under three windows (Protocol step 5),
  whose review values on V2005 are all $T$ 0.2051, 0.2501, 0.4755, 0.5200; the 377 months 0.2161, 0.2739, 0.5252,
  0.5613; estimates on all $T$, evaluation on the 377: 0.2031, 0.2726, 0.4977, 0.5358.
- Finding 3 (major): the verdict rule fixes verified BASE from C7a with HAC p-values against min-c and lw-min (the
  review's rule, word for word); the scorecard's open checks point to it.
- Finding 4 (major): UNC 1 to 0 (point weights; the p-values belong to BASE), score 8 / 14 (57 %), verdict partly
  elegant, `score_claimed: 8/14`; of the review's two readings (0, or N/A at 8 / 12) the stricter one, 0, is taken,
  since the rubric keeps N/A for problems with no uncertainty to report and a portfolio's future return has one; the
  test-size and HAC checks move from UNC to BASE in the open checks.
- Finding 5 (minor): the BASE evidence names the best optimisers (ew-min on Industry, mv-min on MKT/SMB/HML), adds
  mv-c and bs-c on FF-1-factor and states why the gate stays off; two phrases of the review's text were adjusted to
  Table 3: "ties the best optimiser, where no optimiser beats it beyond noise" (1/N beats mv-c beyond noise on both
  datasets) and "ties or wins in at least three of four" (1/N beats min and ew-min beyond noise on FF-4-factor and
  mv-c on Industry and MKT/SMB/HML, so those three tie it on fewer than three datasets).
- Finding 6 (minor): the Lessons line reads "min-c beats mv on all four public datasets, and min beats mv on three".
- Finding 7 (minor): the mv-c convention rule computes the in-sample Sharpe ratio on both windows (all $T$ months and
  the 377 out-of-sample months) and takes a convention that alone lands within 0.005 of both working-paper values in
  either window.
- Finding 8 (minor): the risk-free risk states that the library's 1-month RF reproduces 1/N within 0.0002 and is used;
  the sentence on C1a missing on the FF datasets is deleted.
- Finding 9 (minor): the market-model simulator test uses Bonferroni-adjusted 99 % intervals.
- Finding 10 (minor): the cases index row (8/14, planned) is applied by the Lead.
- Finding 11 (nit): the Data line counts five of the source's seven datasets from the library, FF-3-factor among them
  without a published table.
- Finding 12 (nit): the hand check reads 320 months for panel A at $N = 25$; the 13 review values sit under the C5
  source values and a new test pins the scan to them.
- Tolerances: every value kept; finding 2 alone changes C1a and C2a, from 8 of 9 cells to 4 of 5, the same 80 % share.

## Lessons

From the reproduction (V2005 paper sample unless named; numbers in Results):

- An optimiser pays for every moment it estimates, and the means cost most. With means estimated over $M$ months, the
  expected utility loss is $N/(2\gamma M)$ (Kan and Zhou 2007), against a gain of $(S_*^2 - S_{ew}^2)/(2\gamma)$. On
  these data the rules that estimate means (mv, bs, mv-min) trail 1/N on all four datasets at the paper's 120-month
  window, and Proposition 1 calibrated on each dataset puts the break-even window between 179 and 471 months. Past it
  the plug-in rule can win by a wide margin (FF-1-factor, +0.36 in monthly Sharpe ratio at 240 months); where it lies
  beyond the data (Industry, 471 months) the rule loses at every window tried.
- 1/N's lead depends on the asset menu. On Industry and MKT/SMB/HML no rule beats it beyond noise, and on 48
  industries only volatility timing does ($p = 0.02$). On the two FF datasets (20 size and book-to-market portfolios
  plus factors), rules that estimate covariances and regularise them beat 1/N beyond noise by every test (Ledoit-Wolf
  minimum variance and inverse-variance weights on both, constrained minimum variance on FF-4-factor), and so does the
  long-only tangency portfolio on both.
  In the market model, raising idiosyncratic volatility from 20 % to 75 % a year turns minimum variance from a loser
  into a clear winner, as the source predicts.
- The form of a constraint can decide the comparison. The same rule, mean-variance with $x \ge 0$, beats 1/N on two of
  four datasets as the long-only tangency portfolio and on one as the fully invested $\gamma = 1$ portfolio the source
  ran; a rebuild from the article's text gets the first.
- Constraints and covariance shrinkage carry most of an optimiser's value on these data; estimated means carry most
  of its loss (in Table 3, min-c beats mv on all four public datasets, and min beats mv on three; the reproduction
  agrees on both counts).
- Normalising weights by $\lvert\mathbf{1}^\top x\rvert$ hides part of what mean-based rules know: scaled to 1/N's
  expected return with the T-bill as complement, mv beats 1/N on both FF datasets in Sharpe ratio, while its CEQ stays
  below 1/N's. An evaluation design choice can decide the comparison.
- After publication the record splits by period: over 2005-2024 no optimiser beats 1/N on more than one dataset, while
  the market portfolio beats it on three; over 1973-2024 the long-only tangency and volatility timing beat it on two.
- Problem features that call for 1/N: assets with low and similar Sharpe ratios, assets that are already diversified,
  many assets against a short window, costly turnover, means that must be estimated. Features that favour
  optimisation: assets that differ in risk and correlation structure (the size and book-to-market grid with factors),
  high idiosyncratic volatility, windows long against the number of means estimated, a shrunk or constrained
  covariance estimate.

## Limits and open checks

- The S&P sector and MSCI datasets are private; dm and mp are kept as published values; their cells stay outside the
  targets.
- The mv-c convention decides C4, C7a and the verdict. The rule fixed before the run chose A (the long-only tangency
  portfolio); the source's out-of-sample tables follow B (fully invested with $\gamma = 1$) and its working paper's
  in-sample panel follows A. Both versions are reported; the status follows the fixed rule, and B is a sensitivity
  identified after the run.
- The FF-4-factor misses (min and ew-min in C1b, mv, bs and mv-min in C1d) track the data vintage (ablation 5); the
  authors' download remains unarchived.
- C3d misses on one near tie: g-min-c on MKT/SMB/HML trades 0.9996 times 1/N (source 1.09). The tolerance "all 36"
  stays as fixed.
- ew-min in the simulation: the closed form passes its Monte Carlo test (it minimises the expected variance of
  eq. A29) and matches Table 3 within 0.002 on Industry, MKT/SMB/HML and FF-1-factor, yet keeps more weight on 1/N at
  $M = 120$ than Table 6 shows (C6a misses at $N = 25$ and 50). The source's simulation may build ew-min's inputs
  differently; open.
- HAC: the targets and the verified BASE use the plan's Bartlett kernel (5 lags at 377 months), and the bootstrap
  intervals are percentile intervals. The prewhitened quadratic-spectral kernel and the studentised bootstrap that
  Ledoit and Wolf (2008) recommend were run on C7a after the verified pass and change no count (Checks after the
  verified pass); the paper sample keeps the plan's tests.
- Verified BASE uses the HAC test of the Sharpe ratio, the judged metric; the rule's text names no metric.
- Ablation 1's $M^*$ use in-sample Sharpe ratios, which overstate $S_*$, so they are lower bounds; the window sweep also
  changes the evaluation months.
- Ablation 2's look-ahead rung minimises variance; its Sharpe ratio is a side effect.
- The live files are the 202610 release already in `data/live/` (hashes equal the front matter); `fetch --live` was
  left unrun because it replaces them with the current month's release.
- The 90-day T-bill sensitivity (FRED TB3MS) remains open; with the library's 1-month RF, 1/N reproduces Table 3
  within 0.0002 on three datasets, so it is low priority.
- Return-loss (Table 5 panel B), other risk aversions, $M = 60$ and the expanding window appear in the source's
  separate robustness appendix; they are reported without targets (`results/metrics.json`, ablation 1).
- Tu and Zhou (2011) combination rules and Kritzman, Page and Turkington's (2010) long-run mean inputs are left for a
  later pass; either could move BASE.
- The verified scorecard comes from the independent judge (Verified pass); the claimed scorecard above stands as
  written before the run.

## Sources

1. DeMiguel, Garlappi, Uppal, Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy?,
   Review of Financial Studies 22(5), 1915-1953, 2009, [doi:10.1093/rfs/hhm075](https://doi.org/10.1093/rfs/hhm075);
   read in the [PDF copy](https://www.venn-capital.com/pdf/optimal-versus-naive-diversification.pdf): Tables 1-6,
   eqs. 1-27, Proposition 1 and Figure 1 text, Appendices A-B, footnotes 16, 18, 20, 23, sections 1.1-1.6.
2. DeMiguel, Garlappi, Uppal, 2006 NBER Summer Institute version,
   [PDF](https://users.nber.org/~confer/2006/si2006/ap/uppal.pdf)
   ([archived copy](https://web.archive.org/web/20260108211245/https://users.nber.org/~confer/2006/si2006/ap/uppal.pdf)):
   Appendix A.1 (Bayes-Stein, eqs. A1-A5), A.4 (three-fund rule, A20-A22), A.5 (ew-min, A23-A29); its empirical
   table matches RFS Table 3.
3. DeMiguel, Garlappi, Uppal, How inefficient is the 1/N asset-allocation strategy?, working paper 2005,
   [PDF](https://warwick.ac.uk/fac/soc/wbs/subjects/finance/events/recentevents/pastevents/behaviouralfinance1day/uppal_paper_06.pdf):
   Tables 4, 6, 7, 8 (in-sample panels used by the mv-c convention rule; identical in- and out-of-sample 1/N
   statistics, both on the 377 out-of-sample months; weight ranges), Appendix A.2 (eqs. A14-A17), footnote 23
   (JK-Memmel formula).
4. Kan, Zhou, Optimal portfolio choice with parameter uncertainty, Journal of Financial and Quantitative Analysis
   42, 621-656, 2007; January 2005 draft
   [PDF](https://cicfconf.org/past/cicf2005/paper/20050116040506.PDF): eqs. 7-20 (sample moments, expected utility
   and loss of the plug-in rule), 62-67 (three-fund rule, $\hat\psi_a^2$).
5. Jorion, Bayes-Stein estimation for portfolio analysis, Journal of Financial and Quantitative Analysis 21, 279-292,
   1986: the shrinkage estimator behind bs.
6. Jagannathan, Ma, Risk reduction in large portfolios: why imposing the wrong constraints helps, Journal of Finance
   58, 1651-1684, 2003: min-c as covariance shrinkage.
7. Ledoit, Wolf, A well-conditioned estimator for large-dimensional covariance matrices, Journal of Multivariate
   Analysis 88, 365-411, 2004; scikit-learn
   [`LedoitWolf`](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html): lw-min.
8. Jobson, Korkie, Performance hypothesis testing with the Sharpe and Treynor measures, Journal of Finance 36,
   889-908, 1981; Memmel, Performance hypothesis testing with the Sharpe ratio, Finance Letters 1, 21-23, 2003: the
   source's Sharpe test.
9. Ledoit, Wolf, Robust performance hypothesis testing with the Sharpe ratio, Journal of Empirical Finance 15,
   850-859, 2008: the HAC and bootstrap rows.
10. Kirby, Ostdiek, It's all in the timing: simple active portfolio strategies that outperform naive diversification,
    Journal of Financial and Quantitative Analysis 47(2), 437-467, 2012,
    [doi:10.1017/S0022109012000117](https://doi.org/10.1017/S0022109012000117)
    ([abstract](https://ideas.repec.org/a/cup/jfinqa/v47y2012i02p437-467_00.html)): the design critique (ablation 3)
    and volatility timing (vt).
11. Haff, An identity for the Wishart distribution with applications, Journal of Multivariate Analysis 9, 1979, as
    cited in source 2 for $E[W^{-1}]$ and $E[W^{-2}]$.
12. Wang, A shrinkage approach to model uncertainty and asset allocation, Review of Financial Studies 18, 673-705,
    2005: origin of the 20 size/book-to-market dataset (source 1, Appendix A.5).
13. Pástor, Portfolio selection and asset pricing models, Journal of Finance 55, 2000; MacKinlay, Pástor, Asset
    pricing models: implications for expected returns and portfolio selection, Review of Financial Studies 13, 2000:
    dm and mp, kept as published values.
14. Kenneth R. French Data Library, [data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
    (terms quoted in the screen; CIZ note), [2024-12 legacy archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html),
    [factor archives](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors_archive.html):
    every data file of the case.
15. Internet Archive, Wayback Machine captures of the library's `ftp/` folder, October 2005
    ([CDX index](https://web.archive.org/cdx/search/cdx?url=mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/&matchType=prefix&from=2005&to=2005)):
    the V2005 industry, size/book-to-market and momentum files.
16. Fama, French, Common risk factors in the returns on stocks and bonds, Journal of Financial Economics 33, 3-56,
    1993; Carhart, On persistence in mutual fund performance, Journal of Finance 52, 57-82, 1997: the factors.
17. Tu, Zhou, Markowitz meets Talmud: a combination of sophisticated and naive diversification strategies, Journal
    of Financial Economics 99, 2011; Kritzman, Page, Turkington, In defense of optimization: the fallacy of 1/N,
    Financial Analysts Journal 66(2), 2010: open checks.
18. Internal leads: the independent judge's batch C report (candidate C3) and the finder's notes (candidate 1); every
    number above was re-read in sources 1-4. Public replications on GitHub
    ([ochofer/optimal-vs-naive-diversification](https://github.com/ochofer/optimal-vs-naive-diversification),
    [mal0ware/occam](https://github.com/mal0ware/occam)) are kept for comparison after the run; their numbers stayed
    unread while the tolerances were set.
