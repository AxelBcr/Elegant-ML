---
title: "ETAS, a nine-parameter Hawkes process built on the Omori-Utsu and Gutenberg-Richter laws, against five neural point processes for earthquake forecasting"
slug: etas-vs-neural-point-processes
status: partly-reproduced
domain: earthquake forecasting (spatio-temporal point processes)
problem: "the conditional intensity of earthquakes in time and space, given all earlier events, judged on the held-out log-likelihood per event and on CSEP consistency tests of daily forecasts"
sources:
  - arXiv:2410.08226v3 (Stockman, Lawson and Werner, EarthquakeNPP benchmark, 10 Mar 2026)
  - https://github.com/ss15859/EarthquakeNPP (commit 26d18048e1ca, MIT; datasets, ETAS outputs, out_metrics.csv)
  - arXiv:2105.00888v3 (Mizrahi, Nandan and Wiemer, JGR Solid Earth 2021; the ETAS inversion)
  - https://github.com/lmizrahi/etas (etas 4.1.0 on PyPI, MIT)
  - doi:10.1198/016214508000000148 (Veen and Schoenberg 2008, EM for ETAS)
data:
  - name: "QTM San Jacinto catalog, EarthquakeNPP preprocessing (SanJac_10, Mc 1.0)"
    url: https://raw.githubusercontent.com/ss15859/EarthquakeNPP/26d18048e1ca8ff2b02c7016b993de48ed0760f5/Datasets/QTM/SanJac_catalog.csv
    licence: "SCEDC: non-exclusive, royalty-free, non-transferable, worldwide right to use, reproduce and publicly display; cite doi:10.7909/C3WD3xH1 and doi:10.7914/SN/CI"
    sha256: 611c18758e2e3b5f7dd703d86ccbbd8b49eff06fe1a2fede2943c807475c877f
  - name: "SCEDC southern California catalog, EarthquakeNPP preprocessing (SCEDC_30 at Mc 3.0)"
    url: https://raw.githubusercontent.com/ss15859/EarthquakeNPP/26d18048e1ca8ff2b02c7016b993de48ed0760f5/Datasets/SCEDC/SCEDC_catalog.csv
    licence: "SCEDC, same terms as above"
    sha256: 6893ee79594672caf5a0629e59804b01e29177cd0f369a0aeb007a44962bb2b8
score_claimed: 11/14
score_verified: 9/14
rubric: 0.2.0
updated: 2026-12-20
---

# ETAS, a nine-parameter Hawkes process built on the Omori-Utsu and Gutenberg-Richter laws, against five neural point processes for earthquake forecasting

## At a glance

- **Verdict**: partly-reproduced (elegant)
- **Score**: verified 9/14; claimed 11/14; rubric 0.2.0
- **Deciding choice**: C3's comparison family is fixed on San Jacinto before the run (retrained neural models and Hawkes-Gauss, flETAS left outside); flips BASE from 1 to 0 with the gate if flETAS counted (tested by rerun), where ablation A4 gives ETAS minus flETAS -0.096 [-0.117, -0.078] and the gate reading is the judge's alternative F.
- **Regime**: San Jacinto (Mc 1.0, 15,217 training targets) and southern California (Mc 3.0); the ETAS fits and statistics take about 155 s on 4 workers of a named 16-vCPU CPU, and the retrained AutoSTPP took about 157 minutes on one A100.
- **Main failure**: C3 is inconclusive: ETAS minus Hawkes-Gauss is 0.108 [-0.020, 0.272] (p 0.101) beside a lead of 1.059 [0.988, 1.123] over retrained AutoSTPP, and four CSEP KS distances exceed their self-consistency p95.
- **Checks**: script lint 0 errors (2026-12-20); judge 2026-12-20

## In one paragraph

Earthquakes cluster: each one raises the rate of later ones nearby, by an amount that grows with its magnitude and
decays with time as the Omori-Utsu law. The epidemic-type aftershock sequence model (ETAS) writes this as a Hawkes
process with nine parameters, each a physical quantity, fitted by EM on the point-process likelihood; EarthquakeNPP
(Stockman, Lawson and Werner 2026) reports ETAS ahead of the three likelihood-based NPPs on held-out log-likelihood
and of the two generative NPPs on CSEP consistency, with ETAS as a single point fit and a homogeneous Poisson process
as the only non-neural baseline. This case rebuilds the comparison on the two smallest catalogs that carry the claim
(San Jacinto at magnitude 1.0, southern California at 3.0), adds parameter intervals, a paired block bootstrap over
test days, a smoothed-seismicity, a separable temporal-ETAS and a space-time Hawkes baseline with a Gaussian kernel,
the CSEP tests and the assumption checks, all in one command on a CPU (target: under an hour, also with 4 workers),
with the GPU-bound neural models rescored or retrained as a separate step on RunPod. The lesson to be confirmed: when
the data are a marked point process whose marks scale the response by known laws, a model built on those laws keeps
a lead of about one nat per event that flexible networks without the marks do not close.

## The problem

- **Prediction**: for every instant $t$ of a test window, the conditional intensity $\lambda(t, \mathbf{x} \mid
  \mathcal{H}_t)$ of earthquakes with magnitude $m \ge M_c$ at epicentre $\mathbf{x}$ in a region $R$, in events per
  km² per day, given the history $\mathcal{H}_t$ of all earlier events (times, epicentres, magnitudes). Parameters
  are fitted once on the training window and kept fixed through the test window; the intensity updates with every
  observed event. For the CSEP tests the same model issues, at 00:00 UTC each test day, 10,000 simulated catalogs of
  the next 24 hours.
- **Judged metric 1, held-out log-likelihood per event** (EarthquakeNPP Eq. 3 and §4.1; the per-event form of
  `etas.evaluation`). For the test events $i = 1, \dots, N$ in time order, with $t_0$ the last event before the test
  window,
  $$\mathrm{LL}_i = \log\lambda(t_i, \mathbf{x}_i \mid \mathcal{H}_{t_i}) - \int_{t_{i-1}}^{t_i}\!\!\int_R \lambda(s, \mathbf{x} \mid \mathcal{H}_s)\,d\mathbf{x}\,ds, \qquad \mathrm{TLL}_i = \log\lambda^*(t_i) - \int_{t_{i-1}}^{t_i}\!\!\int_R \lambda\,d\mathbf{x}\,ds, \qquad \mathrm{SLL}_i = \mathrm{LL}_i - \mathrm{TLL}_i,$$
  with $\lambda^*(t) = \int_R \lambda(t, \mathbf{x})\,d\mathbf{x}$ the rate in the region (events per day); $\mathrm{TLL}_i$
  is the temporal part and $\mathrm{SLL}_i = \log[\lambda(t_i, \mathbf{x}_i)/\lambda^*(t_i)]$ the log of the spatial
  density (per km²). The judged metric is the mean $\overline{\mathrm{LL}} = \frac1N\sum_i \mathrm{LL}_i$ in nats per
  event, higher is better; the source reports its two components $\overline{\mathrm{TLL}}$ and $\overline{\mathrm{SLL}}$
  (Figs. 2 and 3). The difference of two models' means is the information gain per event (Daley and Vere-Jones
  2004). Levels depend on the units (km², days); differences between models are unit-free. The log score is strictly
  proper for point processes, so it rewards a correct intensity and penalises overconfidence.
- **Judged metric 2, CSEP consistency of daily forecasts** (source §4.2, App. F, Table 2): for each test day, the
  number, spatial, pseudo-likelihood and magnitude tests compare the observed catalog with the 10,000 simulated ones
  (Savran et al. 2020); a model passes a day's test at $\alpha = 0.05$. Reported: pass rate per test and the
  Kolmogorov-Smirnov (KS) distance of the daily quantile scores from the uniform law.
- **Proxy metrics, reported beside them**: $\overline{\mathrm{TLL}}$ and $\overline{\mathrm{SLL}}$ separately; the
  information gain over the Poisson baseline; observed against expected counts per 30-day block.
- **Data**: real earthquake catalogs of southern California processed by EarthquakeNPP. Simulated data enter only
  through the CSEP forecasts (simulated from each fitted model), the parametric bootstrap of the ETAS parameters
  (simulated from the fitted ETAS, the model's own family) and the tests.
- **Constraints**: magnitudes are available to every model; DeepSTPP, AutoSTPP and NSTPP use times and epicentres
  only (source §4.1), and DeepSTPP and AutoSTPP condition on the 20 most recent events (App. D.1). Depth is ignored by
  every model.

## The elegant solution

The ETAS model of Ogata (1998) in the form of Mizrahi et al. (2021, Eq. 3) and EarthquakeNPP (Eqs. 4 and 6),
fitted with the `etas` package by expectation maximisation (Veen and Schoenberg 2008):

$$\lambda(t, \mathbf{x} \mid \mathcal{H}_t) = \mu + \sum_{i:\,t_i < t} g\big(t - t_i,\ \lVert\mathbf{x} - \mathbf{x}_i\rVert^2,\ m_i\big), \qquad g(t, r^2, m) = \frac{k_0\,e^{a(m - m_{\mathrm{ref}})}\;e^{-t/\tau}}{(t + c)^{1+\omega}\,\big(r^2 + d\,e^{\gamma(m - m_{\mathrm{ref}})}\big)^{1+\rho}}.$$

- **Symbols and units.** $t$ in days, $r$ the great-circle distance in km, $m$ the magnitude rounded to bins of
  $\Delta m = 0.1$, $m_{\mathrm{ref}} = M_c - \Delta m/2$ in the inversion ($M_c$ in `etas.evaluation`, a difference the
  package documents as a known limitation). $\mu$: background rate, events per km² per day, uniform over $R$.
  $k_0$: productivity constant, in day$^{\omega}$ km$^{2\rho}$. $a$: productivity growth per magnitude unit. $c$ (days)
  and $\omega$: the Omori-Utsu law $(t + c)^{-p}$ with $p = 1 + \omega$. $\tau$ (days): exponential taper of the time
  decay. $d$ (km²): squared size of the aftershock zone of an event at $m_{\mathrm{ref}}$. $\gamma$: growth of that
  zone's area per magnitude unit. $\rho$: spatial decay, the density falls as $r^{-2(1+\rho)}$ far from the source.
- **Magnitudes.** Gutenberg-Richter: $f(m) = \beta e^{-\beta(m - M_c)}$ for $m \ge M_c$, $b = \beta/\ln 10$, estimated
  separately (Tinti and Mulargia 1987 for binned magnitudes); $\beta$ enters the simulations and the branching ratio.
- **Productivity and branching ratio.** Integrating $g$ over the plane and over time gives the expected number of
  direct aftershocks above $M_c$ of an event of magnitude $m$, $G(m) \propto e^{\alpha(m - m_{\mathrm{ref}})}$ with
  $\alpha = a - \rho\gamma$; the branching ratio $\eta = \int f(m)\,G(m)\,dm$ (Mizrahi et al. 2021, Eq. 29,
  $\eta = \beta k_0 \pi d^{-\rho}\tau^{-\omega}e^{c/\tau}\Gamma(-\omega, c/\tau)/[\rho(\beta - \alpha)]$ when
  $\beta > \alpha$) is the mean number of direct aftershocks per event; $\eta < 1$ keeps the process stationary.
- **Estimation.** EM on the marginal likelihood over the unobserved branching structure (source Eq. 5). E step: for
  each target event $j$ and earlier source $i$, $p_{ij} = g_{ij}/\lambda_j$ and $p_{0j} = \mu/\lambda_j$. M step: the
  expected number of background events $\hat n = \sum_j p_{0j}$ gives $\hat\mu = \hat n/(|R|\,T)$; the eight kernel
  parameters maximise the expected complete-data log-likelihood (L-BFGS-B with the analytic gradient in etas 4.x).
  Sources include an auxiliary period before the training window (sources only); source-target pairs further apart
  than 100 subsurface rupture lengths of the source (Wells and Coppersmith 1994) are dropped; the spatial kernel is
  normalised over the whole plane. The judged metric is the same likelihood on held-out events,
  so the method optimises what it is judged on.
- **Theory it rests on.** The Omori-Utsu law of aftershock decay (Utsu, Ogata and Matsu'ura 1995), the
  Gutenberg-Richter law of magnitudes, the exponential growth of productivity and aftershock-zone size with magnitude
  (Utsu and Seki 1955; Utsu 1970), and the Hawkes branching process (Hawkes 1971), whose cluster representation
  justifies the EM and the immigration-birth simulation.

**The fits read as physical quantities.** The case's own fits (C1: equal to the source's `parameters_0.json` within
2e-5) with the 90 % intervals of the parametric bootstrap (C8, 30 refits per unit). The widths of the intervals give
the sampling spread; their location, away from the estimate for most quantities, is the bias of the estimator on
catalogs simulated from these values (Limits).

| Quantity | Formula | SanJac_10 | 90 % bootstrap | SCEDC_30 | 90 % bootstrap | Reading |
|---|---|---|---|---|---|---|
| Background events per day | $\mu\,\lvert R\rvert$ | 0.770 | 1.27 to 1.39 | 0.102 | 0.122 to 0.133 | rate of independent mainshocks in the region |
| Background share | $\hat n / N_{\mathrm{target}}$ | 0.129 (1,968 of 15,217) | | 0.097 (1,081 of 11,153) | | about 9 events in 10 are triggered |
| Omori exponent | $p = 1 + \omega$ | 0.819 | 0.796 to 0.806 | 0.981 | 0.963 to 0.975 | rate after one day falls as $t^{-p}$ |
| Omori delay | $c$ | 3.5 s | 2.2 to 3.2 s | 169 s | 134 to 171 s | delay before the power-law decay starts |
| Taper | $\tau$ | 1,022 days (2.8 years) | 609 to 657 days | 4,578 days (12.5 years) | 2,456 to 2,987 days | horizon of triggering |
| Productivity exponent | $\alpha = a - \rho\gamma$ | 0.864 | 0.864 to 0.914 | 1.057 | 1.034 to 1.086 | direct aftershocks multiply by $e^{\alpha}$ = 2.4 and 2.9 per magnitude unit |
| Zone growth | $\gamma$ | 0.834 | 0.865 to 0.976 | 0.733 | 0.721 to 0.807 | zone area multiplies by 2.3 and 2.1 per magnitude unit |
| Zone size at $m_{\mathrm{ref}}$ | $\sqrt d$ | 57 m | 65 to 70 m | 715 m | 745 to 797 m | |
| Spatial decay | $\rho$ | 0.470 | 0.643 to 0.673 | 0.599 | 0.674 to 0.715 | far-field density as $r^{-2.94}$ and $r^{-3.20}$ |
| b-value | $\beta / \ln 10$ | 0.973 | 0.961 to 0.986 | 1.028 | 1.012 to 1.051 | |
| Branching ratio | $\eta$ (Eq. 29 of Mizrahi et al.) | 0.914 | 0.848 to 0.872 | 0.906 | 0.861 to 0.897 | close to, and below, the critical value 1 |

An expert can say in advance how the output moves: a magnitude 5 event in San Jacinto raises the expected number of
its direct aftershocks above magnitude 1 by $e^{0.864 \times 4} \approx 32$ times that of a magnitude 1 event, spreads
them over a zone $e^{0.834 \times 4/2} \approx 5.3$ times wider, and the rate it adds decays roughly as $t^{-0.82}$
for about three years. Since $\alpha < \beta$ (0.86 against 2.24), small events trigger most aftershocks collectively.

**Assumptions, and the check each gets** (Protocol, THEORY diagnostics):
1. The catalog is complete above $M_c$ in the whole region and at all times, including the hours after large events.
   Checks: the KS-based completeness estimate of Mizrahi et al. (2021, after Clauset et al. 2009) on training-window
   magnitudes; the stability of $b$ across cutoffs and windows; the completeness magnitude over time after the
   largest test-window events (maximum curvature in windows of 200 events, Wiemer and Wyss 2000).
2. Magnitudes follow one Gutenberg-Richter law, independent of time, place and parent. Check: the KS distance of
   magnitudes above $M_c$ from the fitted exponential; $b$ of events with high background probability against $b$ of
   triggered events.
3. A homogeneous, stationary background. Check: background events per year (weighted by $p_{0j}$) against a constant
   rate (dispersion test); observed against expected counts per 30-day block in the test window.
4. Isotropic power-law spatial triggering from point sources, and self-excitation only (no inhibition). The source
   lists these as known violations (§2.2: anisotropic, fault-aligned aftershocks; foreshock behaviour; stress
   relaxation). Checks: the eigenvalue ratio of the $p_{ij}$-weighted covariance of aftershock offsets around the 10
   largest training events per unit, against the same ratio in sets simulated from the fitted isotropic kernel; the
   spatial and pseudo-likelihood CSEP tests; the Hawkes-Gauss and Separable baselines (ablation A3).
5. The fitted intensity is right in time. Check: residual analysis (Ogata 1988), the integrated intensity between
   consecutive test events is i.i.d. Exp(1) under a correct model.

**Parameters**: nine fitted ($\mu, k_0, a, c, \omega, \tau, d, \gamma, \rho$) plus $\beta$ estimated separately, against
15,217 (SanJac_10) and 11,153 (SCEDC_30) training target events. $M_c$, $\Delta m$, the pair cutoff (100 rupture
lengths) and the windows are fixed design choices from the source.

## Baselines

Every arm is fitted on the same training window (the auxiliary period serving as history) and scored on the same
test events with the per-event definitions above. The neural models keep the source's configurations, run by the
source with checkpoint selection on the validation window. These configurations use one setting for every dataset:
the SanJac_10 and SCEDC_30 configs differ only in names, paths, dates and `Mcut` (AutoSTPP: learning rate 0.004,
hidden size 128, 2 layers). The case therefore adds one learning-rate check for AutoSTPP on U1, seed 1553, at 0.001,
0.004 and 0.01, chosen by the validation NLL (`val_nll`); the winning rate enters C3. ETAS has no tuned setting.
Smooth gets a small grid tuned on the validation window; Separable and Hawkes-Gauss are fitted by maximum likelihood
with the bounds and starts under Protocol.

| Arm | What it is | Fitted quantities and tuning | Why it is here | How it enters |
|---|---|---|---|---|
| Poisson | homogeneous Poisson process, rate = events in [auxiliary start, training end) / (area($R$) × that length) | 1 | the source's baseline (Figs. 2, 3) | rebuilt (closed form); C1c spreads the expected count evenly over test events as the source does, the paired comparisons integrate the rate between consecutive events |
| Smooth | time-independent smoothed seismicity: constant rate in time, spatial density $s(\mathbf{x}) = (1-\varepsilon)\,\frac{1}{Z}\sum_j K_{h_j}(\mathbf{x} - \mathbf{x}_j) + \varepsilon/\lvert R\rvert$ over the training epicentres, $K_h$ an isotropic Gaussian truncated to $R$ and renormalised ($Z$), adaptive bandwidth $h_j$ = distance to the $k$-th nearest training epicentre, floored at 0.2 km (SanJac) or 1 km (SCEDC_30) | rate, $k \in \{2, 3, 5, 8, 12\}$, $\varepsilon \in \{10^{-3}, 10^{-2}, 10^{-1}\}$ on validation total LL | the long-term forecast family of CSEP (Helmstetter, Kagan and Jackson 2007): space without clustering | rebuilt |
| Separable | tapered temporal ETAS times the smoothed density: $\lambda(t, \mathbf{x}) = \big[\mu_T + \sum_{t_i < t} K e^{\alpha_T(m_i - M_c)}e^{-(t - t_i)/\tau_T}(t - t_i + c_T)^{-p_T}\big]\,s(\mathbf{x})$ | $(\mu_T, K, \alpha_T, c_T, p_T, \tau_T)$ by maximum likelihood (Ogata 1988, exact integral), $s$ from Smooth | clustering in time and magnitude, with aftershocks placed by the long-term density; Separable minus Smooth measures temporal clustering | rebuilt |
| Hawkes-Gauss | space-time Hawkes process with one Gaussian spatial kernel: $\lambda(t, \mathbf{x}) = \mu_T\,s(\mathbf{x}) + \sum_{t_i < t} K e^{\alpha_T(m_i - M_c)}e^{-(t - t_i)/\tau_T}(t - t_i + c_T)^{-p_T}\,\varphi_h(\mathbf{x} - \mathbf{x}_i)$, $\varphi_h$ an isotropic Gaussian with one bandwidth $h$ for every magnitude | $(\mu_T, K, \alpha_T, c_T, p_T, \tau_T, h)$, 7 parameters by maximum likelihood with the exact integral over $R$ (erf over the rectangle), $s$ from Smooth | space-time clustering with a generic kernel; ETAS minus Hawkes-Gauss measures what the power-law, magnitude-scaled spatial kernel adds (A3) | rebuilt |
| DeepSTPP | Zhou et al. (2022): transformer encoder of the last 20 events, latent process, closed-form space-time intensity | source config, 3 seeds (1553, 1554, 1555) | best NPP on temporal LL in several datasets (source §4.1) | RunPod retraining (no committed checkpoints), per-event scores |
| AutoSTPP | Zhou and Yu (2024): dual network for the space-time integral and its derivative | source config, 3 seeds; learning-rate check on U1 (above) | best NPP on spatial and total LL on both units (out_metrics.csv) | RunPod: the source's committed checkpoints rescored (U1, U2 source pipeline), retraining on the U2 common set and for the learning-rate check; per-event scores |
| NSTPP | Chen, Amos and Nickel (2021), attentive continuous normalising flow | source config, 3 seeds (0, 1, 2) | flow-based class | fixed published numbers (cost below) |
| SMASH | Li et al. (2023), score-matching generative model, no likelihood | source | CSEP comparison only | fixed published Table 2 |
| DSTPP | Yuan et al. (2023), diffusion generative model, no likelihood | source | CSEP comparison only | fixed published Table 2 |

**Strongest competitors, named before the test window is scored.** Neural: AutoSTPP, the best NPP on total LL on
both units in the source's `out_metrics.csv` (SanJac_10: -5.335 against -5.849 for DeepSTPP and -7.078 for NSTPP;
SCEDC_30: -6.845, -7.488, -9.180), at the learning rate that wins the check. Non-neural: whichever of Smooth,
Separable and Hawkes-Gauss has the higher total LL per event on the validation window (SanJac_10: fitted on
2008-2013, scored on 2014-2015; SCEDC_30: fitted on 1981-2004, scored on 2005-2013), each then refitted on the full
training window.

## Why it is elegant

Claimed pass: the two independent source reviews behind this case (theory-first and evidence-first searches) both
scored 11/14 with the same per-criterion scores; re-checked here against the rubric's anchors with the evidence
relocated in the source and its repository. Changes: none to the scores; three findings from the repository that
touch BASE and COST are added (red flags).

### Scorecard: ETAS on EarthquakeNPP (pass: claimed)

| Code | Score | Evidence |
|---|---|---|
| GOAL | 2 | "Model parameters are typically estimated by maximizing the log-likelihood" (§2.1, Eq. 3); ETAS by EM on that likelihood (§2.2, Eq. 5); judged on "the mean log-likelihood on held-out data" (§4.1, Figs. 2, 3). The problem has no decision cost beyond the forecast, so the log score is the judged metric itself |
| THEORY | 2 | Kernel Eq. 6 "derived from statistical distributions found through decades of observational studies (Utsu and Seki, 1955; Utsu, 1970; Utsu et al., 1995)", a Hawkes branching process (§2.2). Checks on data: Gutenberg-Richter fit to set completeness (App. A.2, Eq. 8, Fig. 6, shown for the White catalog), CSEP consistency tests on held-out days for every dataset (§4.2, Table 2); violated assumptions listed (§2.2) |
| PARAMS | 1 | "k, a, c, ω, τ, d, γ, ρ are the learnable parameters along with the constant background rate μ" (§2.2), each with a meaning; 79,037 training events for ComCat (Table 1). No interval or stability table; App. C refits on the training window alone and reports scores "effectively unchanged", parameters unshown |
| READ | 2 | "several of the learnable parameters have been linked to physical properties of the earthquake rupture process" (§2.2); Action 1 (§5): larger earthquakes "exponentially increase both the rate and spatial extent of subsequent seismicity" |
| BASE | 1 | "The ETAS model consistently achieves the highest temporal log-likelihood, with NPPs performing comparably or, in some cases, marginally better"; "ETAS consistently outperforms all NPPs in spatial log-likelihood" (§4.1). ETAS is one fit with no interval; NPPs have 3 seeds; the only non-neural baseline is a homogeneous Poisson process. The repository's `out_metrics.csv` puts ETAS's total LL 1.07 nats per event above AutoSTPP on SanJac_10 and SCEDC_30, with no interval |
| COST | 1 | Public data and MIT code; conda `environment.yml` pins Python 3.11.11, numpy 1.26.4, torch 2.6.0, but installs `etas @ git+https://github.com/ss15859/etas` at no fixed commit; ETAS fits take 00:32:40 (SanJac) to 13:42:30 (SCEDC_20) on an HPC node and the NPPs run on A100 GPUs, NSTPP for days (Table 5); one command per step, none for the whole |
| UNC | 2 | CSEP tests of 24-hour forecasts from 10,000 simulations per day on the held-out period, $\alpha$ = 0.05 (§4.2, Table 2): ETAS passes 86.6 to 97.6 % of days, with KS statistics of the quantile scores |

Score: 11 / 14 (79 %). Verdict: elegant. Flags: none.
Red flags (found in the repository by this case's screen): (1) the event sets differ between models: ETAS rounds
magnitudes to 0.1 before the cut at $M_c$, the NPP pipeline (`create_dataset.py`) cuts raw magnitudes, so on SCEDC_30
ETAS is scored on 2,063 test events and the NPPs on 1,896 (touches BASE); (2) Table 1 and Table 5 give SanJac 18,664
training and 4,837 test events, the repository file and the stored ETAS outputs 15,217 and 4,399 (Table 6's daily
counts match the file); (3) `out_metrics.csv` holds 43 duplicated rows and four DeepSTPP runs on SCEDC_30, two of
them with seed 1553.
Open checks: parameter intervals (PARAMS), an interval on ETAS minus each competitor and a strong non-neural baseline
(BASE), one pinned command under an hour (COST), the Gutenberg-Richter and completeness checks on these catalogs
(THEORY).

For contrast, AutoSTPP and DeepSTPP on the same rubric score 0 on PARAMS (networks with hidden size 128 and several
layers; weight counts to be logged by the RunPod step) and 0 on READ.

### Path to a verified 14/14

Each criterion's verified score follows from a claim below, by a rule fixed now.

| Code | Evidence that gives 2 in the verified pass | Decided by |
|---|---|---|
| GOAL | EM maximises the training likelihood whose held-out value is judged; the exact training log-likelihood, computed by the case's code at every EM iterate that `invert()` logs (reference magnitude $M_c - \Delta m/2$), forms a non-decreasing sequence, reported with its final value | C1 run log |
| THEORY | completeness and Gutenberg-Richter checks pass on both units, magnitude CSEP test passes on at least 90 % of days on both units, residual KS distance below $1.36/\sqrt{N}$ on U1, isotropy check reported. Expected before the run: 1, since completeness fails on the judged fit's magnitudes (Protocol) | C9, C6, C7 |
| PARAMS | every readable quantity inside its stability bound in the parametric bootstrap on both units (at most 3 of 30 refits failed) and across training windows on SanJac_10 | C8 |
| READ | the table above recomputed from the case's own fits, with the C8 intervals | C8 |
| BASE | ETAS above AutoSTPP and above the strongest non-neural baseline beyond noise on SanJac_10, on paired per-event scores (the unpaired fallback gives at most 1) | C3 |
| COST | `uv sync`, `fetch` and `run --part method` (ETAS fits, the C3 to C5 statistics against the cached NPP per-event scores, the CSEP tests of C6 and C7) complete in under 60 minutes on the 8-core desktop and also with 4 workers (laptop stand-in), dependencies locked, data hashed; otherwise 1 with the gap from the rubric recorded | C11 |
| UNC | on both units, every CSEP pass rate at least 90 % and each test's KS distance below the 95th percentile of its self-consistency distribution; quantile-score histograms saved | C6, C7 |

### Scorecard: ETAS on EarthquakeNPP (pass: verified, independent judge)

The verified pass below is the independent judge's, written on 2026-12-20 after batches E1 and E2 were imported. The judge read files only, applied the pre-set rules, and records stricter or looser readings in (6). Wording and numbers are the judge's, with the edits listed under the section.

I read the files only and ran nothing. The rubric and judge skill are applied as written. The judged object is the nine-parameter ETAS as fitted in the case. Where the README fixed a rule before the run, that rule sets the score, and my stricter readings are in section 6.

**BASE reading of C3.** The README's pre-set rule reads "Verified BASE: match gives 2, inconclusive gives 1, contradicted gives 0 and the gate."
- `results/comparisons.json` `decisions.SanJac_10.decision` is `"inconclusive"`.
- The two one-sided p-values are 0.0001 (AutoSTPP) and 0.1015 (Hawkes-Gauss).
- The Holm thresholds are 0.0125 and 0.025, so the larger p fails by a factor of four.
- `bootstrap.py::holm` implements that rule. So BASE is 1 and the BASE gate stays closed.

#### (1) Scorecard (pass: verified)

| Code | Claimed | Verified | Evidence |
|---|---|---|---|
| GOAL | 2 | 1 | Trained and judged objective are both the point-process log-likelihood.<br>- The pre-set rule needs the exact training log-likelihood to be non-decreasing over EM iterates.<br>- `results/etas_SanJac_10.json` `goal_loglik`: the peak is -68,305.428 at iterate 10 and the final value is -68,305.835, a fall of 0.41 nats.<br>- `etas_SCEDC_30.json` `goal_loglik` rises at every iterate to -87,415.288.<br>- The README's rule-outcome table gives GOAL 1. |
| THEORY | 2 | 1 | `results/theory.json` `THEORY_score` is 1. U1 checks:<br>- Completeness estimate 1.5 against Mc 1.0 (`SanJac_10.completeness.judged_fit_bins.mc_estimate`; the pass flag is false).<br>- Gutenberg-Richter fails: Tinti b is 0.973 at cutoff 1.0 and 1.078 at 1.4, KS p-value 0.0.<br>- Residual KS 0.0177 is below the critical 0.0205 (pass).<br>- Magnitude CSEP pass rate 0.914.<br>- The A5d `csep.magnitude` KS (0.095, still above its 0.053 self-consistency p95) and the El Mayor-Cucapah isotropy result are quoted in the README; the isotropy figure was located in the README only. |
| PARAMS | 1 | 1 | `results/stability.json` `PARAMS_score` is 1.<br>- 9 fitted parameters plus beta against 15,217 U1 training targets (`etas_SanJac_10.json` `n_target_events`).<br>- 0 of 30 refits failed on each unit.<br>- Every width bound is met, but `bootstrap.bounds.background_per_day.within` is false: 1.27 to 1.39 around an estimate of 0.770.<br>- Spread over 5 training windows is within bounds on U1 (`windows.pass` true). |
| READ | 2 | 2 | The rule asks for the table recomputed from the case's own fits with the C8 intervals.<br>- README "The fits read as physical quantities" holds those values and units.<br>- It matches `etas_SanJac_10.json` (`readable`, `beta`) and `stability.json`.<br>- Strict alternative of 1 is in section 6. |
| BASE | 1 | 1 | C3 is inconclusive.<br>- The neural half is clear: ETAS minus retrained AutoSTPP is 1.059 [0.988, 1.123] (`comparisons.json` `decisions.SanJac_10.C3_family.AutoSTPP`).<br>- The non-neural half is open: ETAS minus Hawkes-Gauss is 0.108 [-0.020, 0.272], p 0.101.<br>- The lead over Hawkes-Gauss is stable across block lengths, with p 0.054, 0.108 and 0.082 at 1, 7 and 90 days.<br>- Nothing contradicts ETAS, so no gate. |
| COST | 1 | 2 | On the named CPU (`out/machine.txt`: AMD EPYC 4565P, 16 vCPU), with 4 workers:<br>- `results/metrics_method_w4.json` `wall_seconds` 144.8 s; `out/status_sync` 4 s; `out/status_fetch` 6 s; total about 155 s.<br>- Threads are capped in `src/.../run.py` L16-28 (OMP, MKL and OpenBLAS set to 1, numba threads equal to workers) and L147.<br>- Data are hashed in the README, `uv.lock` is pinned, and the stats re-run takes 12 s (`metrics_stats_w2.json`).<br>- The standing decision (4 threads on a named rented CPU counts as laptop-class) and the pre-set C11 rule give 2. Caveats are in sections 5 and 6. |
| UNC | 2 | 1 | `results/csep.json` pass rates all exceed 90 %, but four KS distances exceed their self-consistency p95 (`ks_below_self_p95` false):<br>- U1 spatial 0.088 against 0.049.<br>- U1 pseudo-likelihood 0.110 against 0.051.<br>- U1 magnitude 0.135 against 0.055.<br>- U2 magnitude 0.262 against 0.151.<br>- The README's UNC rule needs every KS below its p95, and the rubric scores a check that ran and failed as 1. |

#### (2) Score line

- **Claimed:** 11 / 14 = 78.6 % (79 %), elegant.
- **Verified:** 9 / 14 = 64.3 %, band elegant, near its lower edge.
- **Verdict:** elegant, `partly-reproduced`.
- **Flags:** no proxy-optimised flag (GOAL is 1). No BASE gate (BASE is 1).
- **Movement against the claimed pass:** GOAL -1, THEORY -1, UNC -1, COST +1. PARAMS, READ and BASE are unchanged.

#### (3) Contrast rows (verified only)

| Code | ETAS | AutoSTPP, retrained (U1 batch E1, 3 seeds) | Hawkes-Gauss |
|---|---|---|---|
| GOAL | 1 | 2 | 2 |
| THEORY | 1 | 0 | 1 |
| PARAMS | 1 | 0 | 1 |
| READ | 2 | 0 | 1 |
| BASE | 1 | 0 | 1 |
| COST | 2 | 1 | 2 |
| UNC | 1 | 0 | 0 |
| Total | 9 / 14 (64 %) | 3 / 14 (21 %), BASE gate: simplification | 8 / 14 (57 %), partly elegant |

The two contrast columns are scored on the plain rubric, because no pre-set rule covers them. On the same plain reading ETAS's GOAL would be 2, and its total would be 10.

**AutoSTPP evidence:**
- GOAL: the objective is the train NLL, with checkpoints chosen on `val_nll` (`data/npp/out_E1/*/model.json`).
- THEORY and READ: a generic network.
- PARAMS: `n_parameters` is 1,013,821 in `model.json`, against 15,217 targets. The README never reports this count.
- BASE: loses to ETAS by 1.059 [0.988, 1.123], so BASE is 0 and the gate gives "simplification".
- COST: GPU, 9,171 to 9,210 s per config on an A100 with configs run side by side (`results/npp_e1.json`).
- UNC: the case runs no CSEP test or calibration check for it.

**Hawkes-Gauss evidence** (`baselines_SanJac_10.json`):
- It has 7 parameters plus Smooth's k=5 and eps=0.01, with a leave-one-out kernel density background over about 15,000 epicentres.
- Bandwidth is 10^-1.0008 km, one value for every magnitude.
- Fit time is 80 s.
- No parameter intervals or CSEP test were run for it.
- BASE is 1: ETAS matches it within noise. It was compared with ETAS only.

ETAS and Hawkes-Gauss differ by one point in total. The README's lessons agree: "Most of ETAS's lead is the self-excitation fitted by likelihood."

#### (5) Red flags

1. **The 1.06-nat lead over AutoSTPP measures memory length.**
   - The neural models see the last 20 events with no magnitudes.
   - A2: with the last 20 events as history, ETAS falls 1.587 [1.524, 1.654] and ends 0.53 below AutoSTPP (point estimate).
   - A1: dropping magnitude scaling costs only 0.025 [-0.0005, 0.056].
   - The power-law spatial kernel adds about 0.11 over Hawkes-Gauss.
   - This is elegance by omission on the baseline side. The README names it, but the headline gap overstates what the Omori-Utsu and magnitude laws contribute.
2. **An ETAS-family variant beats the judged ETAS beyond noise on U1.**
   - A4: ETAS minus flETAS with smoothed background is -0.096 [-0.117, -0.078] (`ablations.json`).
   - It is outside the pre-set C3 family. On U2 ETAS leads flETAS (0.152 [0.040, 0.454] and 0.087 [0.001, 0.357]).
3. **Estimator bias.**
   - On U1 the refits return a background rate about 1.7 times too high, rho +0.19 and tau about 0.6 times (`stability.json`).
   - 8 of 10 U1 bootstrap intervals exclude the value they were simulated from. Only alpha (barely) and b contain it.
   - The recovery test carries a strict xfail (`tests/test_slow.py` L30-33). The bias is plausibly confounded by the 100-year burn-in (README open check).
4. **Committed-checkpoint issue.**
   - C2a's per-seed tolerance misses on all six per-seed runs (`npp.json` `C2a_AutoSTPP`, every `match` false).
   - U1 seed 1554 gives 1.0702 against 1.0494 published, so the published per-seed numbers come from runs nobody can identify.
   - The decisive arm is the retrained one, trained under torch 2.6 and 2 OMP threads with configs side by side, and checked only by 3-seed means within ±0.10.
   - The learning-rate check used one seed and three rates.
5. **Binning and completeness.**
   - Half-up rounding gives uneven magnitude bins, and the lowest bin is half full. The b-value is 0.973 binned against 1.068 raw (1.077 at dm 0.01, `ablations.json` A5d).
   - The judged-fit completeness test fails. These shifts reach the magnitude CSEP test.
6. **Block-bootstrap coverage test fails its target.**
   - 454 of 500 AR(1) replications cover 0, against a planned 93 to 97 % (`tests/test_estimators.py` L140-142, xfail).
   - Intervals read about 4 points liberal; widening them leaves C3 inconclusive.
   - The bootstrap conditions on one fitted ETAS and carries no parameter-estimation variance.
7. **Timing caveats.**
   - The 8-worker run took 438 s and the 4-worker run 114 s of stage A (421 s against 114 s), and the README says the cause is open.
   - `pod/run_on_pod.sh` ran the smoke part first, and numba kernels use `cache=True`, so the timed runs were warm.
   - The 2.6 minutes covers fits and statistics against cached NPP scores in the gitignored `data/scores/`. Rebuilding the AutoSTPP half takes GPU time (about 157 minutes on one A100 for batch E1, about 22 USD for the case).
8. **CSEP simulator.** It is the case's own re-implementation (uniform background, outside events dropped).
   - The source-style rerun gives the same reading (`ablations.json` `csep_source_style_SanJac_10`: KS 0.080, 0.114 and 0.137 above their p95, number KS inside).
   - The number-test KS depends on the quantile convention: 0.032 with delta2 against 0.144 with delta1.
9. **Leakage, cherry-picking, weak baselines.** I found no leakage.
   - The split is time-ordered, ETAS has no look-ahead test failure, and C3 is fixed on U1 before the run.
   - Hawkes-Gauss was added at independent review and chosen on the validation window.
   - The non-neural set was tuned on one Hawkes-Gauss variant only.

#### (6) Alternative readings (stricter or looser than the pre-set rules)

| Reading | Change | Total |
|---|---|---|
| A. Pre-set rules (headline) | none | 9 / 14 = 64 %, elegant |
| B. Strict READ | READ 2 to 1: the background, rho and tau estimates are offset by the estimator bias, and b depends on rounding | 8 / 14 = 57 % |
| C. Strict COST | COST 2 to 1: the AutoSTPP half of C3 needs a GPU, the second-pod timing is unarchived, and the 8-worker anomaly is open | 8 / 14 = 57 % |
| D. B and C together | READ 1 and COST 1 | 7 / 14 = 50 %, partly elegant |
| E. Plain GOAL | GOAL 2: objective equals judged score, and the EM dip is 2.7e-5 per training target | 10 / 14 = 71 %, elegant |
| F. flETAS counted as a reasonable alternative | BASE 0 on U1 (-0.096 [-0.117, -0.078]): BASE gate, verdict "simplification" | 8 / 14 = 57 % by sum, verdict simplification |
| G. U2 counted in BASE | BASE 2: U2's Holm family matches (AutoSTPP 1.045 [0.735, 1.168], Hawkes-Gauss 0.152 [0.085, 0.187]) | 10 / 14 = 71 %. The README places U2 outside the decision, so I leave it out of the headline. |

#### (7) Open checks that would move a score

1. **Bootstrap without burn-in or a bias-corrected fit.** If the intervals bracket the estimates and the background bound passes on both units, PARAMS goes 1 to 2 (+1) and strict READ goes 1 to 2.
2. **Hawkes-Gauss on WHITE_06 (24,080 test events) or a longer test window.** The standard error is 0.083 against a 0.108 gap. An interval above 0 gives BASE 1 to 2 (+1). A reversal gives BASE 1 to 0 and a gate.
3. **Place flETAS in the non-neural family, or fix the family in advance.** This decides reading F (BASE 1 to 0, gate).
4. **Make the EM objective consistent with the scored model.** The case's candidate causes are the pair cutoff and the plane-normalised kernel. A non-decreasing U1 sequence gives GOAL 1 to 2 (+1).
5. **Archive the cold 4-worker timing.** Clear the numba cache, keep the second pod's 126 s file (now `results/metrics_method_w4_pod2.json` and `results/machine_pod2.txt`), and either ship the NPP scores or time a CPU test-only pass of the committed checkpoints (that arm gives [0.983, 1.126]). If the whole key-claim path stays under an hour, strict COST goes 1 to 2 (+1). Otherwise the pre-set COST of 2 stands.
6. **Re-run the four failing CSEP KS distances after fixing completeness.** This means dm 0.01 on U1 and a corrected Mc on U2. UNC goes 1 to 2 (+1) only if all KS fall below p95, and the U1 magnitude KS at 0.095 against 0.053 suggests it stays above p95.
7. **THEORY.** Completeness passes at dm 0.01 on U1 (p 0.73), but Gutenberg-Richter, the U2 completeness (3.3), and the U1 and U2 CSEP magnitude tests still fail. THEORY stays at 1 unless the three U1 and U2 failures are all resolved.
8. **Give the NPPs magnitudes and a long history.** If a stronger neural arm narrows the 1.06 gap, it shrinks the case for the physics-based structure but leaves the pre-set BASE of 1 unchanged.

Scope of the judge: files only, with no rerun; commit 3684da3 was left unchecked against the files. Rows 21 to 23 of the judge's spot-check were unlocated when the judge read the case; the case now holds those files (see the line below).

Edits to the judge's text for the repo writing rules: six phrases rewritten without negation ("gate does not trigger", "non-neural half is not", "was not compared", "was not tuned beyond", "do not adopt", "will not"), one phrase on the isotropy figure's location, the judge's closing "Skipped" paragraph restated as a scope line, and one pointer added to open check 5. The judge's section (4) spot-check stays in the judge's file; its rows 20 to 23 are fixed in the write-up (GOAL wording, the second pod's timing and slow-test files under `results/`, the retrained arm's standard error).

## Results

Targets and tolerances were fixed here before any model was fitted. The CPU part ran on 2026-12-17 on a rented
RunPod CPU pod (16 vCPU AMD EPYC 4565P, 125 GB) and GPU batch A on an NVIDIA L40S pod (90 minutes, 1.19 USD); the
cells below come from `results/` (`npp.json` and `comparisons.json` after `import_npp` and `run --part stats`).
Batch B (NVIDIA A100-SXM4-80GB, 253 minutes, 9.24 USD) trained AutoSTPP on U2's common set (C4, C5's U2 report).
Batch D (184.6 minutes, 4.28 USD) gave no usable model; batches E2 and E1 ran the retrained configs side by side on
one A100 each. E1 (SanJac_10, 157 minutes of job time) retrained the three U1 AutoSTPP seeds and ran the learning-rate
check; its seven configs all ended with exit 0 and a passing checkpoint check (`results/npp_e1.json`). The check's
winner is 0.004 (lowest `val_nll`), so batch C is not needed and C3's AutoSTPP arm is the retrained source configs
(`results/npp.json`, `C3_AutoSTPP_arm`, complete). No cell below waits for a pod run.

**Evaluation units.**

| Unit | Catalog | Region | $M_c$ | Windows (auxiliary / training / test) | Training targets | Test events | Test days | Role |
|---|---|---|---|---|---|---|---|---|
| U1 SanJac_10 | QTM (Ross et al. 2019), San Jacinto | 33-34° N, 117-116° W, 10,306 km² | 1.0 | 2008 / 2009-2015 / 2016-2017 | 15,217 | 4,399 | 731 | key unit |
| U2 SCEDC_30 | SCSN catalog | 32-37° N, 122-114° W, 406,964 km² | 3.0 | 1981-1984 / 1985-2013 / 2014-2019 | 11,153 | 2,063 | 2,191 | replication |

Training includes the source's validation window, as the source does for ETAS (§4.1); the NPPs use it for checkpoint
selection. Event sets follow ETAS's convention (inside or on $R$, magnitude rounded half up to 0.1, at least $M_c$) for
every model in C3 to C5.

**Claims.**
- **C1, ETAS rebuilt.** With the source's configuration and etas 4.1.0 (whose changelog states inversion results equal
  to the earlier version to about $10^{-5}$), the test-window scores and parameters equal the source's stored outputs:
  SanJac_10 $\overline{\mathrm{TLL}}$ = 1.1325, $\overline{\mathrm{SLL}}$ = -5.3981; SCEDC_30 1.8403, -7.6206
  (`ll_scores.json`); per-event values in `augmented_catalog.csv`; parameters in `parameters_0.json`. C1 keeps the
  source's scoring convention (parameters as fitted, reference magnitude $M_c$ in `etas.evaluation`). The Poisson
  baseline: SanJac_10 0.7939, -9.2405; SCEDC_30 -1.0644, -12.9165.
- **C2, the neural baselines rebuilt** (RunPod step; numbers from `out_metrics.csv`, the numbers behind Figs. 2 and 3,
  as TLL / SLL). **C2a, AutoSTPP**: the source's own trained models, committed in the AutoSTPP fork as
  `output_data/{SanJac_10,SCEDC_30}_autoint_stpp_seed_{1553,1554,1555}/best.ckpt`, scored in a test-only pass, give
  per-seed TLL and SLL within 0.001 of `out_metrics.csv` (3-seed means: SanJac_10 1.0619 / -6.3966; SCEDC_30
  1.3741 / -8.2186). If they differ, the difference is reported, C2 counts as missed, and AutoSTPP is retrained with
  the source pipeline (RunPod batch D), its 3-seed means reported against ±max(0.10, 2 × published seed SD).
  **C2b, DeepSTPP** (no committed checkpoints): retrained with the source pipeline, it reaches the source's 3-seed
  means: SanJac_10 1.0819 / -6.9303; SCEDC_30 1.3562 / -8.8446 (four runs). If DeepSTPP falls short, C3 to C5 compare
  ETAS with a weaker DeepSTPP than the source's, and the write-up says so.
- **C3, key claim: ETAS beats the strongest neural and the strongest non-neural model on held-out log-likelihood,
  on SanJac_10.** Source: "none of the five NPPs tested outperform ETAS" (abstract); from `out_metrics.csv`, total LL
  -4.266 for ETAS against -5.335 for AutoSTPP, an information gain of 1.069 nats per event. The AutoSTPP arm is the
  three committed models when the learning rate 0.004 wins the check and C2a matches; the three seeds at the winning
  rate when another rate wins (RunPod batches B and C); the retrained models of batch D when 0.004 wins and C2a
  misses. The ETAS arm is the judged ETAS (Protocol: the same fit, rewritten for the evaluation's reference
  magnitude).
- **C4, the same on SCEDC_30** (replication; reported, outside the BASE decision because its power is low, see below).
  From `out_metrics.csv`: -5.780 against -6.845, a gain of 1.064, on test sets of 2,063 and 1,896 events.
- **C5, the components** (source §4.1): ETAS's spatial LL exceeds every NPP's ("consistently outperforms"); on
  temporal LL the NPPs are "comparable or, in some cases, marginally better". Published gaps (ETAS minus NPP,
  `out_metrics.csv`), SanJac_10 temporal: NSTPP 0.0007, DeepSTPP 0.051, AutoSTPP 0.071; spatial: AutoSTPP 0.999.
- **C6, CSEP consistency on SanJac_10** (Table 2, QTM_SanJac, ETAS row): pass rates number 95.4 %, spatial 91.7 %,
  pseudo-likelihood 96.6 %, magnitude 94.8 %; KS 0.151, 0.095, 0.123, 0.076. Fixed references from the same row:
  SMASH 81.7, 55.6, 53.4 %; DSTPP 85.7, 85.7, 85.3 %.
- **C7, CSEP consistency on SCEDC_30** (the case's own; Table 2's SCEDC row is SCEDC_20 at $M_c$ 2.0, per
  `run_pycsep_tests.py`, with ETAS at 92.6, 88.3, 95.9, 90.0 %).
- **C8, stable parameters** (the case's own; decides PARAMS). Context: in synthetic recovery "a, c, ω, τ and γ are
  accurately inverted, while μ, k0, d and ρ tend to be overestimated" (Mizrahi et al. 2021, §4.3, Fig. 3); with a
  longer training period μ falls by more than its 95 % synthetic-test interval and τ rises within it (§6.3, Fig. 6).
- **C9, the assumptions hold on these catalogs** (the case's own; decides THEORY with C6 and C7). Expected before the
  run: the completeness check fails on both units with the judged fit's magnitudes (Protocol), so THEORY is expected
  at 1.
- **C10, a training-only fit changes nothing** (App. C): ETAS fitted without the validation window scores
  "effectively unchanged".
- **C11, one command, under an hour** (the case's own; decides COST): `run --part method` carries the key claim; the
  long parts (`--part theory`, `--part stability`, `--part ablations`) run as separate steps with their own times.

**Statistics and how events are combined.**
- Per-event scores $\ell_i = \mathrm{LL}_i$ (and its two components) for every arm on the common event set. For the
  neural models, $\ell_i$ is the mean over the three seeds of the per-event score (the expected score of a seed drawn
  at random); per-seed results are reported beside it. Events are paired by origin time; the one SanJac test event
  outside $R$ (2016-03-23, M 1.32), which the NPP pipeline keeps, is left out of the pairing.
- Day sums: an event belongs to the UTC day of its origin time; for a comparison of ETAS with arm $k$ over the test
  days $d = 1, \dots, D$, $S_d = \sum_{i \in d}(\ell_i^{\mathrm{ETAS}} - \ell_i^{k})$ and $n_d$ the number of events,
  $$\Delta_k = \frac{\sum_d S_d}{\sum_d n_d},$$
  the information gain per event of ETAS over $k$ (nats per event).
- Uncertainty: circular moving-block bootstrap over test days (Kunsch 1989; Politis and Romano 1992), blocks of 30
  consecutive days, which keeps an aftershock sequence and its days together, 10,000 resamples of $\lceil D/30\rceil$
  blocks, $\Delta_k^* = \sum S^*/\sum n^*$, percentile intervals. Sensitivity: blocks of 1, 7 and 90 days.
- C3: family of two comparisons on SanJac_10, $k \in$ {AutoSTPP, strongest non-neural}, Holm's procedure on one-sided
  bootstrap p-values $p_k = (1 + \#\{\Delta^*_k \le 0\})/(B + 1)$ computed on shared resamples ($B$ = 10,000).
  **Match**: the smaller $p \le 0.0125$ and the larger $p \le 0.025$, which is the 97.5 % and then the 95 % two-sided
  percentile interval above 0. **Contradicted**: either two-sided 95 % interval lies below 0. **Inconclusive**:
  otherwise, whatever the sign of the point estimates. Verified BASE: match gives 2, inconclusive gives 1,
  contradicted gives 0 and the gate.
- C5: on SanJac_10, the 95 % intervals (30-day blocks) of $\Delta$ on SLL and on TLL against DeepSTPP and AutoSTPP;
  NSTPP, which has no per-event scores, through the unpaired fallback below. U2's point estimates and intervals are
  reported outside the verdict, as C4: their power is low (30-day block SE of ETAS minus Poisson: SLL 0.19 on U1 and
  1.01 on U2, TLL 0.16 and 1.19, so the published U2 SLL gaps of 0.60 and 1.22 would give intervals above 0 with
  probability about 0.09 and 0.23).
- Power, from the screen: on the source's stored per-event scores, the 30-day block standard error of ETAS minus
  Poisson is 0.318 nats per event on SanJac_10 (0.064 if events were independent). Taking that as the noise of ETAS
  minus AutoSTPP, an upper-end guess since AutoSTPP's scores track ETAS's more closely than a flat Poisson rate does,
  the published gap of 1.069 is 3.4 standard errors: power about 0.87 at the first Holm step, 0.92 at the second. On
  SCEDC_30 the same standard error is 2.195 (ten Ridgecrest days hold 50 % of the test events and 73 % of ETAS's gain
  over Poisson), so the gap of 1.064 is 0.5 standard errors and C4 is expected to be inconclusive.
- Power at the second Holm step for a standard error of 0.25 / 0.318 / 0.40 / 0.50 nats per event: 0.99 / 0.92 /
  0.76 / 0.57. The independent review's proxy (ETAS minus a quick smoothed-density model) gives a 30-day block SE of
  0.265 on U1, against 0.31 for ETAS minus Poisson.
- Fallback without the RunPod step: $\Delta_k$ against the published 3-seed mean, with the block-bootstrap interval of
  ETAS's own mean (30-day blocks: 0.398 on SanJac_10); the published gap is 2.7 such standard errors. This interval is
  unpaired, the write-up labels it so, the verified BASE is at most 1, and the status can be at most
  `partly-reproduced`.

| Claim | Metric | Source's claim | Reproduced | Tolerance (match when) | Match |
|---|---|---|---|---|---|
| C1a | $\overline{\mathrm{TLL}}$, $\overline{\mathrm{SLL}}$ of ETAS, U1 and U2 | 1.1325, -5.3981; 1.8403, -7.6206 (`ll_scores.json`) | 1.1325, -5.3981; 1.8403, -7.6206; per event, largest difference 4e-5 and correlation with `augmented_catalog.csv` above 0.999999 | each within ±0.01; per-event LL correlation with `augmented_catalog.csv` at least 0.999 | yes |
| C1b | ETAS parameters, U1 and U2 | `parameters_0.json` (e.g. U1 $a$ = 1.256, $\log_{10} c$ = -4.389, $\gamma$ = 0.834) | every parameter within 4e-6 (U1) and 2e-5 (U2); 23 and 19 EM iterations, as the source | each within ±0.02 on its fitted scale ($\log_{10}$ for $\mu, k_0, c, \tau, d$) | yes |
| C1c | Poisson $\overline{\mathrm{TLL}}$, $\overline{\mathrm{SLL}}$ | 0.7939, -9.2405; -1.0644, -12.9165 | 0.7939, -9.2405; -1.0644, -12.9165 | each within ±0.005 | yes |
| C2a | per-seed TLL, SLL of AutoSTPP's committed checkpoints, test-only pass, U1 and U2 | `out_metrics.csv` (seeds 1553, 1554, 1555) | U1 seeds 1553, 1554, 1555: TLL 1.0703, 1.0702, 1.0689 (published 1.0700, 1.0494, 1.0662), SLL -6.3949, -6.3940, -6.3894 (-6.3888, -6.4001, -6.4008); U2 TLL 1.3674, 1.3761, 1.3333 (1.3211, 1.3762, 1.4250), SLL -8.2282, -8.2309, -8.2002 (-8.2012, -8.2294, -8.2253). U1 3-seed means 1.0698 / -6.3928 against 1.0619 / -6.3966. All nine `ckpt_check` pass (committed `best.ckpt` tested, unchanged) | each within ±0.001 | no: 10 of 12 values outside ±0.001 (largest gaps 0.021 on U1, 0.092 on U2). Retrained by the source pipeline, as the rule then asks (batch E2, U2, 1,896 events): seeds 1553, 1554, 1555 TLL 1.3645, 1.3488, 1.4249, SLL -8.2223, -8.1996, -8.2186; 3-seed means 1.3794 / -8.2135 against 1.3741 / -8.2186, within ±0.104 / ±0.10 (match). U1 retrained (batch E1, 4,399 events paired): seeds 1553, 1554, 1555 TLL 1.0708, 1.0697, 1.0685, SLL -6.3866, -6.3842, -6.4055; 3-seed means 1.0697 / -6.3921 against 1.0619 / -6.3966, within ±0.10 / ±0.10 (match). Per seed, none of the six U1 and U2 retrained seeds sits within ±0.001 of its published TLL and SLL together (largest gaps 0.020 on U1 seed 1554, 0.043 on U2 seed 1553), so C2a's per-seed tolerance misses and the 3-seed rule after a miss matches on both units (`results/npp_e1.json`) |
| C2b | 3-seed means of DeepSTPP retrained, source pipeline, U1 and U2 | `out_metrics.csv` (above) | U1 1.0896 / -6.9336 against 1.0819 / -6.9303; U2 1.2533 / -8.8565 against 1.3562 / -8.8446 | each within ±max(0.10, 2 × published seed SD) | yes (U2 TLL inside its tolerance of 0.454, which the four published runs widen) |
| C3 (key) | $\Delta$ vs AutoSTPP and vs strongest non-neural, total LL, U1 | ETAS -4.266, AutoSTPP -5.335 (`out_metrics.csv`); abstract | strongest non-neural on validation: Hawkes-Gauss; ETAS minus Hawkes-Gauss 0.108 nats per event, 95 % interval [-0.020, 0.272], one-sided $p$ = 0.101 (1-, 7-, 90-day blocks: 0.054, 0.108, 0.082). AutoSTPP, the arm C3's rule selects (0.004 wins the check, C2a misses: the retrained source configs of batch E1, 3 seeds), paired: 1.059 [0.988, 1.123], $p$ = 0.0001 (1-, 7-, 90-day blocks: [0.996, 1.121], [0.998, 1.116], [0.971, 1.140]). The committed checkpoints, kept beside it, give 1.060 [0.983, 1.126] | Holm on one-sided bootstrap p-values: smaller $p \le 0.0125$ and larger $p \le 0.025$ | no: inconclusive. The larger $p$ is 0.101, the Hawkes-Gauss arm's, with either AutoSTPP arm |
| C4 | the same, U2 | -5.780 against -6.845 (different event sets) | on the common set (2,063 events), paired: ETAS minus AutoSTPP (batch B, 3 seeds) 1.045 [0.735, 1.168], $p$ = 0.0001; minus Hawkes-Gauss 0.152 [0.085, 0.187], $p$ = 0.0001; minus DeepSTPP 1.782 [1.254, 2.248]. Holm on U2's family: match | point estimates above 0 and no interval below 0 (reported; outside the BASE decision) | yes |
| C5 | $\Delta$ on SLL and on TLL vs each NPP, U1 (U2 reported outside the verdict) | spatial: ETAS ahead of all; temporal: comparable (§4.1) | paired on U1, AutoSTPP as retrained in batch E1: SLL gaps AutoSTPP 0.995 [0.924, 1.072], DeepSTPP 1.537 [1.351, 1.705]; TLL gaps 0.064 [0.019, 0.124], 0.044 [0.016, 0.070]. NSTPP, unpaired: SLL 2.813 [2.414, 3.163], TLL 0.002 [-0.386, 0.474]. U2, paired: AutoSTPP SLL 0.607 [0.533, 0.773], TLL 0.438 [0.090, 0.609]; DeepSTPP SLL 1.238 [1.132, 1.431], TLL 0.543 [0.025, 0.968] | on U1, SLL intervals above 0 and no TLL interval below 0 for DeepSTPP and AutoSTPP; NSTPP through the unpaired fallback | yes, on the arm C3's rule selects (the committed checkpoints give the same reading: SLL 0.996 [0.927, 1.071], TLL 0.064 [0.016, 0.128]) |
| C6 | CSEP pass rates and KS, ETAS, U1 | 95.4, 91.7, 96.6, 94.8 %; 0.151, 0.095, 0.123, 0.076 (Table 2) | 95.2, 94.3, 97.4, 91.4 %; 0.032, 0.088, 0.110, 0.135 (number KS 0.144 with $\delta_1$ in place of $\delta_2$) | each pass rate within ±5 points; each KS within ±0.05 | no: every pass rate within 3.4 points; the number and magnitude KS outside ±0.05 |
| C7 | CSEP pass rates and KS, ETAS, U2 | case's own (SCEDC_20 row: 92.6, 88.3, 95.9, 90.0 %) | 99.2, 98.5, 95.2, 91.4 %; KS 0.491, 0.114, 0.429, 0.262 against self-consistency 95th percentiles 0.525, 0.143, 0.539, 0.151 | each pass rate at least 90 % and each KS below the 95th percentile of its self-consistency distribution | no: the magnitude KS lies above its 95th percentile |
| C8 | 90 % parametric-bootstrap intervals (30 refits per unit) and spread over 5 training windows | case's own; Mizrahi et al. Fig. 3 and Fig. 6 | 0 of 30 refits failed per unit; every width bound met; background per day 1.27 to 1.39 around 0.770 (U1) and 0.122 to 0.133 around 0.102 (U2); spread over training windows within every bound on both units | every bound in the stability table under Protocol; at most 3 of 30 refits failed | no: the background interval lies outside ±20 % of the estimate on both units (estimator bias, Limits) |
| C9 | completeness, Gutenberg-Richter, residual and isotropy diagnostics | App. A.2 (White only) | completeness 1.5 (U1) and 3.3 (U2) on the judged fit's bins (integer-rounded 1.1 and 3.1; 1.00 on U1's magnitudes at $\Delta m$ 0.01); Gutenberg-Richter fails on U1 ($b$ 0.97 at $M_c$ against 1.08 at 1.4) and passes on U2; magnitude CSEP pass 91.4 % on both; residual KS 0.0177 against 0.0205 on U1 (pass), 0.080 against 0.030 on U2; isotropy: El Mayor-Cucapah (M 7.2, U2) elongated beyond 98 % of the simulated sets, the 19 other events within | rules under Protocol (expected: completeness fails) | rule outcome 1, as expected |
| C10 | change of $\overline{\mathrm{TLL}}$, $\overline{\mathrm{SLL}}$ when fitted on training only | "effectively unchanged" (App. C, Figs. 9, 10) | U1: +0.004, -0.024; U2: -0.0005, -0.0053 | both within ±0.05, U1 and U2 | yes |
| C11 | wall time of `uv sync`, `fetch` and `run --part method` on the 8-core desktop, with 8 workers and with 4 | ETAS 00:32:40 and 00:42:25 per fit on HPC (Table 5) | on the CPU pod (16 vCPU AMD EPYC 4565P): `uv sync` 4 s, `fetch` 6 s, `run --part method` 145 s with 4 workers (2.6 minutes in all) and 438 s with 8 | under 60 minutes in total, in both | yes, on the pod |

Verdict rule: `reproduced` when C1, C2, C3, C5 and C6 match; `partly-reproduced` when C3 is inconclusive (either sign
of the point estimates), or when C3 matches and any of these holds: C1, C2, C5 or C6 misses, or the RunPod step is
absent; `not-reproduced` when C3 is contradicted.

**Where the verdict stands with every batch imported.** The status is `partly-reproduced`, as the CPU run and batch A
already implied. C2 reads: C2a's per-seed tolerance (±0.001) misses on the committed checkpoints and on the retrained
seeds of both units, so C2a counts as missed by its pre-set wording; the retrained 3-seed means match the published
means within the rule that follows a miss
(U1 1.0697 / -6.3921 against 1.0619 / -6.3966; U2 1.3794 / -8.2135 against 1.3741 / -8.2186); C2b matches. The
learning-rate check (`val_nll` 6.147 at 0.001, 6.095 at 0.004, 6.277 at 0.01, seed 1553 of batch E1) is won by the
source's 0.004, 0.052 below the runner-up, so batch C stays unrun. By the plan's rule (0.004 wins, C2a misses) C3's
AutoSTPP arm is the three retrained source configs of batch E1: ETAS leads by 1.059 nats per event, 95 % interval
[0.988, 1.123], $p$ = 0.0001, which clears both Holm thresholds. C3's non-neural arm (Hawkes-Gauss, 0.108 [-0.020,
0.272], $p$ = 0.101) misses the larger threshold of 0.025, so C3 is inconclusive and cannot match; `not-reproduced`
would need the AutoSTPP arm's paired interval below 0, which it lies far above. The verdict rule gives
`partly-reproduced`, unchanged by batches E1 and E2. The AutoSTPP arm and C5 carry no provisional label any longer.

**GOAL evidence.** The exact training log-likelihood at each EM iterate (the case's code, pair cutoff included,
reference magnitude $M_c - \Delta m/2$) rises at every one of U2's 19 iterates (final -87,415.288). On U1 it rises
to iterate 10 (-68,305.428), then over the 13 later iterates falls at 11 and rises at 2 (+0.0013 at iterate 20, +0.0033
at iterate 23), a net drop of 0.407 nats (2.7e-5 per training target; final -68,305.835; `etas_SanJac_10.json`,
`goal_loglik`). The pre-declared rule (non-decreasing) holds on U2 and fails on U1. Likely cause, read
from `etas/inversion.py` and untested: the M step pairs a Poisson count term over each source's window with a time
density normalised over $[0, \infty)$, so it maximises the expected complete-data log-likelihood plus
$\sum_i \hat l_i \log F_i(\theta)$, with $F_i$ the share of source $i$'s time kernel inside its window, and EM's
monotonicity is lost.

**Rule outcomes for the verified pass** (by the rules of "Path to a verified 14/14"; the verified scorecard is the
judge's):

| Code | Rule outcome | From |
|---|---|---|
| GOAL | 1: the training log-likelihood falls by 0.41 nats over U1's last 11 EM iterates | GOAL evidence above |
| THEORY | 1: completeness fails on both units, Gutenberg-Richter on U1 | C9 |
| PARAMS | 1: the background interval lies outside ±20 % on both units; every width bound and the window spread met | C8 |
| READ | 2: the readable table recomputed from the case's fits, with the C8 intervals | The elegant solution |
| BASE | 1: C3 inconclusive (0 if the paired AutoSTPP interval lies below 0; the retrained arm's lies at 0.988 to 1.123) | C3 |
| COST | 2: `uv sync`, `fetch` and `run --part method` in 2.6 minutes on 4 workers of a rented CPU (the stand-in for a laptop CPU), lock file and hashed data | C11 |
| UNC | 1: every pass rate at least 90 % on both units; four KS distances above their self-consistency 95th percentiles (U1 spatial, pseudo-likelihood and magnitude; U2 magnitude) | C6, C7 |

**Ablation results** (`results/ablations/`, `results/npp.json`). $\Delta$ is ETAS minus the arm on total LL, nats per
event, 30-day blocks, 95 % intervals, paired over the same events; the NPP arms are batch A's (AutoSTPP's committed
checkpoints, DeepSTPP retrained).

| # | U1 SanJac_10 | U2 SCEDC_30 | Reading |
|---|---|---|---|
| A0 | C3's Hawkes-Gauss $p$: 0.054, 0.108, 0.101, 0.082 for blocks of 1, 7, 30, 90 days; AutoSTPP intervals (retrained arm) [0.996, 1.121] to [0.971, 1.140] | | C3's decision is the same at every block length |
| A1 | main minus no magnitude scaling 0.025 [-0.000, 0.056]; without it ETAS still leads AutoSTPP by 1.035 [0.972, 1.097] and DeepSTPP by 1.556 [1.323, 1.752] | 0.085 [0.012, 0.117]; leads DeepSTPP by 1.697 [1.230, 2.200] | magnitude scaling carries 0.025 of U1's 1.060-nat lead over AutoSTPP (A1 pairs with batch A's committed checkpoints; the retrained arm's lead is 1.059) |
| A2 | history cut to the last 20 events: 1.587 [1.524, 1.654]; to the last 30 days: 0.649 [0.533, 0.767]. With 20 events of history ETAS sits 0.53 below AutoSTPP (point estimate, 1.059 - 1.587 with the retrained arm; 0.527 with the committed checkpoints) | 1.241 [1.040, 1.317]; 0.523 [0.234, 1.260] | long memory carries the lead |
| A3 | ETAS minus Hawkes-Gauss 0.108 [-0.020, 0.272]; Hawkes-Gauss minus Separable 2.634; Separable minus Smooth 0.360 | 0.152 [0.085, 0.187]; 4.002; 2.978 | spatial clustering of any shape carries most of the lead over long-term models; the power-law kernel adds 0.11 to 0.15 |
| A4 | main minus flETAS 0.002 [0.001, 0.003]; minus flETAS with the smoothed background -0.096 [-0.117, -0.078] | 0.152 [0.040, 0.454]; 0.087 [0.001, 0.357] | a smoothed, non-stationary background gains 0.10 on U1 and loses on U2 |
| A5 | (a) judged minus source convention 0.002 [-0.001, 0.007]; (b) judged minus kernel normalised over $R$ -0.006 [-0.008, -0.004]; (d) $\Delta m$ 0.01: means within 0.0004, magnitude-test KS 0.095 (0.135 in the main run); (e) integer rounding 0.0001 [-0.0002, 0.0004] | (a) 0.001 [-0.022, 0.012]; (b) -0.002 [-0.004, -0.001]; (c) on the NPP pipeline's 1,896 events, against its own runs: AutoSTPP 1.047 [0.681, 1.192], DeepSTPP 1.790 [1.156, 2.033]; (e) 0.000 | conventions move scores by less than 0.01; the published U2 gap (1.064) holds on matched events |
| A6 | $M_c$ 1.2: $b$ 1.05, $\alpha$ 0.82, $\eta$ 0.89, $p$ 0.81; $M_c$ 1.5: 1.04, 0.80, 0.86, 0.81 (main: 0.97, 0.86, 0.91, 0.82) | $M_c$ 3.3: 1.02, 1.13, 0.89, 0.99 (main: 1.03, 1.06, 0.91, 0.98) | $b$ rises by 0.07 above U1's $M_c$; the others move by 0.07 at most |
| A7 | C10: TLL +0.004, SLL -0.024 | -0.0005, -0.005 | |
| A8 | on WHITE_06, the third unit (24,080 test events; fit 510 s): AutoSTPP 1.233 [1.179, 1.280] (TLL 0.164, SLL 1.070), DeepSTPP 1.470 [1.352, 1.571] (TLL 0.012 [-0.024, 0.037], SLL 1.458); published gaps 1.150 and 1.486 | | the lead over both NPPs holds on a third catalog |
| A9 | $n$ from $10^5$ to $10^7$, five seeds: mean nll spread below $2 \times 10^{-7}$ | the same | the random integral table moves nothing |

## Reproduction

Status: CPU part run; GPU batches A, B, D, E2 and E1 run and imported; batch C not needed. Axel's order of 2026-12-17 moves all compute of this case to RunPod: the CPU
part ran on a rented CPU pod (`pod/run_on_pod.sh`; cpu5c, 16 vCPU AMD EPYC 4565P, 125 GB; 49.6 minutes, 0.46 USD) on
2026-12-17, and `method`, `theory`, `stability` and `ablations` finished (outputs in `results/`). Its slow tests
failed and A8 (WHITE_06) stopped on a column name; after the fixes under Implementation notes, a second CPU pod
(61.9 minutes, 0.58 USD) ran `method` again with identical results, the ablations with A8, and the slow tests (3
passed, 1 xfailed as recorded). The neural baselines run on GPU pods launched by the Lead through
the cloud-ops role (GPU spend approved by Axel with a total cap of 50 USD for this project): batch A finished
(NVIDIA L40S, 90 minutes, 1.19 USD; 23 configs, all exit 0) and is imported. Batch B (NVIDIA A100-SXM4-80GB, 253
minutes, 9.24 USD) trained AutoSTPP on U2's common set in 4,974 to 5,041 s per seed and is imported; its
learning-rate configs were stopped at start, since none could finish before the batch deadline (`B/out/MISSING.txt`),
and moved to batch E1. Batch D (AutoSTPP retrained on the six source configs, which the plan calls for since C2a
misses; A100-SXM4-80GB, 184.6 minutes, 4.28 USD) finished no config: SanJac_10 seeds 1553 and 1554 hit the 90-minute
limit (best epochs 47 and 72 of 100, no scores), and the other four were stopped at start (`D/out/MISSING.txt`).
Its six configs moved to E1 (SanJac_10, all three seeds) and E2 (SCEDC_30). E2 ran the three SCEDC_30 configs side
by side (A100-SXM4-80GB, 62.6 minutes, 2.29 USD; 3,417 to 3,432 s each, both smoke configs and every checkpoint check
passed) and is imported. E1 (SanJac_10; A100-SXM4-80GB, archive file times 18:02 to 20:39 on 2026-12-17, 157 minutes)
ran the two smoke configs, then the three U1 AutoSTPP seeds and the learning-rate configs at 0.001 and 0.01 side by
side: 9,171 to 9,210 s per config, all seven configs exit 0 and every checkpoint check passed (`out_E1/status.txt`,
`results/npp_e1.json`). Its `lr_check.json` names 0.004 the winner, so batch C was never launched. E1 is imported:
`import_npp` selected C3's AutoSTPP arm by the plan's rule (0.004 wins, C2a misses: the retrained source configs of
E1), and `run --part stats` recomputed C3 to C5 (`results/comparisons.json`, `results/npp.json`).

Spend (RunPod figures recorded in this README): CPU pods 0.46 and 0.58 USD, batch A 1.19, B 9.24, D 4.28, E2 2.29,
18.04 USD in all. E1 ran on a community A100 SXM at 1.39 USD per hour; the Lead's spend monitor recorded 4.1 USD for
it when it ended (2026-12-17 20:55), which brings the case to about 22.1 USD. The Lead's total for the whole project at
the stop on 2026-12-17 was 40.13 USD, under the 75 USD cap Axel set that day; it covers the other cases too.

### Data

All files come from the EarthquakeNPP repository at commit `26d18048e1ca8ff2b02c7016b993de48ed0760f5` (2026-07-14),
fetched with raw URLs pinned to that commit, so the hashes cannot drift. A second fetch of the two catalogs on
2026-12-17 (one from `main`) gave the same hashes. They sit in `data/` (ignored by git) in this layout:

| File in `data/` | Path in the repository | Bytes | sha256 | Use |
|---|---|---|---|---|
| `SanJac_catalog.csv` | `Datasets/QTM/SanJac_catalog.csv` | 2,023,558 | `611c18758e2e3b5f7dd703d86ccbbd8b49eff06fe1a2fede2943c807475c877f` | U1 |
| `SanJac_shape.npy` | `Datasets/QTM/SanJac_shape.npy` | 192 | `49aadf8446ec49e3a79551212959bda3f208e3b7ffd5a648cd09bbcf3b637a17` | U1 region |
| `SCEDC_catalog.csv` | `Datasets/SCEDC/SCEDC_catalog.csv` | 12,268,138 | `6893ee79594672caf5a0629e59804b01e29177cd0f369a0aeb007a44962bb2b8` | U2 |
| `SCEDC_shape.npy` | `Datasets/SCEDC/SCEDC_shape.npy` | 208 | `cef0c4dc75c897f6c3f134dab2c22e0928614b94f9ec157feaddbc357e29ffc2` | U2 region |
| `out_metrics.csv` | `Experiments/out_metrics.csv` | 6,772 | `f53a72b106017be272fe14d89d9c26c3f14cbee8630865ed9317b3e91befb1dd` | published TLL, SLL per model and seed |
| `source_etas/SanJac_10/parameters_0.json` | `Experiments/ETAS/output_data_SanJac_10/parameters_0.json` | 1,738 | `c02fb77f62e471eebc5c818d46f915657bdcb719b835a5ac5ffbdb6ef032ffe6` | C1b |
| `source_etas/SanJac_10/ll_scores.json` | same folder | 180 | `be808794ab7c2b064e6953e3d0ef6ff9bb41e59f284cbcebacbdc3452b070ebe` | C1a, C1c |
| `source_etas/SanJac_10/augmented_catalog.csv` | same folder | 3,200,198 | `69695fbafe4e05ad3eeabb47a3141e30898ce1dad82bd45c587c07a12c026fdd` | per-event ETAS scores |
| `source_etas/SCEDC_30/parameters_0.json` | `Experiments/ETAS/output_data_SCEDC_30/parameters_0.json` | 1,765 | `5b34c0d9db80682e6852aae2646d824c1554c650facd7c4a7cdc2ffbf647fdd9` | C1b |
| `source_etas/SCEDC_30/ll_scores.json` | same folder | 184 | `0d1dce5bdab230e37a48375e4a4e9f247ff7f2ee27539dea1773e96af1b8b77c` | C1a, C1c |
| `source_etas/SCEDC_30/augmented_catalog.csv` | same folder | 2,044,780 | `3dc277520cd1d1453c1a5ba99ca1bc2ab5b16472859c45f8987cdecd4589132c` | per-event ETAS scores |
| `source_etas/config/SanJac_10.json` | `Experiments/ETAS/config/SanJac_10.json` | 607 | `1a5108b210ac486c521d1453fd7e1a7ef147d3679ba8c8974c4404f46e24dc69` | windows, start values |
| `source_etas/config/SCEDC_30.json` | `Experiments/ETAS/config/SCEDC_30.json` | 608 | `80f24a551bd1ce78fdff7441f8492b71fa09ab2ce1c413e2d67aa37167b15dde` | windows, start values |
| `WHITE_catalog.csv` | `Datasets/WHITE/WHITE_catalog.csv` | 5,544,954 | `b5cbd405e9678f0b9cfd3091923460a23633d1b2888f3f297227f0ddaa86666c` | ablation A8 |
| `WHITE_shape.npy` | `Datasets/WHITE/WHITE_shape.npy` | 192 | `d52ebad7d658a5d76402fe3ea8428df01d04111df279a5417fa86c72b9623fef` | ablation A8 |

- **Columns**: `index, time, longitude, latitude, magnitude, x, y`; time in UTC to the millisecond; `x, y` an azimuthal
  equidistant projection in km, which the NPPs use; ETAS uses latitude and longitude with great-circle distances.
- **Licences.** QTM and SCSN catalogs (SCEDC): "SCEDC herby grants the non-exclusive, royalty free, non-transferable,
  worldwide right and license to use, reproduce and publicly display in all media public data from the Southern
  California Seismic Network. Please cite the SCEDC (doi:10.7909/C3WD3xH1) and SCSN (doi:10.7914/SN/CI)" (AWS open
  data registry page, read 2026-12-17). White et al. (2019) catalog: CC BY 4.0 (Mendeley Data, per the EarthquakeNPP
  README). EarthquakeNPP code and processed files: MIT, "Copyright (c) 2024 Sam Stockman". The licence is
  non-transferable, so the data stay in `data/`; `results/` holds summaries and figures only, and per-event scores go
  to `data/scores/`.
- **Cleaning, in code, each step logged with counts**: keep events inside or on the region polygon (shapely
  `intersects`, as in etas; U1 drops 3 events, 2009-03-19, 2010-07-10 and 2016-03-23; U2 drops 2, both before the test
  window; 20 U2 events lie exactly on the rectangle's edges, 5 of them at M ≥ 2.95, and stay); round magnitudes to 0.1
  half up with integer arithmetic on hundredths for the case's own models, and with `etas`'s own rounding for the C1
  fits, which are also the judged ETAS (the two roundings differ, screen below); keep magnitudes at least $M_c$; sort by
  time. U1's NPP runs use the source catalog unchanged (it differs from the cleaned set by the one test event outside
  $R$, dropped at pairing); U2's common-set NPP runs use `SCEDC_30_clean.csv`, written by `clean` (RunPod section).

### Screen (run before any model, 2026-12-17)

A throwaway script in the system temp folder (deleted afterwards) downloaded the files, checked them, and read the
source's stored ETAS outputs. Nothing was fitted; the b-values below are the Aki-Utsu formula applied to magnitudes,
and the residual and power figures are arithmetic on the source's stored per-event values.

- **U1 file**: 21,291 events, 2008-01-01 to 2017-12-31, magnitudes 1.00 to 5.43, no missing values, no duplicate
  times; 18,853 magnitudes with two decimals, 2,438 with one. After cleaning: auxiliary 1,672, training 11,768,
  validation 3,449, test 4,399; training targets 15,217, equal to `n_target_events` in `parameters_0.json`. Largest
  events: M 5.43 on 2010-07-07 (training), M 5.19 on 2016-06-10 (Borrego Springs, test). Test days 731: 13 without
  events, median 5, mean 6.02, maximum 241 (2016-06-10), the same as Table 6 (0 / 5 / 6.02 / 241); the 10 busiest days
  hold 11.5 % of test events.
- **U2 file**: the SCEDC catalog at magnitude 2.0 and above, 130,424 events, 1981-01-01 to 2020-01-16, magnitudes 2.0
  to 7.3. Rounded half up and cut at 3.0: auxiliary 1,271, training 7,697, validation 3,456, test 2,063 (Table 1:
  12,426 and 2,065 for auxiliary plus training and test; the file gives 12,424 and 2,063). Cut on raw magnitudes at
  3.0, as the NPP pipeline does: 1,896 test events. Largest test events: Ridgecrest M 7.10 (2019-07-06) and M 6.40
  (2019-07-04). Test days 2,191: 1,520 without events, maximum 649 (2019-07-06); the 10 busiest days, all in July 2019,
  hold 49.9 % of test events.
- **Table 1 against the files**: SanJac 18,664 training events (Tables 1 and 5) and 4,837 test events (Table 1)
  against 15,217 and 4,399 in the file and in the stored ETAS outputs; the targets of this case use the files and
  stored outputs. WHITE (A8): 32,358 training targets and 24,080 test events in the file (2 events outside its polygon)
  against 38,556 and 26,914 in Table 1.
- **Rounding in `etas`**: `round_half_up(m / 0.1) * 0.1` in floating point sends 1.15 to 1.1, 1.45 to 1.4 and 3.05 to
  3.0, and 1.25 to 1.3, so the 0.1 bins have uneven widths. U1 bin counts from 1.0 to 1.5: 2,489, 4,547, 2,843, 2,470,
  2,144, 1,343 with the package's rounding against 2,489, 4,177, 3,213, 2,470, 1,975, 1,512 with integer arithmetic.
  The event count at $M_c$ is unchanged on both units.
- **Half-filled lowest bin on U1**: the file is cut at raw 1.00, and the bin centred on 1.0 spans 0.95 to 1.05, so it
  holds only 1.00 to 1.04. The b-value from binned magnitudes with lower edge 0.95 is 0.974 (the source's $\beta$ gives
  0.973); from raw magnitudes with lower edge 0.995 it is 1.068, stable at 1.057, 1.054 and 1.046 for cutoffs 1.2, 1.4
  and 1.6 (0.994 at 2.0). Training years (2008-2015) give 1.084, test years 1.011. Counts per 0.01 from 1.00 to 1.19:
  8,380 against 8,096 expected from the Aki-Utsu estimate above 1.2, so no deficit appears just above $M_c$.
- **U2 magnitudes**: heaps at tenths (480 events at exactly 3.00 against 281 at 3.01; 302 at 3.10 against 226 at 3.11),
  a mixture of 0.1 and 0.01 precision that the 0.1 binning absorbs. b from raw magnitudes: 1.015 at 3.0, 1.023 to
  1.056 at cutoffs 3.2 to 4.0.
- **Source's stored ETAS scores**: their means equal `ll_scores.json` on both units (4,399 and 2,063 test events). The
  closed-form Poisson baseline gives 0.7941 / -9.2405 and -1.0631 / -12.9165 against the stored 0.7939 / -9.2405 and
  -1.0644 / -12.9165 (the source spreads the expected count evenly over events).
- **Residuals of the source's fit** (from its stored integrated intensities between consecutive test events): U1
  expected 4,242 against 4,399 observed (ratio 0.964), KS distance from Exp(1) 0.026; U2 expected 1,908 against 2,063
  (0.925), KS distance 0.094: 872 expected against 709 observed in 2014-2018, and 1,036 against 1,354 in 2019. ETAS
  over-forecasts the quiet years and under-forecasts the Ridgecrest sequence on U2.
- **Noise of the judged metric**: per-event SD of ETAS minus Poisson total LL 4.23 (U1) and 5.25 (U2); standard error of
  the mean with 1-, 7- and 30-day blocks 0.249, 0.283, 0.318 (U1) and 1.511, 1.962, 2.195 (U2). Temporal part alone:
  0.151 to 0.162 (U1). These set the power statements under Results.
- **Published NPP numbers** (`out_metrics.csv`, 121 rows, 78 distinct): 3-seed means and SDs of total LL, U1 AutoSTPP
  -5.335 (SD 0.016), DeepSTPP -5.849 (0.007), NSTPP -7.078 (0.053); U2 AutoSTPP -6.845 (0.041), DeepSTPP -7.488 (0.201,
  four runs), NSTPP -9.180 (0.447).
- **Pairs for the ETAS fit** (geometry only): 2,936,470 source-target pairs within 100 rupture lengths on U1, 5,741,617
  on U2 (WHITE: 16,407,585). The etas 4.0 changelog times 268k pairs at 5.5 s, and the package's
  `benchmarks/bench_inversion.py` gives the same run as 267,655 pairs, 10 iterations, 5.5 s; the source's fits took
  23 (U1) and 19 (U2) EM iterations.
- **Licences of the neural code** (submodule commits pinned in EarthquakeNPP): AutoSTPP fork `e3526bd0a875` MIT (holds
  DeepSTPP and AutoSTPP); neural_stpp fork `7e48bb3d2247` CC BY-NC 4.0; SMASH `2922ad975c29` and the DSTPP fork
  `81e5885f7ea6` carry no licence file.

### Protocol

**ETAS fits.** Configuration of the source (`source_etas/config/*.json`): auxiliary, training and test dates of the
units table, $M_c$, $\Delta m = 0.1$, `coppersmith_multiplier` 100, the source's start values, `etas` 4.1.0
`ETASParameterCalculation.prepare()` then `invert()`. Scores with `etas.evaluation.ETASLikelihoodCalculation`
(`prepare(n=1_000_000)`, numpy seed fixed, since the integral table is built from random kernel draws), which writes
per-event LL, TLL, SLL. One fit, two scorings:
- **Source convention** (C1, A5(a)): the parameters as fitted, scored by `etas.evaluation`, which uses $M_c$ as the
  kernel's reference magnitude while the inversion uses $M_c - \Delta m/2$ (the package's documented "Known
  limitation"). This scores a model whose sources each carry $e^{-\alpha\Delta m/2}$ of the fitted expected direct
  aftershocks (0.958 on U1, 0.948 on U2).
- **Judged ETAS** (C3 to C5, C9, GOAL): the same fitted model rewritten for the evaluation's reference magnitude $M_c$,
  $\log_{10}k_0 + a\Delta m/(2\ln 10)$ and $\log_{10}d + \gamma\Delta m/(2\ln 10)$, every other parameter unchanged,
  then scored by `etas.evaluation`. The rewrite is the case's own code; `etas.plots.convert_reference_magnitude`
  serves another purpose (it also moves the completeness level, with $k_0$ times $e^{(a-\beta)\Delta}$ and $\mu$ times
  $e^{-\beta\Delta}$) and stays unused.
- **GOAL evidence**: $\theta$ of each EM iteration, read from the "new parameters" lines that `invert()` logs, and the
  exact training log-likelihood at each, computed by the case's code at the inversion's reference magnitude
  $M_c - \Delta m/2$; the sequence (non-decreasing under EM) and its final value are reported.

**Baselines.** Poisson in closed form: rate fitted on [auxiliary start, training end) as the source's
`find_poisson_mle`; C1c spreads the expected count evenly over test events (0.7939 / -1.0644 TLL on U1 / U2), the
paired comparisons integrate the rate between consecutive events (0.7941 / -1.0631). Smooth, Separable and
Hawkes-Gauss by the case's own code (numpy, numba for the $O(n^2)$ likelihoods), with the same per-event definitions;
the spatial integral of Smooth over $R$ by a 0.005° (U1) or 0.02° (U2) grid; the spatial integral of each
Hawkes-Gauss kernel in closed form (erf over the rectangle $R$ in a local equirectangular projection centred on $R$).
Separable and Hawkes-Gauss by L-BFGS-B with the analytic gradient within the bounds $p_T \in [0.5, 2]$,
$\log_{10}c_T \in [-6, 0]$ and $\log_{10}\tau_T \in [0, 5]$ (days), and for Hawkes-Gauss $\log_{10}h \in [-2, 2]$ (km);
starts: ETAS's temporal values (with $h = \sqrt d$ for Hawkes-Gauss) plus five Latin-hypercube points within the
bounds, the seed stored; the fit with the highest likelihood is kept. Their sources include the auxiliary period.

**Neural scores.** Per-event LL, TLL, SLL of DeepSTPP and AutoSTPP from the RunPod step (`collate_results.py` of the
AutoSTPP fork writes them into `output_data/<config>/augmented_catalog.csv`, the source columns plus `LL`, `SLL`,
`TLL`, `int_lambd`, `lambd_star`), imported by `import_npp` from `data/npp/out/<config>/`, matched to ETAS's events by
origin time; the import asserts 4,399 matched test events on U1 (the event outside $R$ dropped) and 2,063 on the U2
common set, and stops if an event fails to match.

**Comparisons.** $\Delta_k$ on total LL, TLL and SLL for every arm against ETAS, per unit, with the 30-day block
bootstrap; C3's family and Holm rule; breakdowns by quiet and active days (days at or below the median count, and the
rest) and by year; cumulative information gain over the test window, as the source's Fig. 11.

**CSEP tests (C6, C7).** For each test day, 10,000 one-day continuations of the fitted ETAS conditioned on every event
before 00:00 UTC, drawn by the case's vectorised simulator: the expected number of first-generation aftershocks of
each observed event inside the day follows from the time-kernel integral; counts, parents, times (inverse CDF of the
tapered Omori kernel restricted to the day), distances (the power-law kernel) and magnitudes (Gutenberg-Richter with
the fitted $\beta$) are drawn for all 10,000 catalogs at once, generation by generation, plus background events uniform
on $R$; events outside $R$ are dropped. Magnitudes as `etas.simulation` treats them: drawn from the fitted $\beta$ above
$M_c - \Delta m/2$ and rounded half up to 0.1; productivity and zone size at the inversion's reference magnitude
$M_c - \Delta m/2$. Observed daily catalogs come from the cleaned event set (2,063 test events on U2). Grids from the
source's scripts: U1 0.01° cells over 33-34° N, 117-116° W; U2 0.05° cells over 32-37° N, 122-114° W; magnitude bins
from $M_c$ to 7.65 by 0.1. Statistics: the number, spatial, pseudo-likelihood and magnitude tests of the source's
App. F (Eqs. 10 to 20), with the quantile conventions of pycsep 0.8.2 (`csep.core.catalog_evaluations`), checked
against pycsep on a toy forecast in the tests; the spatial, pseudo-likelihood and magnitude tests run on days with at
least one observed event.
Rejection regions (Eqs. 10 to 20): the number test passes when $\delta_1 \ge 0.025$ and $\delta_2 \ge 0.025$; the
spatial and pseudo-likelihood tests pass when $\gamma \ge 0.05$; the magnitude test passes when $\gamma_m \le 0.95$.
Pass rate per test, KS distance of quantile scores from uniform, histograms of quantile scores. Self-consistency
distribution of each KS distance: each day's observation replaced by one of the model's own 10,000 catalogs, 200
times, which absorbs the ties from discrete counts. Sensitivity: the number test at one-sided 0.05 per tail, the
reading of the source's Fig. 14. UNC rule: UNC 2 when, on both units, every pass rate is at least 90 % and each test's
KS distance lies below the 95th percentile of its self-consistency distribution; otherwise 1.

**Stability (C8, PARAMS).** (a) Parametric bootstrap: 30 catalogs per unit simulated from the fitted ETAS with
`etas.simulation.generate_catalog(Polygon(shape), auxiliary_start - burn_in, test_end, fitted_parameters, mc=Mc,
beta_main=beta_hat, delta_m=0.1)`, untruncated Gutenberg-Richter magnitudes, a burn-in of 100 years before the
auxiliary start (the length Mizrahi et al. 2021, §4.1, use for long-term aftershocks; it costs simulation time
only), then refitted with the same configuration, started at the config's `theta_0` as the main fit is,
`max_iterations` 200, 20 minutes per refit at most. A failed refit (cap reached or error) counts as outside every
bound, and PARAMS is 1 when more than 3 of 30 refits fail. (b) Training
windows: U1 fits ending 2012, 2013, 2014 (training only, App. C), 2015 and 2016 (main); U2 ending 1997, 2001, 2005
(training only), 2009 and 2014 (main); same auxiliary start. Bounds on the 90 % percentile interval of the bootstrap,
per readable quantity ($a$ and $k_0$ trade off against $\rho$, $\gamma$ and $d$, so their combinations $\alpha$ and
$\eta$ carry the check; raw intervals of all nine are reported):

| Quantity | Bound on the 90 % bootstrap interval |
|---|---|
| background events per day $\mu\lvert R\rvert$ | within ±20 % of the estimate |
| branching ratio $\eta$ | width at most 0.10 |
| Omori exponent $p = 1 + \omega$ | width at most 0.15 |
| $\log_{10} c$, $\log_{10}\tau$, $\log_{10} d$ | width at most 0.5 each (a factor of about 3) |
| $\alpha = a - \rho\gamma$, $\gamma$, $\rho$ | width at most 0.3 each |
| b-value | width at most 0.06 |

PARAMS 2 when every bound holds on both units, at most 3 of 30 refits fail, and, on U1, the spread (maximum minus
minimum) over the five training windows stays within 1.5 times each bound, with $(\max - \min)/\text{estimate} \le 0.6$
for $\mu\lvert R\rvert$; otherwise PARAMS 1, naming the quantity that fails ($\tau$ and $\mu$ are the candidates, after
Mizrahi et al. Fig. 6). The parametric bootstrap draws from ETAS's own family and measures estimation noise only; the
window refits measure drift over time.

**Assumption diagnostics (C9, THEORY).** Thresholds fixed now. All of them run on the judged fit, whose magnitudes are
binned by `etas`'s own rounding (Option A of the review's finding 5, the stricter reading: the judged model stays the
one fixed before the check, and the check reports what it finds). The independent review already ran the completeness
test: estimates 1.5 (U1) and 3.3 (U2) on these magnitudes, so the expected verified THEORY is 1.
- Completeness: `etas.mc_b_est.estimate_mc` (Mizrahi et al. 2021, after Clauset et al. 2009; `p_pass` 0.1,
  `n_samples` 10,000, numpy seed stored) on the training magnitudes of the judged fit, $\Delta m = 0.1$; passes when the
  estimate is at most the $M_c$ used, on both units. Reported beside it: the estimate on magnitudes rounded with
  integer arithmetic (review: 1.1 on U1, 3.1 on U2 with $p$ = 0.095 and 0.099 at 3.0) and on raw U1 magnitudes with
  $\Delta m = 0.01$ (review: a pass at 1.00, $p$ = 0.70 with 500 samples).
- Gutenberg-Richter: Tinti-Mulargia b (`etas.mc_b_est.estimate_beta_tinti` on the judged fit's 0.1 bins) at cutoffs
  $M_c$ to $M_c + 0.6$ by 0.2 within ±0.1 of b at $M_c$ (review, U1: 0.965 at 1.0 against 1.069 at 1.2); b of the
  training and test windows within ±0.1 of each other (screen, raw: 1.084 and 1.011 on U1); Aki-Utsu b on raw
  magnitudes reported beside it; KS distance of magnitudes above $M_c$ from the fitted exponential reported; b of
  events with $p_{0j} > 0.5$ against $p_{0j} < 0.5$ reported.
- Short-term incompleteness: maximum-curvature $M_c(t)$ (+0.2) in moving windows of 200 events after the largest test
  events; share of test events in windows with $M_c(t) > M_c$, reported. A window holds exactly 200 events: one that
  would run past the end of the test window is left out and reported as null, with the number of events from the
  large event to the end of the test window (on U1 the third-largest test event, M4.0 on 2017-12-07, has 295 events left).
- Background: yearly background counts against a constant rate (dispersion index, reported); observed against expected
  counts per 30-day block.
- Residuals: KS distance of the integrated intensities of the judged ETAS between consecutive test events from Exp(1),
  on both units; it passes on a unit when below the 5 % critical value $1.36/\sqrt{N}$ (0.0205 on U1 with 4,399 events,
  0.030 on U2), and THEORY needs it on U1; the U2 value is reported under Limits. Known before the run: the source's
  stored intensities give 0.026 on U1 and 0.094 on U2 (screen); rescaled to the judged ETAS's reference magnitude, the
  review finds 0.018 on U1 (expected count 4,405 against 4,399 observed) and 0.080 on U2 (1,999 against 2,063).
- Isotropy: for the 10 largest training events per unit, the eigenvalue ratio of the $p_{ij}$-weighted covariance of
  the offsets of their aftershocks, against the same ratio in 100 sets of direct aftershocks simulated from the fitted
  isotropic kernel of each event (same magnitude, same expected count, same pair cutoff and region); reported under
  THEORY and Limits.
- THEORY 2 when completeness and Gutenberg-Richter pass on both units, the magnitude CSEP test passes on at least 90 %
  of days on both (C6, C7), and the residual check passes on U1; otherwise 1.

**Seeds and logs.** Seeds for the integral table, `estimate_mc`, the Latin-hypercube starts, simulations, bootstrap
and NPP runs stored in `results/metrics_*.json` (one file per part and worker count) with library versions, CPU
model, worker count and wall time per step.

### Neural baselines on RunPod (separate step)

DeepSTPP and AutoSTPP are rescored or retrained on one rented GPU; NSTPP, SMASH and DSTPP enter as published
numbers. Axel approved RunPod for this step with a total cap of 50 USD for the project; the Lead launches it through
the cloud-ops role with the `runpods` skill's `run` command, which creates the pod, pushes files, runs `--setup` then
`--script`, pulls files and deletes the pod in a `finally`. Times are the source's Table 5 and Table 6 on one A100
(40 GB); prices from RunPod's public pricing page (updated 2026-12-11): A100 SXM 80 GB $2.19 per hour, A100 PCIe
$2.09, L40S $1.09.

| Model | Runs | GPU time per run (Table 5) | GPU time in all | Plan |
|---|---|---|---|---|
| DeepSTPP | U1 × 3 seeds; U2 source pipeline × 3 (C2b); U2 common set × 3; WHITE_06 × 3 (A8) | 9:31; 2:44; 2:44; 8:21 | 70 min | retrain (no committed checkpoints) |
| AutoSTPP | test-only pass of the 9 committed checkpoints (U1, U2 source pipeline, WHITE_06; C2a, A8); U2 common set × 3; learning-rate check on U1, seed 1553, at 0.001, 0.004 and 0.01; U1 seeds 1554 and 1555 at the winning rate when it differs from 0.004; the six U1 and U2 source configs when C2a misses | test pass: minutes (untimed by the source); 16:01; 37:03; 37:03; 37:03 and 16:01 | about 30 + 48 + 111 min, plus 74 min (batch C) or 159 min (batch D) when needed | rescore, then retrain where named |
| NSTPP | none | 1 day 22:06 (U1), 1 day 16:39 (U2) per seed | about 260 GPU-hours for 3 seeds × 2 units, about $570 | fixed published numbers (`out_metrics.csv`); licence CC BY-NC 4.0 |
| SMASH | none | training 0:55 (U1), 0:24 (U2), estimated by the source as 1.5 × AutoSTPP; CSEP simulation 4:30 per 100 catalogs per day (Table 6, U1 median) | about 5,500 GPU-hours for 10,000 catalogs × 731 days | fixed published Table 2 row; no licence file |
| DSTPP | none | training 4:44 (U1), 3:10 (U2); simulation 1:13 per 100 catalogs per day | about 1,500 GPU-hours | fixed published Table 2 row; no licence file |

**Committed checkpoints come first.** The AutoSTPP fork at `e3526bd0a875` already holds trained models,
`output_data/<dataset>_autoint_stpp_seed_<seed>/best.ckpt` (12.6 MB each), among them SanJac_10, SCEDC_30 and WHITE_06
for seeds 1553 to 1555. `run_stpp.py` saves its best model to `output_data/<experiment>/best.ckpt` and then tests
that hard-coded path, while Lightning 2.1.4's version counter saves a new best model as `best-v1.ckpt` when
`best.ckpt` exists: a training run under a source config name would train one model and score the committed one.
Rules: every training run starts with `rm -rf output_data/<config>`; every run whose inputs or settings differ from a
source config (common set, learning-rate check, smoke) has a new config name; the committed checkpoints are scored on
purpose in a test-only pass, checked as below.

**Configs** (`npp/configs/`, copied on the pod into `Experiments/AutoSTPP/configs/`):
- U1 runs, U2 runs for C2 and WHITE_06 runs: the source configs unchanged,
  `{SanJac_10,SCEDC_30,WHITE_06}_{deep,autoint}_stpp_seed_{1553,1554,1555}.yaml`, already in the fork. The U1 pairing
  drops the 2016-03-23 event outside $R$.
- U2 common set: `SCEDC_30c_{deep,autoint}_stpp_seed_{1553,1554,1555}.yaml`, copies of the SCEDC_30 source configs
  with `catalog.path: ../../Datasets/SCEDC/SCEDC_30_clean.csv` and every name that sets an output location
  (`trainer.logger.init_args.experiment`, `model.init_args.name`, `data.init_args.name`) set to the file stem.
  `SCEDC_30_clean.csv`, written by `clean` into `data/npp_push/`, keeps the source columns
  `index,time,longitude,latitude,magnitude,x,y` and the rows inside or on $R$, with magnitudes rounded half up by
  integer arithmetic and written with one decimal, so that `Mcut: 3.0` yields 2,063 test events; `import_npp` asserts
  that count.
- Learning-rate check: `SanJac_10_lr0p001_autoint_stpp_seed_1553.yaml`, `SanJac_10_lr0p004_autoint_stpp_seed_1553.yaml`
  and `SanJac_10_lr0p01_autoint_stpp_seed_1553.yaml`, copies of `SanJac_10_autoint_stpp_seed_1553.yaml` with
  `model.init_args.learning_rate` set and every name set to the stem; for batch C, the same copies for seeds 1554 and
  1555 at 0.001 and at 0.01 (four files, two used).
- Smoke: `SanJac_10_smoke_deep_stpp_seed_1553.yaml` and `SanJac_10_smoke_autoint_stpp_seed_1553.yaml`, copies with
  `trainer.max_epochs: 1` and every name set to the stem (the AutoSTPP source name would reach the committed
  checkpoint).
- Names keep `deep` or `autoint`, since the code branches on `'deep' in name`. A test checks that each file differs
  from its source config only in the keys named here.

**Environment.**
- Image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (the skill's default, named explicitly): Python
  3.11 as the source's 3.11.11, CUDA 12.4 as the torch 2.6.0 wheels; the image's own torch 2.4 stays outside the
  job's virtual environment.
- `npp/requirements-pod.txt`: the packages that the AutoSTPP code imports on the training path, each at the version
  of the source's `environment.yml`: torch 2.6.0, pytorch-lightning 2.1.4, lightning-utilities 0.14.2, torchmetrics
  1.7.0, jsonargparse[signatures] 4.38.0 (docstring-parser 0.16, typeshed-client 2.7.0), aim 3.20.1 (the configs'
  logger), numpy 1.26.4, pandas 2.2.3, scipy 1.15.1, scikit-learn 1.6.1, matplotlib 3.10.0, plotly 5.24.1,
  rose-colormap 1.0.0, loguru 0.7.2, tqdm 4.67.1, pyyaml 6.0.2, dotwiz 0.4.0, python-dotenv 1.0.1, typeguard 2.13.3,
  torchtyping 0.1.5, geopandas 0.14.4, shapely 2.0.6, pyproj 3.6.1, boto3 1.36.3, botocore 1.36.3, einops 0.8.1. The
  yml's `defaults` channels and its unpinned `etas @ git+https://github.com/ss15859/etas` line stay out; the NPP code
  never imports etas. Of the review's two routes (micromamba on a trimmed yml, or pip at the yml's versions) the plan
  takes pip with exact pins, the stricter one for this purpose: every version is written in the case folder, and a
  conda-forge-only solve of this export would need builds that exist only on Anaconda's channels (`numpy-base`,
  `_openmp_mutex` 5.1). `pip freeze` on the pod records the result.
- `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, passed with `--env`: Lightning 2.1.4 calls `torch.load` without
  `weights_only`, torch 2.6 defaults it to True, and DeepSTPP's `save_hyperparameters()` stores its encoder and decoder
  modules in the checkpoint, so `trainer.test(ckpt_path=...)` would fail after every DeepSTPP training.
- Runs are sequential, one at a time on the GPU, so the configs keep the source's `num_workers: 8`.

**Setup** (`npp/setup_pod.sh`, given as `--setup "timeout 45m bash /workspace/npp/setup_pod.sh"`; idempotent, since
`run` repeats a command after a dropped connection): clone `https://github.com/ss15859/EarthquakeNPP` into
`/workspace/EarthquakeNPP` when absent, check out `26d18048e1ca8ff2b02c7016b993de48ed0760f5`, run
`git submodule update --init Experiments/AutoSTPP` (the pinned `e3526bd0a875`; the other three submodules stay out);
install `make` and `python3.11-venv` with apt when the image lacks them; create `/workspace/venv` with
`python3.11 -m venv` when absent and `pip install -r /workspace/npp/requirements-pod.txt`;
copy `/workspace/SCEDC_30_clean.csv` into `Datasets/SCEDC/` and `/workspace/npp/configs/*.yaml` into
`Experiments/AutoSTPP/configs/`. A setup failure ends the `run` before any training is paid for.

**Job** (`npp/runpod_job.sh`, given as `--script`). `run` pulls files only after the script exits with code 0 and
deletes the pod in its `finally`, so the job exits 0 in every case:
1. `set -u` alone, so one failed config leaves the loop running; take `flock /workspace/job.lock`, so that a copy
   restarted by `run` after a dropped SSH connection waits for a copy still running, then skips the finished work;
   activate `/workspace/venv`; `cd /workspace/EarthquakeNPP/Experiments/AutoSTPP`; `export PYTHONPATH=src`, as the
   Makefile does. On its first start the job writes a deadline (now plus the batch's limit) into
   `/workspace/deadline`; every later start uses the time left, so restarts never extend the limit.
2. Batch A only: the smoke pass, the two smoke configs through the test step and `collate_results.py`; when either
   fails (non-zero exit or no `augmented_catalog.csv`), the job goes straight to step 5.
3. The batch's explicit list of configs (`NPP_BATCH`, table below), in order. A config is skipped when
   `/workspace/out/<config>/augmented_catalog.csv` exists. Each runs under `timeout 90m` (and the time left), with its
   log in `out/<config>/log.txt` and its exit code and wall time in `out/<config>/status`:
   - training: `rm -rf output_data/<config>`, then `make run_stpp_earthquakeNPP config=<config>` (the Makefile runs
     `create_dataset.py`, `run_stpp.py` and `collate_results.py`);
   - test-only pass of a committed checkpoint: remove `output_data/<config>/lls-*.pt` and `augmented_catalog.csv`
     only, then `python src/experiment/create_dataset.py configs/<config>.yaml`,
     `python src/experiment/run_stpp.py -c configs/<config>.yaml --trainer.max_epochs 0` and
     `python src/experiment/collate_results.py configs/<config>.yaml`; `out/<config>/ckpt_check.txt` records the
     check, which passes when the log holds `Using best checkpoint: output_data/<config>/best.ckpt`, no
     `best-v*.ckpt` exists, and `git status --porcelain -- output_data/<config>/best.ckpt` prints nothing (the
     committed file was scored, unchanged); it runs on all nine committed checkpoints;
   - after either: copy `output_data/<config>/augmented_catalog.csv` and `best*.ckpt` into `out/<config>/`, and write
     `out/<config>/model.json` with the parameter count (sum of `numel` over the `state_dict` of `best.ckpt`) and the
     best `val_nll` (the `best_model_score` that the ModelCheckpoint callbacks store in `best.ckpt`).
4. Batch B only: `out/lr_check.json` with the three `val_nll`, the winning rate (lowest `val_nll`) and whether batch C
   is needed.
5. Whatever happened before: `nvidia-smi`, `python -V`, `pip freeze` and
   `git -C /workspace/EarthquakeNPP submodule status` into `out/`; `tar czf /workspace/npp_out_<batch>.tgz -C
   /workspace out`; `exit 0`.

**Batches**, one `run` each; the Lead reads each archive before launching the next:

| Batch | Configs, in order | GPU time (Table 5) | Limit of the loop | Pod time and cost at $2.19 per hour |
|---|---|---|---|---|
| A, always | smoke × 2; AutoSTPP test-only × 9 (SanJac_10, SCEDC_30, WHITE_06; seeds 1553 to 1555); DeepSTPP SanJac_10 × 3, SCEDC_30 × 3, SCEDC_30c × 3, WHITE_06 × 3 | about 105 min | 3.5 h | about 2.1 h, $4.6 |
| B, after A | AutoSTPP SCEDC_30c × 3; learning-rate check × 3 | about 160 min | 5 h | about 3.0 h, $6.6 |
| C, only when the winning rate differs from 0.004 | AutoSTPP SanJac_10 at that rate, seeds 1554 and 1555 | about 75 min | 2.5 h | about 1.6 h, $3.5 |
| D, only when C2a misses | AutoSTPP retrained on the six source configs (SanJac_10 and SCEDC_30, three seeds each), after `rm -rf output_data/<config>` | about 160 min | 5 h | about 3.0 h, $6.6 |

Pod times include about 20 minutes per batch for the pod start and the setup (image pull, clone of about 340 MB,
pip install of torch and its CUDA wheels).

- **Spend**: A and B about $11; all four about $21. Upper bound with every limit reached (15 minutes of pod start,
  45 of setup and the loop limit per batch, 20 hours in all): about $44 at $2.19 per hour, under the 50 USD cap. The
  Lead launches a batch only when the spend so far (`run` prints each pod's time and cost) plus that batch's upper
  bound stays under 50 USD, and runs the skill's `ls` before and after each batch. After a lost pod, `run` relaunches
  the batch once from zero on the secure cloud (the skill's rule); the spend check before each launch covers it.
- **CPU pod in the same cap.** The CPU pod of the local part (Project and commands) is expected at 4 to 6 hours,
  about $3 to $4.5 at the skill's recorded $0.736 per hour for cpu5g with 16 vCPU (read 2026-09-13, to be checked
  before launch); its part timeouts sum to 16.3 hours, about $12. With it, the upper bound over all pods is about
  $56, above the cap: the per-launch check above then decides whether batch D still fits once the spend so far is
  known.
- **Launch**, from the case folder after `mkdir data/npp`, with `$py` and `$rp` as the `runpods` skill defines them
  and `A` replaced by the batch letter; the GPU ids come from RunPod's API schema and are confirmed with the skill's
  `gpus --min-vram 40` before the launch. `--timeout` keeps its default (900 s), which bounds the pod start only; the
  job's own limits bound the billing.

```powershell
& $py "$rp\scripts\runpod.py" run `
    --gpu "NVIDIA A100-SXM4-80GB,NVIDIA A100 80GB PCIe,NVIDIA A100-SXM4-40GB,NVIDIA L40S" --cloud ANY `
    --image runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04 --disk 80 --name etas-npp-A `
    --env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 --env NPP_BATCH=A `
    --push "npp:/workspace/" --push "data/npp_push/SCEDC_30_clean.csv:/workspace/" `
    --setup "timeout 45m bash /workspace/npp/setup_pod.sh" `
    --script npp/runpod_job.sh `
    --pull "/workspace/npp_out_A.tgz:data/npp/"
```

- **After each batch**: `tar xzf data/npp/npp_out_<batch>.tgz -C data/npp/`; read `out/*/status`,
  `out/*/ckpt_check.txt` and `out/lr_check.json`; then `uv run python -m etas_vs_neural_point_processes.import_npp`.

### Ablations: one per explanation of why ETAS wins

Each reports $\Delta$ against main ETAS (or the named pair) on total LL with the 30-day block bootstrap, on U1 and U2,
unless it says otherwise.

| # | Explanation | Arm | Extra time (estimate) |
|---|---|---|---|
| A0 | Noise | the intervals of C3 to C5; block lengths 1, 7, 90 days | none |
| A1 | Magnitudes do the work (source Action 1) | ETAS with $a = \gamma = 0$ fixed (`fixed_parameters`), against AutoSTPP and Separable | 10 min |
| A2 | Long memory does the work (Action 2) | ETAS scored with its history cut to the 20 most recent events (the NPPs' window) and to the last 30 days; no refit | 5 min |
| A3 | The spatial triggering kernel does the work | ETAS minus Hawkes-Gauss (same space-time clustering, one Gaussian kernel for every magnitude); Separable minus Smooth (temporal clustering) and Hawkes-Gauss minus Separable (any spatial clustering) beside it; in the main run | none |
| A4 | A non-stationary background is what the NPPs capture (App. E.1) | flETAS (`free_background: true`, spatially variable background), scored by the case's own code since `etas.evaluation` adds a constant $\mu$: background density a Gaussian smoothing ($\sigma^2$ = `bw_sq` km²) of the training events weighted by their background probabilities, normalised over $R$ on the 0.005° / 0.02° grid; $\Delta$ on quiet and active days separately | 20 min |
| A5 | Scoring and binning conventions favour ETAS | (a) the source's scoring convention (parameters as fitted, reference magnitude $M_c$ in `etas.evaluation`: the C1 scores) against the judged ETAS; (b) spatial kernel normalised over $R$ (Monte Carlo per source); (c) U2 with $\Delta m$ = 0.01 and $M_c$ = 3.00, the NPPs' published event set (1,896 test events), against the RunPod scores on the source pipeline (paired) and the published NPP numbers; (d) U1 with $\Delta m$ = 0.01 (no half-filled bin, b near 1.07), with its CSEP number and magnitude tests and its completeness test; (e) magnitudes pre-rounded with integer arithmetic | 25 min |
| A6 | Completeness: the result depends on $M_c$ | U1 at $M_c$ 1.2 and 1.5, U2 at 3.3: parameters ($b$, $\alpha$, $\eta$, $p$) only, as LL levels differ across event sets | 10 min |
| A7 | Fitting on the validation window helps ETAS (App. C) | the training-only fits of C8 (b); C10 | none |
| A8 | Two units are too few | WHITE_06 (CC BY 4.0, $M_c$ 0.6, 32,358 training targets, 16.4 million pairs, 24,080 test events): ETAS against the RunPod batch A scores (AutoSTPP's committed checkpoints, DeepSTPP retrained), paired over the events both sets hold, and against the published NPP numbers | 45 min |
| A9 | The random integral table moves the scores | `prepare(n)` with one seed at $n = 10^7$ and five seeds at $n = 10^5$ and $10^6$ (`prepare(n)` makes $n$ `quad` calls of about 31 µs each) | 30 min |

Reading: the magnitude reading of the source stands if A1 loses most of ETAS's lead over AutoSTPP; the memory reading
if A2 does; the spatial-kernel reading if Hawkes-Gauss trails ETAS by most of the gap; A5 shows whether the published
gaps survive matched event sets and corrected conventions.

### Tests (pytest, before the full run)

Simulations from ETAS's own family favour it; these tests check estimators, simulators and test statistics against
known truth and play no part in the comparison.

- **ETAS recovery**: one catalog simulated with `generate_catalog` from the source's U1 parameters on a 0.5° × 0.5°
  region over 6 years (a few thousand events); refitted $a$, $\omega$, $\gamma$ within 0.15 and $\log_{10} c$ within 0.3
  of the truth (the accurate ones in Mizrahi et al. Fig. 3); the others reported. Marked slow. Run twice: with the
  source's pair cutoff (100 rupture lengths) it fails ($a$ 1.554 against 1.256) and is marked xfail (strict), the
  estimator bias recorded under Limits; with every pair kept it passes ($a$ 1.393).
- **Evaluation path**: `ETASLikelihoodCalculation` with the source's `parameters_0.json` reproduces the stored per-event
  LL, TLL, SLL of `augmented_catalog.csv` within $10^{-3}$ per event (skipped without `data/`).
- **Time kernel**: the tabulated integral of $e^{-t/\tau}(t+c)^{-(1+\omega)}$ equals the closed form
  $\tau^{-\omega}e^{c/\tau}[\Gamma(-\omega, c/\tau) - \Gamma(-\omega, (t+c)/\tau)]$ within $10^{-4}$ relative.
- **Branching ratio**: Eq. 29 against a Monte Carlo average of direct aftershock counts ($10^6$ parents) within 1 %.
- **Simulator**: with $k_0 = 0$, daily counts are Poisson($\mu\lvert R\rvert$) (dispersion test); with one parent and no
  secondary triggering, the mean count matches the closed form; for five fixed U1 days (a quiet day, the days after
  the M 5.19 and M 5.43 events), 2,000 catalogs from the case's simulator and from `etas.simulation.ETASSimulation`
  agree: two-sample KS on daily counts with p > 0.01, b of simulated magnitudes within 0.05, chi-square on 0.05° cells
  calibrated by permuting whole catalogs between the two simulators (p > 0.01).
  Marked slow: the CSEP pass rates over 60 U1 days from the case's simulator and from the package's (1,000 catalogs
  per day) agree within 5 points per test; its measured time is logged.
- **Reference-magnitude rewrite**: the judged ETAS's intensity, with reference magnitude $M_c$, equals the fitted
  model's intensity with reference $M_c - \Delta m/2$ within $10^{-12}$ relative at random points of U1's test window.
- **CSEP statistics**: the four quantile scores equal pycsep 0.8.2's on a toy catalog forecast within $10^{-9}$; with
  forecasts drawn from the same model as the observation, quantile scores over 500 synthetic days are uniform (KS
  p > 0.01).
- **Poisson**: the closed form reproduces the stored Poisson scores within 0.005.
- **Temporal ETAS**: maximum likelihood recovers $(\mu_T, K, \alpha_T, c_T, p_T, \tau_T)$ from 5,000 simulated events
  within three standard errors from the observed information.
- **Smoothed density**: integrates to 1 over $R$ within $10^{-3}$; on uniform points it scores near $-\log\lvert R\rvert$.
- **Hawkes-Gauss**: the closed-form integral of one Gaussian kernel over $R$ equals a fine-grid sum within $10^{-4}$,
  for kernels centred inside $R$ and on its edges.
- **Pod configs**: each file in `npp/configs/` differs from its source config in the AutoSTPP fork only in the keys
  that the RunPod section names (output names, `catalog.path`, `learning_rate`, `max_epochs`).
- **Residuals**: on a catalog simulated from known ETAS, integrated intensities between events pass KS against Exp(1)
  with distance at most 0.03.
- **Block bootstrap**: on synthetic daily differences with mean 0 and AR(1) dependence over days ($\phi$ = 0.8), the
  95 % interval covers 0 in 93 % to 97 % of 500 replications; the ratio statistic equals the per-event mean on the
  full sample.
- **No look-ahead**: changing every event after $t$ leaves each model's intensity and integral at $t$ unchanged.
- **Event matching**: the cleaned catalogs reproduce the screen's counts (4,399 and 2,063 test events) and the NPP
  import matches every test event once.

### Project and commands

A uv project in this folder (Python 3.12), package `etas_vs_neural_point_processes`, created with
`uv init --package --python 3.12 --name etas_vs_neural_point_processes --vcs none --author-from none .`. Dependencies,
latest on PyPI on 2026-12-17, each with Python 3.12 wheels for Windows: etas 4.1.0 (requires Python 3.12 or later;
brings geopandas 1.2.1, pyproj 3.8.0, shapely 2.2.0, joblib 1.6.0, pynverse 0.1.4.6, tabulate 0.10.0), numpy 2.5.5,
pandas 3.1.2, scipy 1.18.1, numba 0.68.1, matplotlib 3.11.2; dev: pytest 9.2.0 and pycsep 0.8.2 (cross-checks only;
it brings cartopy and rasterio, and if it fails to install on Windows the CSEP tests compare against hand-computed
values). The RunPod step uses its own pinned environment on the pod (`npp/requirements-pod.txt`) and stays outside
the uv project.

Suggested modules: `fetch` (download, sha256, layout), `clean` (event sets, and `data/npp_push/SCEDC_30_clean.csv`),
`etasfit` (inversion, the reference-magnitude rewrite, evaluation wrappers, EM-iterate likelihoods), `baselines`
(Poisson, Smooth, Separable, Hawkes-Gauss), `simulate` (vectorised day-ahead simulator), `csep` (four tests,
self-consistency), `bootstrap`, `stability` (parametric bootstrap and window refits), `theory` (completeness, b-values,
residuals, isotropy), `import_npp`, `run`, `ablate`. For the pod, in `npp/`: `runpod_job.sh`, `setup_pod.sh`,
`requirements-pod.txt` and `configs/`.

```bash
uv sync
uv run python -m etas_vs_neural_point_processes.fetch       # 15 files into data/, sha256 checked
uv run python -m etas_vs_neural_point_processes.run --part method      # fits, C1 to C7, the COST command
uv run python -m etas_vs_neural_point_processes.run --part theory      # C9 diagnostics
uv run python -m etas_vs_neural_point_processes.run --part stability   # C8 parametric bootstrap, window refits, C10
uv run python -m etas_vs_neural_point_processes.run --part ablations   # A1 to A9, writes results/ablations/
uv run pytest
# RunPod step (separate; approved by Axel, 50 USD cap; launched by the Lead, batches A to D in the RunPod section)
uv run python -m etas_vs_neural_point_processes.import_npp  # data/npp/out/ into data/scores/
uv run python -m etas_vs_neural_point_processes.run --part stats --workers 2  # C3 to C5 again from data/scores/
```

`run` reads per-event NPP scores from `data/scores/` when present and uses the fixed-reference fallback otherwise;
`--part stats` recomputes only the comparisons and the Holm decision from the stored per-event scores (seconds), so
the NPP import needs no refit.
`--part all` runs the four parts in order.

The local machine was saturated by other jobs on 2026-12-17 (a 4-worker method run got about one CPU-minute per
worker in an hour), so the long parts run on a rented CPU pod (RunPod, 16 vCPU, 64 GB, Ubuntu 24.04), launched by the
Lead: `pod/run_on_pod.sh` installs uv, runs `uv sync --frozen`, `fetch`, the tests, `run --part method` with 8 and
with 4 workers (the COST timings), then `theory`, `stability` (14 workers), `ablations` (14 workers) and the slow
tests, each under its own `timeout` with `out/status_<part>`; a restart skips the finished parts; the archive is
`/workspace/etas-vs-neural-point-processes_out.tgz` (`out/`, `results/` and `data/scores/`, which `import_npp` and
`--part stats` need). Before the long parts, a smoke pass of every part (`--smoke`) runs on the pod; if it fails, the
script archives the logs and stops. Launch from the case folder; the staged copy holds the code and the lock file only:

```powershell
$P = "data\pod_push\etas-vs-neural-point-processes"
Remove-Item -Recurse -Force $P -ErrorAction SilentlyContinue; New-Item -ItemType Directory $P | Out-Null
Copy-Item -Recurse pyproject.toml, uv.lock, .python-version, README.md, src, tests, pod $P
New-Item -ItemType Directory data\pod_out -Force | Out-Null
& $py "$rp\scripts\runpod.py" run --cpu "cpu5g,cpu3g" --vcpu 16 --image runpod/base:1.2.0-ubuntu2404 --disk 30 `
    --name etas-cpu --cloud SECURE --push "${P}:/workspace/" `
    --script pod/run_on_pod.sh `
    --pull "/workspace/etas-vs-neural-point-processes_out.tgz:data/pod_out/"
tar xzf data/pod_out/etas-vs-neural-point-processes_out.tgz   # out/, results/, data/scores/ (out/ is git-ignored)
```

### Compute budget

Local CPU only: the 8-core desktop (Ryzen 7 7700, 32 GB), 8 worker processes with one thread each. Estimates before
any run; fit times scale the source's Table 5 times (old `etas`) by the 8-fold speed-up of etas 4.0, and agree with the
pair counts of the screen at the changelog's rate.

| Step | Estimate |
|---|---|
| `uv sync`, `fetch` (about 25 MB) | 2 min |
| ETAS fits U1 (2.9 M pairs) and U2 (5.7 M pairs), in parallel | 4 and 5 min |
| Per-event evaluation, both units, both scorings (joblib) | 3 min |
| GOAL: exact training log-likelihood at each EM iterate (about 20 per unit) | 2 min |
| Smooth, Separable and Hawkes-Gauss (validation fits, refits, six starts each) | 10 min |
| Window refits, 4 extra per unit | 4 min wall (about 30 CPU-min) |
| Parametric bootstrap, 30 refits per unit from `theta_0`, 100-year burn-in | about 42 min wall (about 330 CPU-min: refits about 4.5 CPU-min each, as the main fits; simulations up to 2 CPU-min each on U1, whose 110 simulated years hold about 360,000 events) |
| CSEP: 10,000 catalogs per day, 2,922 days, four tests, self-consistency ranks | 5 to 10 min |
| Diagnostics (isotropy included), block bootstrap, figures | 3 min |
| `run --part method` (fits, scorings, GOAL, baselines, C3 to C5, CSEP) | about 30 min with 8 workers, about 45 with 4 |
| `run --part stability` and `--part theory` | about 50 min with 8 workers |
| `run --part ablations` (A1 to A9) | about 2.5 hours |
| `pytest -m slow` (ETAS recovery, 60-day simulator comparison) | measured and logged |
| RunPod step | batches A and B about 5 hours of pod time, $11; up to $21 with C and D |

Memory: about 0.6 GB per U2 refit for the pair table, under 6 GB with 8 workers. COST is read on `run --part method`,
under 60 minutes with 8 workers and with 4 (the laptop stand-in of the rubric's "laptop CPU"); the parametric
bootstrap keeps its 30 refits per unit, since its time no longer enters COST. The first timed run replaces these
estimates.

### Risks

- **Event sets**: rounding before or after the cut changes U2's test set by 8 % (2,063 against 1,896); the published U2
  NPP numbers come from the smaller set. C3 to C5 use one cleaned set for every model; A5(c) compares on the NPPs' set.
- **Magnitude binning**: the package's floating-point rounding gives uneven bins, and U1's lowest bin is half full (b
  0.973 against 1.068 from raw magnitudes). The C1 fits keep both, as the source did; A5(d, e) measure their effect,
  which reaches the CSEP number and magnitude tests through $\beta$.
- **Scoring conventions**: the evaluation normalises the spatial kernel over the plane (expected counts in $R$ are
  overstated near the boundary) and uses $M_c$ as reference magnitude while the inversion uses $M_c - \Delta m/2$. C1
  keeps both, as the source did; the judged ETAS is rewritten for the evaluation's reference magnitude, and A5(a, b)
  measure both conventions.
- **Few days carry the score**: on U2, ten Ridgecrest days hold half of the test events and 73 % of ETAS's gain over
  Poisson, so U2 decides nothing on its own; the key claim rests on U1, chosen and stated before the run.
- **Dependence between days**: aftershock sequences last weeks; 30-day blocks, with sensitivity at 1, 7 and 90.
- **The case's simulator**: a vectorised re-implementation could drift from `etas.simulation`; the five-day comparison
  test and a 60-day pass-rate comparison with the package's own simulator (1,000 catalogs per day, `pytest -m slow`)
  guard it.
- **Neural reruns**: different GPU, torch 2.6.0 against the paper's torch 1.12, nondeterministic kernels. AutoSTPP's
  U1 and U2 scores in C2 come from the source's committed models, so retraining noise reaches only DeepSTPP, the U2
  common set and the learning-rate check; C2b's tolerance covers seed-level spread; a miss is reported and weakens C3.
  Two failure paths are read from source code and confirmed only by the smoke pass and the checkpoint check: the
  `weights_only` failure that `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` prevents, and the test-only path through
  `--trainer.max_epochs 0`.
- **Parametric bootstrap from ETAS's own family** gives estimation noise under a correct model; misspecification shows
  in the window refits and the residuals. Bootstrap catalogs with an unusually large simulated event take longer;
  refits are capped at 20 minutes and failures counted.
- **Fit-time estimates** are extrapolations; the first timed run replaces them.
- **Stale counts in the paper** (Table 1, Table 5 for SanJac): targets use the files and stored outputs.
- **Pass-rule convention** of the CSEP tests is unstated in the source; the case writes its rejection regions
  (Protocol), and C6's tolerance of 5 points and the one-sided sensitivity run cover the source's Fig. 14 reading.
- **Software**: etas 4.1.0 with pandas 3.1.2 is untried here; `uv.lock` pins whatever passes the tests. The source ran
  the fork `ss15859/etas` (one commit ahead of upstream, in the simulation code, and 14 behind); C1 checks the inversion
  agrees.
- **Licences**: SMASH and DSTPP code have no licence file and NSTPP is non-commercial; they enter as published numbers.
- **Spend**: a RunPod pod bills while it exists; the `runpods` skill's `run` command deletes it in a `finally`, and
  its `--timeout` bounds only the pod start. The job's own limits (45 minutes of setup, 90 minutes per config, the
  batch limit kept across restarts) bound the billing at about $44 for all four batches; the Lead checks the spend
  before each batch against the 50 USD cap.
- **Dropped SSH connections**: `run` starts the job script again after a dropped connection while the pod lives, up
  to three starts in all; the lock, the skip rule and the deadline file make a new start resume the batch. A third
  drop, or a second lost pod, ends the batch without its archive; the batch is then relaunched, its finished configs
  computed again.
- **Multiple testing**: Holm within C3; the other comparisons are reported without bearing on the verdict.

### Plan changes after independent review (before any run)

Applied on 2026-12-17 from the independent plan review (24 findings), before any code or fit. Where the review offered
a choice, the stricter reading is taken and named.

- Finding 1: AutoSTPP's committed checkpoints are scored on purpose in a test-only pass, with a check (on all nine;
  the review asked for one) that the committed file was scored unchanged; C2 splits into C2a (AutoSTPP, per-seed TLL
  and SLL within 0.001) and C2b (DeepSTPP, the former tolerance); every training run starts with
  `rm -rf output_data/<config>`, and every run on changed inputs or settings gets a new config name; retraining covers
  DeepSTPP, the U2 common set and the learning-rate check, with a full AutoSTPP retraining (batch D) only when C2a
  misses; WHITE_06's committed checkpoints make A8's NPP extension cheap, so it joins batch A.
- Finding 2: the RunPod job is written out (lock, skip rule, `timeout 90m` per config, a deadline kept across
  restarts, per-config log, status, checkpoints, parameter count and `val_nll`, `tar`, `exit 0`), with image, 80 GB
  disk, GPU ids, `--env`, `--setup`, `--push`, `--pull` and spend; the work is split into four batches so that one
  failure loses one batch, each loop limit (2.5 to 5 hours) below the review's 6 hours.
- Finding 3: U1 runs and U2 C2 runs use the source configs unchanged; the U2 common set uses
  `SCEDC_30c_{deep,autoint}_stpp_seed_*` configs on `SCEDC_30_clean.csv`, whose columns, rounding and 2,063-event
  assertion are written out.
- Finding 4: the pod environment is pip with exact pins from the source's `environment.yml`, the stricter of the two
  routes offered for this purpose (every version written in the case folder), without the `defaults` channels and the
  etas line; `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`; batch A opens with a smoke pass under new config names (finding 1
  rules out the AutoSTPP source name); runs are sequential, so `num_workers` stays at 8.
- Finding 5: Option A, the stricter reading (the judged model is fixed before the check): C9 runs on the judged fit's
  magnitudes, with `estimate_mc` (`n_samples` 10,000, seed stored) and Tinti-Mulargia b on the judged bins; the
  expected verified THEORY is 1, recorded now.
- Finding 6: the judged ETAS (C3 to C5, C9, GOAL) is the fitted model rewritten for the evaluation's reference
  magnitude $M_c$; C1 keeps the source's convention, reported in A5(a); the residual rule becomes KS below
  $1.36/\sqrt{N}$ on U1. Correction to the review: `convert_reference_magnitude` (in `etas.plots`) also moves the
  completeness level, so the rewrite uses the review's formulas in the case's own code.
- Finding 7: Hawkes-Gauss baseline added (7 parameters, exact integral over $R$), included in the choice of the
  strongest non-neural arm; A3 becomes ETAS minus Hawkes-Gauss.
- Finding 8: C5 is decided on U1 for DeepSTPP and AutoSTPP, NSTPP through the unpaired fallback; U2 is reported
  outside the verdict.
- Finding 9: CSEP rejection regions written; UNC 2 needs every pass rate at least 90 % and each KS distance below the
  95th percentile of its self-consistency distribution on both units; the same 90 % in THEORY; C7's rule follows the
  UNC rule, since C7 decides UNC.
- Finding 10: Holm defined by one-sided bootstrap p-values on shared resamples (0.0125, then 0.025); contradicted when
  either two-sided 95 % interval lies below 0; power line added for standard errors of 0.25 to 0.50.
- Finding 11: the verdict rule covers every outcome; the review's sentence left C3 inconclusive with every other claim
  matching without a status, which is now `partly-reproduced`; the unpaired fallback gives BASE at most 1.
- Finding 12: refits start at the config's `theta_0` (the stricter of the two options offered); a failed refit counts
  outside every bound, and more than 3 failures in 30 give PARAMS 1; the `generate_catalog` call is written; burn-in
  100 years; window-spread bound 0.6 for $\mu\lvert R\rvert$.
- Finding 13: GOAL evidence is the exact training log-likelihood at each EM iterate that `invert()` logs.
- Finding 14: Separable gets the taper $e^{-(t-t_i)/\tau_T}$, written bounds and named starts (ETAS's values plus five
  Latin-hypercube points, seed stored).
- Finding 15: simulator magnitudes drawn above $M_c - \Delta m/2$ and rounded half up, reference magnitude
  $M_c - \Delta m/2$, observed catalogs from the cleaned event set.
- Finding 16: A4's flETAS is scored by the case's own code with a background-weighted Gaussian density.
- Finding 17: COST 2 also needs `run` under 60 minutes with 4 workers (C11's tolerance follows); A9 resized to about
  30 minutes; the 60-day simulator check moved to `pytest -m slow`; the budget is re-estimated, with an expected
  verified COST of 1 recorded now.
- Finding 18: the stricter option, a learning-rate check for AutoSTPP on U1 (0.001, 0.004, 0.01, chosen by `val_nll`),
  whose winner enters C3 (batches B and C).
- Finding 19: isotropy check added under THEORY and Limits; the simulated reference is 100 sets of direct aftershocks
  from the fitted isotropic kernel, since a full catalog and refit per set is beyond the budget.
- Finding 20: the UNC evidence reads 86.6 to 97.6 %.
- Finding 21: the screen cites the etas 4.0 changelog and `benchmarks/bench_inversion.py`.
- Finding 22: the Poisson rate is fitted on [auxiliary start, training end); C1c uses the source's even spread, the
  paired comparisons the integral between consecutive events.
- Finding 23: cleaning keeps events inside or on the polygon (shapely `intersects`, as in etas).
- Finding 24: the three sentences rewritten with the review's text.
- Lead's decision after the review, before any run: COST is read on `run --part method`, which reproduces the ETAS
  fits, the C3 to C5 statistics against the cached NPP per-event scores and the CSEP tests of C6 and C7; theory,
  stability and ablations run as separate `--part` steps with their own times; the "first cut" to 20 bootstrap refits
  is dropped, since the bootstrap no longer counts toward COST; the expected verified COST becomes 2 if the timed
  method part stays under 60 minutes with 8 and with 4 workers.

### Implementation notes (code pass, 2026-12-17)

Choices the plan left open, and the places where the code differs from the plan's letter:

- **Separable likelihood.** The O(n²) sum over earlier events is computed exactly up to quadrature error with an
  exponential-sum form of the time kernel, $(x + c)^{-p} = \sum_q a_q e^{-s_q x}$ (trapezoidal rule on
  $\int e^{pu - e^u (x+c)}du/\Gamma(p)$, step 0.4, relative error 2e-10 against the direct sum on U1), so each
  evaluation is a linear recursion over events (0.25 s on U1 against 3 s for the direct sum). Scores on the test
  window use the direct sum.
- **Hawkes-Gauss fit.** The log term uses the ETAS inversion's source-target pairs (100 rupture lengths, 2,953,490
  pairs on U1), the treatment ETAS gets in its own fit; the compensator integrates each Gaussian over R exactly; the
  test-window scores use every earlier event. The background density at training targets is the leave-one-out Smooth
  density, so a target's own kernel is excluded from its background.
- **Equal components by construction.** Smooth uses the Poisson time rate, so its TLL equals Poisson's; Separable
  places events with Smooth's density $s$, so its SLL equals Smooth's (the pipeline smoke run gave -8.158956 for
  both on U1). Separable minus Smooth is therefore pure TLL, and Smooth minus Poisson pure SLL.
- **Densities per true km².** Smooth is built in the local equirectangular projection and divided by
  cos(lat)/cos(lat0); the Gaussian kernel of Hawkes-Gauss uses great-circle distances.
- **Bounds and starts** of Separable and Hawkes-Gauss: the plan's bounds for p, c, tau, h, plus log10 mu_T in
  [-3, 2], log10 K in [-6, 1], alpha_T in [0, 3]. "ETAS's temporal values" are taken from the source's stored fit
  (`parameters_0.json`), so that the baselines run in parallel with the ETAS fits.
- **One integral table for both ETAS scorings.** The source convention and the judged rewrite share c, omega and tau,
  so both are scored from one `prepare(n=1_000_000)` table (seed fixed).
- **CSEP self-consistency.** The magnitude test's statistic depends on the observed count, so each replicate's
  quantile is computed against 1,000 of the day's 10,000 catalogs; the other three use all of them.
- **Slow simulator test.** 2,000 catalogs per day from `etas.simulation.simulate_catalog_continuation` against 2,000
  from the case's simulator, with outside events kept as sources in both (`N_PKG=300` gives a quick local check; one
  package call takes 0.04 s on the desktop at 2 threads). Its cell comparison permutes whole catalogs: the first pod
  run used a chi-square on pooled events, and events of one catalog cluster in space, so that test rejected the
  case's simulator against itself (p 1e-11 for two seeds, 2,000 against 300 catalogs per day). With catalogs as the
  unit (1,000 permutations within days), the simulator gives p 0.39 against itself and 0.11 against the package (300
  package catalogs per day). On the second CPU pod, at 2,000 package catalogs per day, it passes: cells p 0.53,
  daily-count KS p 0.39 to 0.97, b 0.971 against 0.968 (`out/simulator_vs_package.json`, 365 s).
- **60-day CSEP pass-rate test** (planned under Tests, written in this pass): 60 U1 test days (every 12th from day 6),
  1,000 catalogs per day from each simulator, pass rates within 5 points per test. It passed on the second CPU pod,
  which puts every per-test gap at 5 points or less; the per-test rates (`data/tmp/csep_60_days.json`) were left out
  of that archive, whose copy step named two files, and `pod/run_on_pod.sh` now copies every `data/tmp/*.json`. A
  local wiring check at 60 catalogs per day gave number 91.7 against 96.7 %, spatial 97.7 against 100 %,
  pseudo-likelihood 100 against 100 %, magnitude 89.7 against 91.4 % (case against package).
- **Slow tests on the second CPU pod** (`results/slow_tests_pod2.txt`, status exit=0 after 2,848 s): 3 passed, 1
  xfailed in 47 minutes (`pytest -m slow`): the simulator test, the
  60-day test, the recovery with every pair kept; the recovery at the source's cutoff xfailed as recorded.
- **A8 on WHITE_06.** The WHITE catalog names its id column `id`; `clean.load_raw` renames it to `index`. The first
  pod run stopped A8 with a `KeyError` there; the other ablations finished. The paired comparison against batch A's
  WHITE_06 scores (the plan's A8) is computed by `import_npp` from `data/scores/ablations/A8_WHITE_WHITE_06.csv`,
  over the test events both sets hold, with the paired A1 and A5c comparisons (`ablation_pairs` in `npp.json`).
  The second CPU pod ran A8 (ETAS fit 510 s; ablations part 640 s); the other ablations reproduced the first run's
  values exactly.
- **Two COST timings on one pod.** Stage A of `run --part method` (ETAS fits and baselines) took 421 s with 8 workers
  and 114 s with 4, on the same pod one after the other, with no cached step; the cause is open. COST is read on the
  4-worker run, the rubric's laptop stand-in. The second CPU pod (AMD EPYC 9575F, 128 cores, `results/machine_pod2.txt`) ran `--part method` with 4 workers
  in 126 s (`results/metrics_method_w4_pod2.json`, `wall_seconds` 125.6) and gave the same fits, scores and CSEP results to the last digit.
- **Source-style CSEP sensitivity** (in `--part ablations`): the source's forecasts came from
  `etas.simulation.ETASSimulation`, which places background events near target events weighted by their background
  probability (0.1° Gaussian) and keeps events outside R as sources; the case's main simulator uses the fitted
  uniform background and drops outside events. The sensitivity reruns C6 in the source's style on U1.
- **Batch C** would have needed the winning rate passed to the pod: `--env NPP_LR=0p001` or `--env NPP_LR=0p01`, read
  from `out_E1/lr_check.json` (batch E1, below). E1's check was won by 0.004, so batch C was not run.
- **Concurrent batches E1 and E2.** On the A100 pods AutoSTPP trained about twice as slow as Table 5 (84 to 120
  minutes per config): one Python thread at 100 % of a 2.25 GHz EPYC 7742 core drives the GPU at 25 to 30 %, with
  3.7 to 3.9 GB of GPU memory per config. Batch D's SanJac_10 configs hit the 90-minute limit, and batch B stopped
  before its learning-rate check. `npp/runpod_job_concurrent.sh` runs a batch's configs side by side on one GPU
  (starts 20 s apart, since all configs write one Aim repo), with the same configs, training settings, outputs and
  checks as `npp/runpod_job.sh`; it adds a 240-minute limit per config and 5 hours per batch, a checkpoint check on
  training runs (the log tests `best.ckpt`, no `best-v*.ckpt`), `out/status.txt` with one line per config, and
  `OMP_NUM_THREADS=2`, because torch sizes its CPU pool from the host's cores. Each batch starts with the two smoke
  configs side by side and stops if either fails. **E1**: SanJac_10 seeds 1553 and 1555 retrained (1554 too when
  batch D's run did not finish, `--env NPP_E1_1554=1`), and the learning-rate check at 0.001 and 0.01 on seed 1553;
  `out_E1/lr_check.json` takes 0.004's `val_nll` from the retrained seed 1553 run, which is the 0.004 check config
  under its source name, and counts a rate only when its run ended with exit 0. E1 ran seed 1554 as well, since batch
  D's run had not finished. **E2**: the three SCEDC_30 configs
  (C2's report). **C**, when 0.001 or 0.01 wins, runs the same way. Archives hold `out_<batch>/`, since E1 and E2
  configs share their names with batch A's test-only folders; batch D's archive (`out/`) is extracted into
  `data/npp/D/` for the same reason. The script was dry-run in WSL with stubs: seven configs side by side in 11 s
  against 21 s in sequence, a restart that skips finished configs, a HUP to the job's process group and a killed
  parent (the configs ran on and the restart waited for them), a config past its limit (exit 124, left out of
  `lr_check.json` and skipped on restart), a 0.001 winner followed by batch C, and a failing smoke config.
- **C3's AutoSTPP arm in `import_npp`.** `autostpp_arm` applies the plan's rule to the archives: the retrained source
  configs come from `data/npp/D/out/`, `out_E1/` and `out_E2/` (a run counts when its status is exit 0 with scores
  written, so batch D's timed-out configs and batch A's test-only folders of the same names never enter), and a
  winning rate's seeds from `out_E1/` and `out_C/`. When the learning-rate check stays incomplete, the source's rate
  0.004 stands (the review's other option under finding 18). Until the selected arm is complete, the U1 AutoSTPP
  scores stay those of the committed checkpoints, and `results/npp.json` says so (`C3_AutoSTPP_arm`); once it is
  complete, the committed checkpoints' paired comparison is kept beside it (`C3_AutoSTPP_committed`). The retrained
  3-seed means against the published ones (C2a's rule after a miss) are in `C2a_retrained`. A test checks the rule's
  branches on a fake archive tree.
- **COST timing on the CPU pod.** The plan timed `run --part method` on the 8-core desktop; with all compute moved to
  RunPod, it is timed on the CPU pod (16 vCPU) with 8 and with 4 workers, the pod's CPU model and load recorded in
  `out/machine.txt`. The rubric's "laptop CPU" is read on the 4-worker time.
- **Configs and the cleaned CSV** for the pod are written by `uv run python -m etas_vs_neural_point_processes.npp_configs`
  from the fork's configs at `e3526bd0a875`; a test checks that each differs from its source only in the named keys.
  `npp/runpod_job.sh` was dry-run in WSL with stub `make`, `python` and `nvidia-smi` (batches A to D, a restart that
  skips finished configs, a failing smoke pass, a modified committed checkpoint, a missing `NPP_LR`).

## Lessons

From the screen and the CPU run of 2026-12-17 (the GPU batches may add to them):

- A self-exciting model with an isotropic Gaussian kernel and one bandwidth, fitted by likelihood (Hawkes-Gauss),
  comes within 0.108 nats per event of ETAS on U1 (interval -0.020 to 0.272) and 0.152 on U2, while the published
  gaps to the NPPs are 1.07 to 2.8 nats. Most of ETAS's lead is the self-excitation fitted by likelihood; the
  power-law spatial kernel adds about 0.10 nats of SLL, and magnitude scaling adds 0.025 on U1 and 0.085 on U2 (A1).
- Pairing is worth a factor of ten: on U1 the 30-day block standard error of ETAS minus AutoSTPP is 0.035 nats per
  event on paired per-event scores against 0.397 for ETAS's mean against the published constant.
- Committed checkpoints do not reproduce the published per-seed numbers to 0.001: rescored on an L40S with the
  source's pinned environment, AutoSTPP's three U1 seeds give TLL 1.069 to 1.070 where `out_metrics.csv` lists 1.049
  to 1.070, and U2's seed 1555 moves by 0.092; the 3-seed means move by less than 0.01 on U1 and by 0.015 (TLL) on U2.
- Memory is where the information sits: scoring ETAS with only the last 20 events as history costs 1.59 nats per event
  on U1 and 1.24 on U2; the last 30 days, 0.65 and 0.52 (A2). With 20 events of history ETAS falls 0.53 below
  AutoSTPP on U1, while dropping magnitude scaling leaves it 1.035 ahead (A1): of the source's two actions, long
  memory explains the gap and magnitude scaling explains 0.025 of it.
- The lead replicates: on WHITE_06, a third catalog, ETAS leads AutoSTPP by 1.233 and DeepSTPP by 1.470 nats per
  event on paired scores (A8), and on U2's matched 1,896 events AutoSTPP by 1.047 (A5c).
- Clustered events break tests that count events as independent: a chi-square on pooled simulated events rejected a
  simulator against itself (p 1e-11). The catalog is the unit; permuting whole catalogs restores the level.
- Simulate, refit, compare: on catalogs simulated from the fitted values, the package's estimator at the source's
  settings returns 1.7 times the background rate, $\rho$ +0.19 and $\tau$ about 0.6 times on U1 (C8), and the same
  signs on a small synthetic region; dropping pairs beyond 100 rupture lengths while the kernel stays normalised
  over the whole plane carries about two thirds of the shift in $a$ and half of that in $\rho$.
- The rounding of magnitudes reaches the forecast tests: on U1 at $\Delta m$ 0.01 (A5d) the magnitude test's KS falls
  from 0.135 to 0.095 at a similar pass rate (92.3 against 91.4 %), and integer and floating-point rounding move the
  completeness estimate from 1.1 to 1.5.
- A fair likelihood comparison needs the same scored events: a magnitude cut applied before or after rounding moves
  8 % of U2's test events, and per-event means over different sets are different quantities.
- A catalog cut at exactly $M_c$ and binned at 0.1 with a bin centred on $M_c$ leaves that bin half full: U1's b-value
  drops from 1.07 to 0.97 through binning alone. Floating-point "round half up" of $m/0.1$ sends 1.15 down and 1.25 up.
- In clustered data a handful of days carries most of the information gain (U2: ten days, 73 % of ETAS's gain over
  Poisson), and the standard error of a per-event mean grows fivefold once days are resampled in blocks (U1: 0.064
  for independent events, 0.318 with 30-day blocks). A per-event mean without a block bootstrap overstates certainty.
- Problem features that call for this pattern: a marked point process whose marks scale the response by known
  empirical laws (magnitude scaling of productivity and zone size), long memory with power-law decay, bursts in which
  rare large events carry most of the score, and a likelihood that can be evaluated exactly.
- Where it is expected to lose ground: swarms without a mainshock (the source's Brawley swarm, App. E.1),
  fault-aligned anisotropic aftershock zones, a non-stationary background (the Mendocino triple junction, App. E.2),
  and catalogs that lose events right after large mainshocks (U2's 2019 residuals: 1,036 expected against 1,354
  observed).

## Limits and open checks

- Two units in the main run, and the BASE decision rests on U1 alone; U2's power is low by construction (screen), and
  WHITE_06 enters as an ablation.
- NSTPP, SMASH and DSTPP enter as published numbers; SMASH and DSTPP only through CSEP pass rates on U1.
- ETAS variants with anisotropic spatial kernels, depth, or time-varying completeness are left out; a Gaussian spatial
  kernel enters as the Hawkes-Gauss baseline, with one bandwidth for every magnitude.
- Isotropy of triggering is checked around the 10 largest training events per unit and reported; fault-aligned
  aftershock zones are a known violation (source §2.2).
- Expected verified score recorded before the run: THEORY 1 (completeness fails on the judged fit's magnitudes);
  the run gives 1.
- The residual check on U2 fails as expected (0.080 for the judged ETAS, 0.094 in the source's convention, against a
  critical value of 0.030): ETAS over-forecasts quiet years and under-forecasts Ridgecrest.
- **Estimator bias.** All 60 parametric-bootstrap refits land away from the values they were simulated from: on U1
  background per day 1.27 to 1.39 against 0.770, $\rho$ 0.643 to 0.673 against 0.470, $\log_{10}\tau$ 2.79 to 2.82
  against 3.01, $\gamma$ 0.865 to 0.976 against 0.834; U2 shifts the same ways. Synthetic recovery on a 0.5° region
  (seeds 11 to 13) agrees: $a$ +0.24 and $\rho$ +0.18 on average with the source's pair cutoff, +0.07 and +0.08 with
  every pair kept, and $\log_{10}\tau$ -0.35 either way. C8's 90 % intervals are therefore offset from the
  estimates, and PARAMS fails on the background bound for this reason; the widths meet every bound. The bootstrap's
  100-year burn-in adds triggering from events before the auxiliary start, which a refit can only count as
  background, so part of U1's background shift may come from the design (open check: a bootstrap without burn-in).
- **GOAL.** EM's training log-likelihood falls by 0.41 nats over U1's last 11 iterates (Results, GOAL evidence); the
  cause read from the code is untested.
- **CSEP KS convention.** The source's number-test KS on U1 (0.151) matches the KS of $\delta_1$ (0.144); the case
  fixed $\delta_2$ in advance (pycsep's calibration test), which gives 0.032 and misses C6's tolerance. The
  magnitude KS misses either way (0.135 and 0.133 against 0.076).
- **Background.** Yearly background counts vary more than a constant rate allows: dispersion index 8.6 on U1 and 3.8
  on U2 (1 for a Poisson rate); 30-day observed against expected counts give Pearson dispersion 6.5 and 5.6.
- **Isotropy.** Around El Mayor-Cucapah (M 7.2, 2010, U2 training) the $p_{ij}$-weighted offsets are elongated
  beyond 98 % of the isotropic simulated sets (eigenvalue ratio 17.4 against a median of 2.7); the other 19 large
  events lie within.
- **Short-term completeness**, as defined (maximum curvature + 0.2 in windows of 200 events), sits above $M_c$ in every
  window on both units (U1 1.3 to 1.4), so its "share above $M_c$" is 1 and carries no contrast between periods.
- The 60-day CSEP test's per-test pass rates were lost with that archive; the test's pass bounds each gap at 5 points.
- **CPU threads differ across GPU batches.** Batches E1 and E2 ran several configs side by side with
  `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2`; batches A, B and D ran one config at a time with torch's default CPU
  pool, sized from the host's cores. The configs and training settings are the same; the thread count reaches only
  CPU-side operations (dataset creation, collation), where it can change the order of floating-point sums
  [INFERENCE: no batch was run both ways]. The arm that decides C3 (U1, batch E1) and the U2 retraining (E2) both
  carry the 2-thread setting; the committed-checkpoint passes (A) and the common-set runs (B) do not.
- **Batch D gave no usable model.** Its two SanJac_10 configs hit the 90-minute limit (no scores) and four were stopped
  at start; its six configs were rerun in E1 and E2. Batch D contributes no per-event score to any cell.
- **GPU use and why E1 and E2 ran side by side.** On the slow EPYC hosts of batches B and D a single Python thread
  drove the GPU at about 30 %, which is why E1 and E2 ran their configs concurrently on one A100. E2 trained three
  SCEDC_30 configs side by side in 3,417 to 3,432 s each (batch B, one at a time: 4,974 to 5,041 s); E1 trained five
  SanJac_10 configs side by side in 9,171 to 9,210 s each, above the 90-minute limit that stopped batch D's two
  SanJac_10 configs (best epochs 47 and 72 of 100 at the stop).
- **E1 runs and the published seeds.** None of the six retrained seeds matches its published seed within ±0.001; on
  U1, seed 1554 differs most (TLL 1.0697 against 1.0494 published), while its retrained value sits next to the
  committed checkpoint's rescore (1.0702) [INFERENCE: the published seed-1554 number may come from another run of
  the source's pipeline]. The 3-seed means agree within 0.008 (U1 TLL) and 0.005 (U1 SLL).
- The cases index row (`cases/README.md`) is applied by the Lead.
- The `etas` rounding finding (x.x5 values binned both ways) could go upstream to the package's maintainers; Axel's call.
- The verdict: C3 is inconclusive on its non-neural arm (Hawkes-Gauss 0.108 behind ETAS on U1, interval -0.020 to
  0.272, one-sided $p$ 0.054 to 0.108 over block lengths), so the status is `partly-reproduced`. The AutoSTPP arm C3's
  rule selects (retrained, batch E1) puts ETAS ahead by 1.059 [0.988, 1.123], so `not-reproduced` is excluded (the
  committed checkpoints give [0.983, 1.126]). A stricter reading of the learning-rate check (a rate must beat 0.004 by
  a margin) would not change the arm, since 0.004 won by 0.052 in `val_nll`.
- C2a's tolerance (±0.001 per seed) leaves no room for GPU or library differences in a test-only pass; the case kept
  it and reports the miss, with gaps up to 0.021 (U1) and 0.092 (U2) per seed.
- The circular 30-day block bootstrap covers 0 in 454 of 500 AR(1) replications (phi = 0.8, 731 days), 90.8 %
  against the planned 93 to 97 % (`test_block_bootstrap_coverage_and_ratio`, marked xfail with this number): on
  strongly dependent days its 95 % intervals are about 4 points too narrow, so C3 and C5 read slightly liberal; the
  1-, 7- and 90-day blocks are reported beside.

## Sources

1. Stockman, S., Lawson, D., Werner, M. (2026). EarthquakeNPP: a benchmark for earthquake forecasting with neural
   point processes, [arXiv:2410.08226v3](https://arxiv.org/abs/2410.08226v3) (10 Mar 2026), reviewed on
   [OpenReview](https://openreview.net/forum?id=dIcNAg6ZuZ). Taken: Eqs. 3 to 6 and 8, Table 1 (windows, counts), §4.1
   quotes, Table 2 (CSEP pass rates and KS), App. A.2, App. C, Table 5 (training times), Table 6 (simulation times,
   daily counts), App. E and F.
2. EarthquakeNPP repository, [github.com/ss15859/EarthquakeNPP](https://github.com/ss15859/EarthquakeNPP), commit
   `26d18048e1ca8ff2b02c7016b993de48ed0760f5` (2026-07-14), MIT. Taken: the processed catalogs and region files, the
   ETAS configurations and stored outputs, `out_metrics.csv` (the numbers behind Figs. 2 and 3), `environment.yml`,
   `run_pycsep_tests.py` (grids; SCEDC means SCEDC_20), the dataset licences in its README.
3. AutoSTPP fork at `e3526bd0a875` ([ss15859/AutoSTPP](https://github.com/ss15859/AutoSTPP), MIT): DeepSTPP and AutoSTPP
   configurations, `Makefile` (`run_stpp_earthquakeNPP`), `create_dataset.py` (raw magnitude cut, auxiliary period in
   training), `run_stpp.py` (best model saved to and tested from `output_data/<experiment>/best.ckpt`),
   `src/models/lightning/stpp.py` (per-batch `lls-*.pt` files), `collate_results.py` (per-event scores), the committed
   checkpoints `output_data/*_autoint_stpp_seed_*/best.ckpt`. Neural_stpp fork `7e48bb3d2247` (CC BY-NC 4.0), SMASH
   `2922ad975c29`, DSTPP fork `81e5885f7ea6`.
4. Mizrahi, L., Nandan, S., Wiemer, S. (2021). Embracing data incompleteness for better earthquake forecasting. JGR
   Solid Earth 126, e2021JB022379, [arXiv:2105.00888v3](https://arxiv.org/abs/2105.00888). Taken: the kernel (Eq. 3),
   the EM inversion, the branching ratio (Eq. 29), the completeness method (after Clauset et al.), synthetic recovery
   (§4.3, Fig. 3), parameter drift with training length (§6.3, Fig. 6), the pair cutoff's effect on $\rho$.
5. Mizrahi, L., Schmid, N., Han, M. etas, [github.com/lmizrahi/etas](https://github.com/lmizrahi/etas) (MIT), version
   4.1.0 on [PyPI](https://pypi.org/project/etas/), commit `a644aae6c5` (2026-12-08),
   [doi:10.5281/zenodo.6583992](https://doi.org/10.5281/zenodo.6583992). Taken: `inversion.py` (pair rule,
   `round_half_up`), `evaluation.py` (per-event scores and their known limitation), `simulation.py`
   (`generate_catalog`, magnitudes above $M_c - \Delta m/2$), `mc_b_est.py` (`estimate_mc`, `estimate_beta_tinti`),
   `plots.py` (`convert_reference_magnitude`, read and left unused), the 4.0 changelog (speed-up, timings, agreement
   with 3.x) and `benchmarks/bench_inversion.py`.
6. Mizrahi, L., Nandan, S., Wiemer, S. (2021). The effect of declustering on the size distribution of mainshocks.
   Seismological Research Letters, [doi:10.1785/0220200231](https://doi.org/10.1785/0220200231). The inversion's
   reference article.
7. Veen, A., Schoenberg, F. P. (2008). Estimation of space-time branching process models in seismology using an
   EM-type algorithm. JASA 103(482), 614-624, [doi:10.1198/016214508000000148](https://doi.org/10.1198/016214508000000148).
8. Ogata, Y. (1988). Statistical models for earthquake occurrences and residual analysis for point processes. JASA
   83(401), 9-27. Ogata, Y. (1998). Space-time point-process models for earthquake occurrences. AISM 50(2), 379-402.
   Temporal ETAS, residual analysis, the space-time model.
9. Utsu, T., Ogata, Y., Matsu'ura, R. S. (1995). The centenary of the Omori formula for a decay law of aftershock
   activity. J. Phys. Earth 43, 1-33. Utsu, T., Seki, A. (1955); Utsu, T. (1970): productivity and zone scaling.
10. Gutenberg, B., Richter, C. F. (1944). Frequency of earthquakes in California. BSSA 34, 185-188. Aki, K. (1965),
    Bull. Earthq. Res. Inst. 43, 237-239; Tinti, S., Mulargia, F. (1987). BSSA 77(6), 2125-2134: b-value estimators.
11. Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika 58(1), 83-90.
12. Daley, D. J., Vere-Jones, D. (2004). Scoring probability forecasts for point processes: the entropy score and
    information gain. Journal of Applied Probability 41A, 297-312.
13. Savran, W. H. et al. (2020). Pseudoprospective evaluation of UCERF3-ETAS forecasts during the 2019 Ridgecrest
    sequence. BSSA 110(4), 1799-1817: catalog-based CSEP tests. Savran, W. H. et al. (2022). pyCSEP. SRL 93(5),
    2858-2870; pycsep 0.8.2 on PyPI.
14. Helmstetter, A., Kagan, Y. Y., Jackson, D. D. (2007). High-resolution time-independent grid-based forecast for
    M >= 5 earthquakes in California. SRL 78(1), 78-86: adaptive smoothed seismicity.
15. Wells, D. L., Coppersmith, K. J. (1994). New empirical relationships among magnitude, rupture length, rupture
    width, rupture area, and surface displacement. BSSA 84(4), 974-1002: the pair cutoff.
16. Clauset, A., Shalizi, C. R., Newman, M. E. J. (2009). Power-law distributions in empirical data. SIAM Review
    51(4), 661-703. Wiemer, S., Wyss, M. (2000). BSSA 90(4), 859-869: maximum curvature.
17. Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. Annals of Statistics
    17, 1217-1241. Politis, D. N., Romano, J. P. (1992), the circular block bootstrap. Holm, S. (1979). Scandinavian
    Journal of Statistics 6, 65-70.
18. Zhou, Z., Yang, X., Rossi, R., Zhao, H., Yu, R. (2022). Neural point process for learning spatiotemporal event
    dynamics. L4DC, PMLR 168, 777-789 (DeepSTPP). Zhou, Z., Yu, R. (2024). Automatic integration for spatiotemporal
    neural point processes. NeurIPS 36 (AutoSTPP). Chen, R. T. Q., Amos, B., Nickel, M. (2021). Neural
    spatio-temporal point processes. ICLR (NSTPP). Yuan, Y. et al. (2023). Spatio-temporal diffusion point processes.
    KDD (DSTPP). Li, Z. et al. (2023), [arXiv:2310.16310](https://arxiv.org/abs/2310.16310) (SMASH).
19. Ross, Z. E., Trugman, D. T., Hauksson, E., Shearer, P. M. (2019). Searching for hidden earthquakes in Southern
    California. Science 364, 767-771 (QTM). White, M. C. A., Ben-Zion, Y., Vernon, F. L. (2019). JGR Solid Earth
    124(7), 6908-6930. SCEDC (2013), [doi:10.7909/C3WD3xH1](https://doi.org/10.7909/C3WD3xH1); SCSN,
    [doi:10.7914/SN/CI](https://doi.org/10.7914/SN/CI); licence on the
    [AWS open data registry](https://registry.opendata.aws/southern-california-earthquakes/).
20. Dascher-Cousineau, K. et al. (2023). Using deep learning for flexible and scalable earthquake forecasting. GRL
    50(17), e2023GL103909: a temporal NPP ahead of temporal ETAS, counter-evidence noted by the claimed-pass reviews
    (abstract only).
21. RunPod, [GPU pricing](https://www.runpod.io/pricing), page updated 2026-12-11, read 2026-12-17: A100 SXM $2.19,
    A100 PCIe $2.09, L40S $1.09 per hour. GPU type ids from the API schema in
    [runpod/docs](https://raw.githubusercontent.com/runpod/docs/main/api-reference/openapi.json), read 2026-12-17.
22. PyTorch Lightning 2.1.4, `callbacks/model_checkpoint.py` (version counter on by default) and its checkpoint loader
    (`torch.load` without `weights_only`), as read by the independent plan review.
