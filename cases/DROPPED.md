# Dropped candidates

Funnel (2026-12-16 to 2026-12-20): scanned about 170 (approximate), verified 35, judged 23, kept 10, built 12.

How the counts are made:

- Scanned: the sum of what the five search agents and the 14/14 theory search report, Science/NLP/vision 21, stats/causal/finance about 22, tabular/recsys/sports about 35, time series/decisions about 33 (about 20 opened plus about 13 named), Kaggle about 45 competitions opened, 14/14 theory search about 14 screened. Every figure except the first is approximate, and one idea can appear in two families. The first 14/14 search (evidence) reports 12 searches and about 16 pages read and gives no candidate count, so it adds nothing.
- Verified: shortlisted ideas with a primary-source claim located and a data URL checked. The five candidate tables hold 7, 7, 8, 7 and 8 rows; two ideas appear twice (linear forecasters, Million Song Dataset item kNN), so 35 distinct.
- Judged: the 23 candidates sent to the claimed-pass judges (A1 to A6, B1 to B6, C1 to C7, D1 to D4).
- Kept: the judges recommended keeping 18; the owner then rejected 8 of them on 2026-12-16, which leaves 10.
- Built: 12 cases in `cases/`, namely those 10, `etas-vs-neural-point-processes` (found by the 14/14 searches) and `inventory-sde-vs-xgboost-cqr` (the founding case, outside the funnel).

The artifacts name fewer drops than they count: Science/NLP/vision names 12 of its 14 drops, stats/causal/finance names 10 of its 15, and the Kaggle scan names 14 competitions out of about 45 opened. Unnamed items have no row below.

Date column: the check date of the artifact that records the decision (2026-12-16 for the scan, verify and judge stages and for the owner's rejections, 2026-12-17 for the 14/14 searches).

| Candidate | Stage dropped | Reason | Source of the decision | Date |
|---|---|---|---|---|
| lalonde-overlap-before-estimator | owner | owner-rejected: judge kept it at 9/14 | Axel's owner review; src-JudgeC.md | 2026-12-16 |
| ltsf-linear-closed-form | owner | owner-rejected: judge kept it at 9/14 | Axel's owner review; src-JudgeA.md | 2026-12-16 |
| hierarchical-mint-reconciliation (mint-reconciliation) | owner | owner-rejected: judge kept it at 7/14 | Axel's owner review; src-JudgeB.md | 2026-12-16 |
| gefcom2012-load-parametric | owner | owner-rejected: judge kept it at 7/14 | Axel's owner review; src-JudgeD.md | 2026-12-16 |
| chess-elo-plus-plus | owner | owner-rejected: judge kept it at 7/14 | Axel's owner review; src-JudgeD.md | 2026-12-16 |
| kalman-adaptive-load-forecasting | owner | owner-rejected: judge kept it at 6/14 (conditional) | Axel's owner review; src-JudgeB.md | 2026-12-16 |
| greedy-contextual-bandit | owner | owner-rejected: judge kept it at 6/14 (low priority) | Axel's owner review; src-JudgeB.md | 2026-12-16 |
| gzip-knn-text-classification | owner | owner-rejected: judge kept it at 6/14 as a cautionary case | Axel's owner review; src-JudgeA.md | 2026-12-16 |
| hnn-second-order-bias | claimed-judge | weak-evidence: claimed pass 5/14, no uncertainty, a Python 3.12 rewrite needed, headline reverses on chain pendulums | src-JudgeA.md | 2026-12-16 |
| sasrec-loss-matched-to-metric | claimed-judge | weak-evidence: claimed pass 3/14, the training loss explains BERT4Rec's lead (gSASRec reports the same effect), Python 3.12 rewrite needed | src-JudgeC.md | 2026-12-16 |
| virtue-of-complexity-simple-rule | claimed-judge | claim-reversed: claimed pass 8/14; an unreviewed out-of-sample retest puts both rules behind buy-and-hold | src-JudgeC.md | 2026-12-16 |
| ease-closed-form-recommender | claimed-judge | merged: claimed pass 5/12 with the BASE gate (ML-20M is the dataset where EASE loses to tuned iALS); EASE became an arm of ncf-vs-dot-product | src-JudgeB.md | 2026-12-16 |
| santa-workshop-2019-mip | claimed-judge | cost: claimed pass 6/10, the optimality proof needed a commercial MIP solver for about a day | src-JudgeD.md | 2026-12-16 |
| ntk-kernel-vs-random-forest-uci | verify | weak-evidence: margin over random forest 0.39 points, baselines from 2014 and not re-run with an equal budget | src-FindScienceNlpVision.md | 2026-12-16 |
| forecast-combination-equal-weights-spf | verify | weak-evidence: tables 2 and 3 cells not extracted, panel filtered from 94 forecasters to 31, about 60 to 110 quarterly target dates | src-FindStatsCausalFinance.md | 2026-12-16 |
| ihdp-simple-learners-vs-deep-cate | verify | weak-evidence: the claim is qualitative, IHDP is simulated with about 700 units, CFR and baseline numbers not located | src-FindStatsCausalFinance.md | 2026-12-16 |
| tabular-trees-vs-deep-subset | verify | weak-evidence: well-known result, the deep-model tuning budget decides the gap, per-source licences vary | src-FindTabularRecsysSports.md | 2026-12-16 |
| ml10m-tuned-mf-vs-published-sota | verify | cost: the tie needs Bayesian MF at d=512 with MCMC; SGD MF at d=64 gives 0.7756 | src-FindTabularRecsysSports.md | 2026-12-16 |
| tennis-elo-vs-ml-atp | verify | licence: data is CC BY-NC-SA 4.0 on a mirror, the primary repository returned 404, and without odds only rank-based baselines exist | src-FindTabularRecsysSports.md | 2026-12-16 |
| ars-linear-policy-vs-sac-ppo | verify | weak-evidence: unverified, the paper used v1 environments, seed variance is large, SAC wins HalfCheetah, SAC at 300k steps costs about 1.5 h | src-FindTimeSeriesDecisions.md | 2026-12-16 |
| m3m4-theta-comb-vs-global-gbm | verify | weak-evidence: unverified, a tuned global model likely wins (N-BEATS is 11 % better on OWA) | src-FindTimeSeriesDecisions.md | 2026-12-16 |
| taxi-destination-centroid-softmax | verify | weak-evidence: the authors' bidirectional RNN wins on their larger test (2.60 against 2.81), 320 test points | src-FindKaggle.md | 2026-12-16 |
| walmart-store-sales-calendar-shift | verify | login-required: data needs a Kaggle login, and the winner's six-model average is not minimal | src-FindKaggle.md | 2026-12-16 |
| ames-log-linear-vs-gbm | verify | weak-evidence: unverified, no private leaderboard and no top write-up read | src-FindKaggle.md | 2026-12-16 |
| bike-sharing-log-casual-registered | verify | weak-evidence: unverified, no primary write-up, public and private leaderboards share the same rows | src-FindKaggle.md | 2026-12-16 |
| Boarding-school flu SEIR (Royal Society Interface 2024) | scan | weak-evidence: the classic SEIR fails to fit and there is no ML baseline | src-FindScienceNlpVision.md | 2026-12-16 |
| ECDC ILI benchmark (medRxiv 2026) | scan | weak-evidence: preprint, SEIR is highly polarised with no win | src-FindScienceNlpVision.md | 2026-12-16 |
| FluSight (Reich 2019) | scan | claim-reversed: statistical models scored slightly above mechanistic ones | src-FindScienceNlpVision.md | 2026-12-16 |
| Measles LASSO versus TSIR (Lau 2022) | scan | weak-evidence: LASSO is the simple model that wins, code in R, results in figures, licence unconfirmed | src-FindScienceNlpVision.md | 2026-12-16 |
| Jiang's own BERT comparison | scan | merged: absorbed into gzip-knn-text-classification | src-FindScienceNlpVision.md | 2026-12-16 |
| SINDy (Brunton 2016) | scan | weak-evidence: seen as a name only, unread | src-FindScienceNlpVision.md | 2026-12-16 |
| Thiry et al. patch dictionaries | scan | weak-evidence: seen as a name only, unread | src-FindScienceNlpVision.md | 2026-12-16 |
| McGreivy and Hakim, weak baselines in PDE ML | scan | weak-evidence: seen as a name only, unread | src-FindScienceNlpVision.md | 2026-12-16 |
| fastText | scan | weak-evidence: seen as a name only, unread | src-FindScienceNlpVision.md | 2026-12-16 |
| DLinear paper (arXiv 2205.13504) | scan | weak-evidence: seen as a name only, unread | src-FindScienceNlpVision.md | 2026-12-16 |
| KAN versus MLP | scan | weak-evidence: seen as a name only, unread | src-FindScienceNlpVision.md | 2026-12-16 |
| TabPFN-TS | scan | weak-evidence: seen as a name only, unread | src-FindScienceNlpVision.md | 2026-12-16 |
| CUPED on a public experiment | scan | weak-evidence: the headline numbers (Bing, 45 to 52 % variance cut) are private, public reproductions report 0.04 to 2.5 % | src-FindStatsCausalFinance.md | 2026-12-16 |
| Kelly sizing on football odds | scan | licence: football-data.co.uk forbids automated bots and data training use | src-FindStatsCausalFinance.md | 2026-12-16 |
| Benford detection | scan | weak-evidence: no primary source with labelled public ground truth | src-FindStatsCausalFinance.md | 2026-12-16 |
| Ledoit-Wolf stand-alone | scan | merged: extra arms of naive-diversification | src-FindStatsCausalFinance.md | 2026-12-16 |
| Danish fire losses (POT) | scan | merged: optional check of garch-evt-tail-risk, one sample with no honest out-of-sample test | src-FindStatsCausalFinance.md | 2026-12-16 |
| DML on 401(k) | scan | weak-evidence: no ground truth for the effect | src-FindStatsCausalFinance.md | 2026-12-16 |
| HAR-RV | scan | weak-evidence: data or number location unchecked | src-FindStatsCausalFinance.md | 2026-12-16 |
| Minnesota BVAR | scan | weak-evidence: data or number location unchecked | src-FindStatsCausalFinance.md | 2026-12-16 |
| Volatility-managed portfolios | scan | weak-evidence: data or number location unchecked | src-FindStatsCausalFinance.md | 2026-12-16 |
| Insurance GLM versus GBM | scan | weak-evidence: data or number location unchecked | src-FindStatsCausalFinance.md | 2026-12-16 |
| MSLR-WEB30K / LambdaMART versus neural rankers | scan | licence: the data page requires accepting an online agreement and serves OneDrive links | src-FindTabularRecsysSports.md | 2026-12-16 |
| Elo-MMR versus TrueSkill and Glicko | scan | licence: data scraped from site APIs with unclear terms, code in Rust | src-FindTabularRecsysSports.md | 2026-12-16 |
| Tennis odds from tennis-data.co.uk | scan | licence: the site restricts use to private individuals and forbids automated scraping and data training | src-FindTabularRecsysSports.md | 2026-12-16 |
| FasterRisk versus RiskSLIM | scan | weak-evidence: black-box comparison unread, summary only | src-FindTabularRecsysSports.md | 2026-12-16 |
| March Mania and other Kaggle-only data | scan | login-required: data only on Kaggle | src-FindTabularRecsysSports.md | 2026-12-16 |
| Lago et al., LEAR versus DNN for electricity prices | scan | claim-reversed: the DNN wins by about 10 % rMAE | src-FindTimeSeriesDecisions.md | 2026-12-16 |
| M5 LightGBM with Tweedie objective | scan | cost: a capacity-wins regime whose full run exceeds the CPU budget | src-FindTimeSeriesDecisions.md | 2026-12-16 |
| Call-centre delay prediction (Senderovich et al.) | scan | weak-evidence: the paper uses 2011 bank data, the public files are the 1999 data | src-FindTimeSeriesDecisions.md | 2026-12-16 |
| Square-root staffing against ML | scan | weak-evidence: no public dataset with a staffing ground truth | src-FindTimeSeriesDecisions.md | 2026-12-16 |
| Thompson sampling (Chapelle and Li 2011) | scan | weak-evidence: data not shown public, paper unopened | src-FindTimeSeriesDecisions.md | 2026-12-16 |
| Google Flu Trends against lagged CDC data | scan | weak-evidence: data availability unchecked | src-FindTimeSeriesDecisions.md | 2026-12-16 |
| TD3+BC offline RL | scan | cost: GPU-scale training, unopened | src-FindTimeSeriesDecisions.md | 2026-12-16 |
| Higgs Boson ML | scan | weak-evidence: heavy winning solutions (70 dropout networks; a Regularized Greedy Forest blend), the CERN Open Data record returned 504 | src-FindKaggle.md | 2026-12-16 |
| Instacart (F1 optimisation) | scan | login-required: original data URLs are dead (404 and 403), winners are LightGBM blends | src-FindKaggle.md | 2026-12-16 |
| Amazon Employee Access | scan | weak-evidence: blends of many models or a leak declared in the write-up | src-FindKaggle.md | 2026-12-16 |
| NYC Taxi Trip Duration | scan | weak-evidence: blends of many models or a leak declared in the write-up | src-FindKaggle.md | 2026-12-16 |
| Taxi II | scan | weak-evidence: blends of many models or a leak declared in the write-up | src-FindKaggle.md | 2026-12-16 |
| Don't Overfit II | scan | weak-evidence: the winner used public-leaderboard probing | src-FindKaggle.md | 2026-12-16 |
| Santa 2020 | scan | claim-reversed: LightGBM trained on game logs beat the UCB-style agents (1442 against 952) | src-FindKaggle.md | 2026-12-16 |
| Santa 2017 Gift Matching | scan | cost: 1M children exceed a one-hour laptop budget | src-FindKaggle.md | 2026-12-16 |
| Santa 2017 Uncertain Bags | scan | weak-evidence: the top entries probed the leaderboard | src-FindKaggle.md | 2026-12-16 |
| OSIC | scan | weak-evidence: first place is an EfficientNet plus quantile-regression blend | src-FindKaggle.md | 2026-12-16 |
| Web Traffic | scan | login-required: data needs a Kaggle login, median and log1p models stay close to heavy top entries only | src-FindKaggle.md | 2026-12-16 |
| M5 (Kaggle) | scan | claim-reversed: gradient boosting dominates, a counter-example | src-FindKaggle.md | 2026-12-16 |
| Africa Soil | scan | weak-evidence: first place is a hand-weighted ensemble | src-FindKaggle.md | 2026-12-16 |
| Santander Customer Transaction | scan | weak-evidence: the winning trick depends on synthetic rows in the test set, a leak | src-FindKaggle.md | 2026-12-16 |
| Extremized log-odds pooling (Good Judgment Project) | claimed-judge | weak-evidence: scored 10/14 by the search agent (below ETAS 11/14); the rule wins on the tournament crowd and loses on a second crowd | src-Seek14Evidence.md | 2026-12-17 |
| EMOS in EUPPBench | claimed-judge | weak-evidence: scored 9/14 by the search agent, five criteria at 1 | src-Seek14Evidence.md | 2026-12-17 |
| IDR / EasyUQ | claimed-judge | weak-evidence: scored 9/14 by the search agent, BASE and THEORY at 1 | src-Seek14Theory.md | 2026-12-17 |
| Pareto/NBD CLV benchmark | claimed-judge | weak-evidence: scored 7/14 by the search agent, UNC 0 | src-Seek14Theory.md | 2026-12-17 |
| killivion/GEFCOM2014 | scan | weak-evidence: its README says the gain over recency-weighted climatology "is not established" (month-level p = 0.12) | src-Seek14Evidence.md | 2026-12-17 |
| Jung et al. 2020 | scan | weak-evidence: private dataset, mainly point metrics | src-Seek14Evidence.md | 2026-12-17 |
| Burk et al. survival benchmark | scan | weak-evidence: Cox ties ML, estimated about 7/14, COST 0 from 20,000 tuning runs | src-Seek14Theory.md | 2026-12-17 |
| Buttler et al. newsvendor meta-analysis | scan | weak-evidence: no dominant model and no intervals, estimated about 6/14 | src-Seek14Theory.md | 2026-12-17 |
| Rasp and Lerch, Schulz and Lerch post-processing | scan | weak-evidence: EMOS is the baseline and the networks win, numbers unread | src-Seek14Theory.md | 2026-12-17 |
| Walz et al. 2024 Africa precipitation | scan | claim-reversed: the CNN with EasyUQ beats the statistical methods | src-Seek14Theory.md | 2026-12-17 |
| Kalman versus LSTM papers | scan | weak-evidence: generic papers with weak baselines | src-Seek14Theory.md | 2026-12-17 |
| Sports Elo repositories | scan | merged: the repository already has soccer-elo-ordered-logit | src-Seek14Theory.md | 2026-12-17 |

The two 14/14 searches (src-Seek14Evidence.md, src-Seek14Theory.md) found no candidate above 11/14 in a claimed pass. The best was ETAS against five neural point processes at 11/14, built as `etas-vs-neural-point-processes` (verified 9/14). The runners-up and their claimed scores: extremized log-odds pooling in the Good Judgment Project 10/14, EMOS in EUPPBench 9/14, IDR / EasyUQ 9/14, the Pareto/NBD CLV benchmark 7/14.
