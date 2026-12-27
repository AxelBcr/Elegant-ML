# Cases

One folder per case: `README.md` is the write-up (template and rules in the `write-case` skill), the uv project
beside it is the reproduction (`reproduce-case` skill). Scores come from the `judge-elegance` rubric: claimed from the
primary source, verified by an independent judge after the reproduction (n/a until that pass). Each write-up opens with
an "At a glance" card; candidates that never became cases are listed with the stage and reason in
[DROPPED.md](DROPPED.md).

| Case | Domain | Status | Claimed | Verified | Updated |
|---|---|---|---|---|---|
| [Forecast accuracy versus decision cost: XGBoost + CQR against a seasonal OU SDE](inventory-sde-vs-xgboost-cqr/README.md) | inventory control | not-reproduced | 6/14 | 7/14 | 2026-12-17 |
| [Two whole numbers against FunSearch: online bin packing](bin-packing-two-thresholds/README.md) | online decisions (packing) | not-reproduced | 7/14 | 11/14 | 2026-12-27 |
| [ETAS, a nine-parameter Hawkes process, against five neural point processes for earthquake forecasting](etas-vs-neural-point-processes/README.md) | earthquake forecasting | partly-reproduced | 11/14 | 9/14 | 2026-12-20 |
| [Tail risk from a theorem: a GARCH filter plus a generalised Pareto tail for VaR and expected shortfall](garch-evt-tail-risk/README.md) | financial risk measurement | reproduced | 10/14 | 8/14 | 2026-12-17 |
| [The error metric picks the winner on intermittent spare-parts demand](intermittent-demand-metric-decides/README.md) | intermittent demand and inventory | not-reproduced | 4/14 | 7/14 | 2026-12-17 |
| [In-season batting averages: James-Stein shrinkage against the MLE, empirical Bayes and boosted trees](james-stein-batting-averages/README.md) | sports analytics (empirical Bayes) | partly-reproduced | 7/14 | 9/14 | 2026-12-17 |
| [Item-based nearest neighbours with an asymmetric cosine, the Million Song Dataset Challenge winner, against EASE and iALS](msd-item-knn-asymmetric/README.md) | recommender systems | partly-reproduced | 9/14 | 11/14 | 2026-12-17 |
| [1/N against optimised portfolios: naive diversification judged out of sample](naive-diversification/README.md) | portfolio choice | not-reproduced | 8/14 | 9/14 | 2026-12-17 |
| [A tuned dot product against learned MLP similarities (NCF) on MovieLens 1M](ncf-vs-dot-product/README.md) | recommender systems | reproduced | 4/14 | 5/14 | 2026-12-17 |
| [Finite elements with an a priori error theory against physics-informed neural networks](pinn-vs-finite-elements/README.md) | scientific computing (PDEs) | not-reproduced | 7/14 | 11/14 | 2026-12-17 |
| [Elo ratings and an ordered logit fitted on the RPS, against the boosted-tree winner of the 2017 Soccer Prediction Challenge](soccer-elo-ordered-logit/README.md) | sports forecasting | not-reproduced | 9/14 | 10/14 | 2026-12-17 |
| [Symbolic regression on Feynman laws: exact recovery and the target noise at which it stops](symbolic-regression-physical-laws/README.md) | scientific discovery | not-reproduced | 7/14 | 8/14 | 2026-12-20 |
| [Temperature scaling: one fitted scalar against binning and matrix calibrators for deep image classifiers](temperature-scaling-calibration/README.md) | probabilistic classification | partly-reproduced | 9/14 | 11/14 | 2026-12-17 |

A verified score sits beside its verdict in the write-up: a total in the elegant band can still read "simplification"
when the method loses to a strong baseline beyond noise (the rubric's BASE gate), as in the GARCH-EVT and PINN cases.
