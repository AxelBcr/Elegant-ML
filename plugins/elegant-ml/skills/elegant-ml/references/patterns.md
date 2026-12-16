# Patterns of elegant solutions

Recurring shapes of elegant solutions. Each entry gives the shape, the classic result behind it, the problem
features that call for it, the usual trap and a reference. Use them two ways: to turn a problem card into search
angles (skill `find-elegant`), and to recognise what makes a candidate elegant (skill `judge-elegance`).

## Contents

1. Decide on the cost directly
2. A mechanism with few parameters
3. Shrinkage and pooling
4. Invariance and symmetry
5. Calibration wrappers
6. Reformulate the target
7. Closed forms and convex reformulations
8. Laws of large numbers and of extremes
9. Validation that mirrors deployment
10. Choosing the regime: when capacity is the elegant answer

## 1. Decide on the cost directly

- **Shape**: optimise the decision's cost directly; or prove that a specific forecast
  (a quantile, an expectation) is exactly what the cost-optimal decision needs.
- **Classic results**: the newsvendor critical fractile, order up to $F^{-1}\big(b/(b+h)\big)$ with $b$ the
  underage and $h$ the overage cost (Arrow, Harris, Marschak 1951); base-stock optimality without a fixed order cost
  (Bellman, Glicksberg, Gross 1955) and $(s,S)$ optimality with one (Scarf 1960); Smart Predict-then-Optimize and its
  SPO+ loss (Elmachtoub and Grigas, arXiv:1710.08005); task-based end-to-end learning (Donti, Amos, Kolter,
  arXiv:1703.04529); from predictive to prescriptive analytics (Bertsimas and Kallus, arXiv:1402.5481).
- **Calls for**: a downstream decision with asymmetric costs, constraints or a horizon; a forecast loss that differs
  from the decision cost.
- **Trap**: a better forecast loss taken as evidence of better decisions. Policy search over a few interpretable
  policy parameters (a base-stock level tuned on simulated cost) is often the strongest end-to-end baseline.

## 2. A mechanism with few parameters

- **Shape**: write the data-generating mechanism and estimate its few parameters: an SDE (Ornstein-Uhlenbeck mean
  reversion, geometric Brownian motion), a state-space model with a Kalman filter, compartmental models (SIR), a
  queue, a physical law with a learned residual.
- **Classic results**: OU process and its exact Gaussian transition; Kalman filtering (Kalman 1960); Little's law
  $L = \lambda W$ (Little 1961); physics-informed learning (Raissi, Perdikaris, Karniadakis, arXiv:1711.10561).
- **Calls for**: small data, a known mechanism, extrapolation outside the training range, a need to explain.
- **Trap**: a mechanism whose assumptions fail on the data (check residuals, stationarity, the sign and size of the
  estimated parameters against domain knowledge).

## 3. Shrinkage and pooling

- **Shape**: many related units with few observations each borrow strength from each other.
- **Classic results**: James-Stein shrinkage dominates the per-unit mean in three or more dimensions (James and
  Stein 1961; Efron and Morris 1977); hierarchical Bayesian models with partial pooling (Gelman et al., Bayesian Data
  Analysis, free PDF at http://www.stat.columbia.edu/~gelman/book/); ridge and the empirical Bayes view.
- **Calls for**: many short series, rare categories, small groups.
- **Trap**: pooling units that are not exchangeable; check that the groups share structure.

## 4. Invariance and symmetry

- **Shape**: build the problem's known symmetries into the model, so the data is spent on what remains unknown:
  equivariant layers, set functions, dimensionless groups, augmentation that encodes a known invariance.
- **Classic results**: Buckingham's pi theorem (dimensional analysis); Deep Sets for permutation invariance (Zaheer
  et al., arXiv:1703.06114); geometric deep learning (Bronstein et al., arXiv:2104.13478).
- **Calls for**: physical units, sets or graphs, images, any transformation that leaves the answer unchanged.
- **Trap**: imposing an invariance the data breaks (seasonal asymmetry, orientation that matters).

## 5. Calibration wrappers

- **Shape**: keep any point or quantile model and calibrate its uncertainty afterwards with a guarantee or a check.
- **Classic results**: conformal prediction (Vovk, Gammerman, Shafer 2005; tutorial by Angelopoulos and Bates,
  arXiv:2107.07511); conformalized quantile regression (Romano, Patterson, Candes, arXiv:1905.03222); adaptive
  conformal inference for shifting data (Gibbs and Candes, arXiv:2106.00170); temperature scaling (Guo et al.,
  arXiv:1706.04599); proper scoring rules (Gneiting and Raftery 2007).
- **Calls for**: a decision that depends on the uncertainty; a black-box model that is otherwise fine.
- **Trap**: marginal coverage per step mistaken for joint coverage over a horizon; exchangeability assumed on time
  series.

## 6. Reformulate the target

- **Shape**: change what is predicted so that the problem becomes simple: logs for multiplicative effects, ratios,
  residuals from a strong simple baseline, a variance-stabilising transform, a count likelihood (Poisson, negative
  binomial, Tweedie) for intermittent demand.
- **Classic results**: Box-Cox transforms (Box and Cox 1964); the delta method for derived quantities; Tweedie
  objectives in gradient boosting for zero-inflated sales.
- **Calls for**: heteroscedastic or multiplicative data, many zeros, a known baseline that explains most variance.
- **Trap**: back-transforming a mean forecast without the bias correction.

## 7. Closed forms and convex reformulations

- **Shape**: replace search, simulation or iterative training with a closed form, a conjugate update, or a convex
  program with a global optimum.
- **Classic results**: conjugate priors; exact discretisation of linear SDEs (the OU transition replaces
  Euler-Maruyama without discretisation error); linear and quadratic programming duality (Boyd and Vandenberghe,
  Convex Optimization, free at https://web.stanford.edu/~boyd/cvxbook/).
- **Calls for**: a heavy numerical method applied to a problem with known structure.
- **Trap**: a closed form that holds only under assumptions the problem breaks (nonlinearity, constraints).

## 8. Laws of large numbers and of extremes

- **Shape**: let a limit theorem or an empirical law fix the form of the model.
- **Classic results**: the central limit theorem and the delta method for error bars; extreme value theory
  (generalised extreme value and generalised Pareto tails, Coles 2001) for rare events; power laws and their honest
  fitting (Clauset, Shalizi, Newman, arXiv:0706.1062); the Kelly criterion for sizing repeated bets (Kelly 1956).
- **Calls for**: tails, maxima, risk, long-tailed popularity, repeated decisions under uncertainty.
- **Trap**: a power law claimed from a straight line on a log-log plot; a Gaussian tail used for risk.

## 9. Validation that mirrors deployment

- **Shape**: the evaluation reproduces how the model will be used: time-ordered splits with the real forecast
  origin and horizon, grouped splits for repeated entities, adversarial validation to detect train/test shift, the
  judged metric computed exactly as in deployment.
- **Calls for**: every problem; many Kaggle wins come from this alone.
- **Trap**: random K-fold on time series; tuning on the public leaderboard.

## 10. Choosing the regime: when capacity is the elegant answer

Structure wins on small data with a known mechanism; capacity wins with abundant data and an unknown mechanism.
Tree ensembles remain strong on tabular data (Grinsztajn, Oyallon, Varoquaux, arXiv:2207.08815), and gradient
boosting dominated the M5 forecasting competition across tens of thousands of series. The elegant move is to say
which regime the problem is in, with the evidence (data size per unit, how well the mechanism's residuals behave),
and to pick the least machinery that the regime allows.
