# Frozen choices (written before any model run)

**Judged metric**: out-of-sample RMSE in MPa (MAE and R2 reported too).

**Validation**: 5-fold x 5 repeats, folds are *groups of identical mixes* (same 7 mix components; the same mix is
measured at several ages, so row-wise CV leaks). Random row-wise CV is reported as a secondary, leak-prone view.
No time order exists in the data, so no time-ordered split is possible (stated limit).

**Arms**
- mean (floor); ridge on raw 8 features + log(age) (linear baseline)
- XGBoost, tuned (grouped scheme only; row-wise view uses fixed params; budget cut from 12 to 8 configs after a
  first launch proved too slow, before any result was seen): 8 random-search configs, 3-fold grouped inner CV inside every outer training fold (strongest baseline)
- sklearn GradientBoostingRegressor, fixed params (second tree reference)
- **Primary claim model "Abrams3"**: f = A exp(-B w/c) * t/(tau+t)   (3 parameters, water/cement only, fit by least
  squares in MPa)
- Abrams3-power: age term t^k instead (3 parameters)
- Extensions (exploratory, not the claim as worded): Abrams5 = w/(c + ks*slag + kf*flyash) with same age term (5);
  Abrams6 = Abrams5 with exp(gamma*SP/binder) (6); hybrid = Abrams5 + XGBoost on its residuals.

**Decision rule for "about as well as gradient-boosted trees"** (fixed now): Abrams3 holds if the cluster-bootstrap
95% CI of RMSE(Abrams3)/RMSE(tuned XGBoost) has upper bound <= 1.10. "Does not hold" if the lower bound > 1.10.
Otherwise inconclusive. The same rule is applied to Abrams5/6 and reported as "holds only under conditions".

**Uncertainty**: cluster (mix) bootstrap over rows for ratios; sd over repeats; split-conformal 90% intervals
(75/25 grouped split inside training fold, absolute residual) with coverage and width checked out of fold.

**Extras**: parameter recovery on simulated data; learning curve over training-set size; ablations of age form and
binder definition.

**Data**: UCI id 165 zip, sha256 recorded on first download by fetch_data.py, then checked on later runs.
**Compute**: single thread, budget 15 min.
