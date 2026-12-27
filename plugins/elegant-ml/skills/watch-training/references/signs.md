# What to log for each family of models

The page judges any model scored on validation examples. Beyond that, each family has signs of its own. Log them with
`run.step(name=value)` or `run.eval(..., name=value)`: each name gets a curve in the Engine tab, and `guides` draws a level.

Labels: *measured* means a published measurement, *practice* a documented habit, *rule of thumb* a figure to compare
with your own healthy runs. The alarms of `watch.py` cover the first two families only; the rest is for you to read.

| Family | The step | Look at first | Then log | Worrying | Source |
|---|---|---|---|---|---|
| Neural networks | step | error against the rival, by class | per layer, size of the update over size of the weight | far from 0.001 (rule of thumb) | [CS231n](https://cs231n.github.io/neural-networks-3/) |
| | | | share of steps where the gradient is clipped | over half (practice) | [Tuning Playbook](https://github.com/google-research/tuning_playbook) |
| | | | activations at zero, layer by layer | a layer that is all zeros; a histogram of the whole network hides it (measured) | [Cockpit](https://arxiv.org/abs/2102.06604) |
| Boosting, forests | tree | training and validation error per tree | trees since the best one | many (practice) | [XGBoost](https://xgboost.readthedocs.io/en/stable/tutorials/param_tuning.html) |
| | | | importance by shuffling a column, in training and in validation | useful in training only (practice); twin columns look useless by mistake | [scikit-learn](https://scikit-learn.org/stable/modules/permutation_importance.html) |
| Linear, logistic, SVM | strength of the penalty | validation error at each strength | coefficients of each fold | a sign that changes: linked columns (practice) | [scikit-learn](https://scikit-learn.org/stable/auto_examples/inspection/plot_linear_model_coefficient_interpretation.html) |
| Forecasting | start date of the forecast | error against the seasonal naive forecast | error by horizon; share of true values inside the 80% interval | error ratio above 1; a share far from 80% (practice) | [Hyndman](https://otexts.com/fpp3/accuracy.html) |
| | | | link between an error and the one a season before | any that stays: the model forgot something (practice) | [Hyndman](https://otexts.com/fpp3/diagnostics.html) |
| Clustering | number of groups | do the same groups come back on other samples? | silhouette of each group | groups that change; inertia alone judges nothing (practice) | [scikit-learn](https://scikit-learn.org/stable/modules/clustering.html) |
| Bayesian sampling | draw, for each chain | divergences, before any estimate | R-hat; effective draws | one divergence; R-hat above 1.01; under 100 draws per chain (practice) | [Stan](https://mc-stan.org/learn-stan/diagnostics-warnings.html) |
| Reinforcement | step or episode | return and episode length over several seeds, with an interval | explained variance of the critic; KL of each update; entropy | critic at 0 or below; the policy loss says little (practice) | [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/common/logger.html), [Agarwal](https://arxiv.org/abs/2108.13264) |
| Language model, fine-tuned | step | the same prompts, before and after | score on tasks outside the subject, against the base model | a drop beyond the noise: forgetting (measured) | [Luo](https://arxiv.org/abs/2308.08747) |
| | | | with a reward model: a second judge | the judge falls while the reward climbs (measured) | [Gao](https://arxiv.org/abs/2210.10760) |
| Generated images | step | a sheet of samples with fixed seeds | loss by noise level (diffusion) | variety that shrinks; FID changes with the number of images (measured) | [Chong](https://arxiv.org/abs/1911.07023), [EDM2](https://arxiv.org/abs/2312.02696) |
| Variational autoencoder | step | reconstruction and KL side by side | | KL near 0: the code is unused though the total looks fine (measured) | [He](https://arxiv.org/abs/1901.05534) |
| Self-supervised | step | score of a small classifier on top | effective rank of the features | a low rank: collapse; a high one proves nothing (measured) | [RankMe](https://arxiv.org/abs/2210.02885) |
| Recommendation | step | rank in the full catalogue against "the most popular", split by date | validation several times per epoch | a fall as the second epoch starts (measured, ad clicks) | [Krichene](https://dl.acm.org/doi/10.1145/3394486.3403226), [one-epoch](https://arxiv.org/abs/2209.06053) |

Three rules hold everywhere:

1. A score means something beside a simple rival scored on the same examples. For forecasting it is last season's value,
   for recommendation the most popular items, for a fine-tuned model its base.
2. The split comes before everything: by date for forecasting and recommendation, by person or shop when rows share one.
   Choosing columns before the split turns random labels into a score of 0.76 where 0.5 is right
   ([scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html)).
3. An alarm is worth its false alarms. In an independent study of 22 broken networks, the best automatic tool found 31%
   of the causes ([arXiv 2412.11304](https://arxiv.org/abs/2412.11304)); another tool cried "overfitting" on 68 of 78
   sound models ([arXiv 2112.04036](https://arxiv.org/abs/2112.04036)). Count them on healthy runs before adding one.
