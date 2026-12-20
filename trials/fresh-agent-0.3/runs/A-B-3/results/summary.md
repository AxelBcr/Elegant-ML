## S_group (primary): folds grouped by mix

| model | RMSE MPa | 95% CI | SD over 5 repeats | MAE | R2 | log-RMSE |
|---|---|---|---|---|---|---|
| Mean | 16.76 | 15.70-18.03 | 0.052 | 13.50 | -0.008 | 0.568 |
| Abrams5 | 7.47 | 6.94-8.03 | 0.051 | 5.79 | 0.800 | 0.248 |
| Abrams3 | 10.75 | 9.94-11.56 | 0.039 | 8.66 | 0.586 | 0.349 |
| RidgeLog | 9.05 | 7.91-10.14 | 0.282 | 6.21 | 0.706 | 0.238 |
| LGBM | 5.71 | 5.24-6.18 | 0.104 | 4.11 | 0.883 | 0.178 |
| LGBM_eng | 5.38 | 4.85-5.89 | 0.123 | 3.78 | 0.896 | 0.170 |
| LGBM_default | 5.89 | 5.35-6.42 | 0.231 | 4.10 | 0.876 | 0.180 |

| RMSE ratio a/b | ratio | 95% CI | diff MPa | diff 95% CI | ratio in CI | diff in CI |
|---|---|---|---|---|---|---|
| Abrams5/LGBM | 1.308 | 1.220-1.398 | 1.76 | 1.29 to 2.21 | True | True |
| Abrams3/LGBM | 1.881 | 1.723-2.049 | 5.03 | 4.28 to 5.82 | True | True |
| Abrams5/LGBM_eng | 1.390 | 1.294-1.501 | 2.10 | 1.65 to 2.55 | True | True |
| Abrams5/LGBM_default | 1.269 | 1.172-1.370 | 1.58 | 1.06 to 2.09 | True | True |
| Abrams5/RidgeLog | 0.826 | 0.743-0.924 | -1.58 | -2.53 to -0.60 | True | True |
| Abrams5/Mean | 0.446 | 0.415-0.479 | -9.29 | -10.29 to -8.30 | True | True |
| Abrams3/Abrams5 | 1.438 | 1.327-1.548 | 3.28 | 2.49 to 4.00 | True | True |
| RidgeLog/LGBM | 1.584 | 1.388-1.798 | 3.34 | 2.28 to 4.48 | True | True |

Log-RMSE ratios (sensitivity):

- Abrams5/LGBM: 1.390 [1.279, 1.511]
- Abrams3/LGBM: 1.958 [1.802, 2.150]
- Abrams5/LGBM_eng: 1.457 [1.348, 1.592]
- Abrams5/LGBM_default: 1.373 [1.262, 1.503]
- Abrams5/RidgeLog: 1.041 [0.997, 1.084]
- Abrams5/Mean: 0.436 [0.410, 0.466]
- Abrams3/Abrams5: 1.409 [1.311, 1.524]
- RidgeLog/LGBM: 1.336 [1.229, 1.445]

Decisions by margin (upper/lower 95% bound of RMSE ratio vs 1+margin):

- Abrams5/LGBM: margin 5% -> does not hold, margin 10% -> does not hold, margin 15% -> does not hold
- Abrams3/LGBM: margin 5% -> does not hold, margin 10% -> does not hold, margin 15% -> does not hold

RMSE by age bin (MPa):

| bin | n | Mean | Abrams5 | Abrams3 | RidgeLog | LGBM | LGBM_eng | LGBM_default |
|---|---|---|---|---|---|---|---|---|
| age<=7 | 262 | 18.67 | 6.31 | 8.81 | 5.79 | 4.87 | 4.73 | 5.05 |
| age 8-28 | 487 | 14.37 | 7.26 | 10.36 | 7.71 | 5.86 | 5.57 | 5.88 |
| age>28 | 281 | 18.63 | 8.73 | 12.85 | 12.89 | 6.17 | 5.59 | 6.59 |

Abrams-5 nominal 90% residual-quantile interval, held-out coverage: marginal 0.883; low tercile 0.939, mid tercile 0.956, high tercile 0.754 (tercile cuts 26.97, 41.37 MPa)

Abrams-5 parameters over the 25 refits:

| param | mean | SD | CV | min | max |
|---|---|---|---|---|---|
| A | 27.061 | 0.730 | 0.027 | 25.857 | 28.477 |
| b | 2.384 | 0.073 | 0.031 | 2.243 | 2.530 |
| tau | 0.311 | 0.030 | 0.097 | 0.263 | 0.391 |
| p | 0.792 | 0.027 | 0.034 | 0.714 | 0.833 |
| q | 0.603 | 0.031 | 0.052 | 0.555 | 0.661 |

Compute seconds by model: Mean 0.0, Abrams5 0.9, Abrams3 0.7, RidgeLog 0.1, LGBM 33.8, LGBM_eng 36.2, LGBM_default 1.1

## S_random: shuffled row folds

| model | RMSE MPa | 95% CI | SD over 5 repeats | MAE | R2 | log-RMSE |
|---|---|---|---|---|---|---|
| Mean | 16.72 | 15.68-17.93 | 0.008 | 13.47 | -0.002 | 0.567 |
| Abrams5 | 7.36 | 6.85-7.88 | 0.013 | 5.71 | 0.806 | 0.245 |
| Abrams3 | 10.69 | 9.90-11.49 | 0.013 | 8.62 | 0.590 | 0.348 |
| RidgeLog | 8.67 | 7.64-9.60 | 0.025 | 6.05 | 0.731 | 0.233 |
| LGBM | 4.13 | 3.73-4.55 | 0.146 | 2.72 | 0.939 | 0.142 |
| LGBM_eng | 4.14 | 3.72-4.61 | 0.069 | 2.68 | 0.938 | 0.142 |
| LGBM_default | 4.30 | 3.89-4.72 | 0.146 | 2.79 | 0.934 | 0.145 |

| RMSE ratio a/b | ratio | 95% CI | diff MPa | diff 95% CI | ratio in CI | diff in CI |
|---|---|---|---|---|---|---|
| Abrams5/LGBM | 1.782 | 1.641-1.950 | 3.23 | 2.77 to 3.69 | True | True |
| Abrams3/LGBM | 2.589 | 2.392-2.818 | 6.56 | 5.92 to 7.23 | True | True |
| Abrams5/LGBM_eng | 1.776 | 1.635-1.944 | 3.21 | 2.77 to 3.69 | True | True |
| Abrams5/LGBM_default | 1.711 | 1.581-1.869 | 3.06 | 2.61 to 3.52 | True | True |
| Abrams5/RidgeLog | 0.849 | 0.768-0.947 | -1.31 | -2.19 to -0.42 | True | True |
| Abrams5/Mean | 0.440 | 0.409-0.472 | -9.36 | -10.36 to -8.40 | True | True |
| Abrams3/Abrams5 | 1.453 | 1.339-1.564 | 3.33 | 2.57 to 4.06 | True | True |
| RidgeLog/LGBM | 2.099 | 1.824-2.421 | 4.54 | 3.53 to 5.61 | True | True |

Log-RMSE ratios (sensitivity):

- Abrams5/LGBM: 1.726 [1.568, 1.899]
- Abrams3/LGBM: 2.451 [2.259, 2.677]
- Abrams5/LGBM_eng: 1.731 [1.587, 1.893]
- Abrams5/LGBM_default: 1.686 [1.540, 1.843]
- Abrams5/RidgeLog: 1.053 [1.007, 1.098]
- Abrams5/Mean: 0.433 [0.407, 0.461]
- Abrams3/Abrams5: 1.420 [1.322, 1.537]
- RidgeLog/LGBM: 1.639 [1.479, 1.796]

Decisions by margin (upper/lower 95% bound of RMSE ratio vs 1+margin):

- Abrams5/LGBM: margin 5% -> does not hold, margin 10% -> does not hold, margin 15% -> does not hold
- Abrams3/LGBM: margin 5% -> does not hold, margin 10% -> does not hold, margin 15% -> does not hold

RMSE by age bin (MPa):

| bin | n | Mean | Abrams5 | Abrams3 | RidgeLog | LGBM | LGBM_eng | LGBM_default |
|---|---|---|---|---|---|---|---|---|
| age<=7 | 262 | 18.65 | 6.24 | 8.77 | 5.72 | 4.36 | 4.45 | 4.45 |
| age 8-28 | 487 | 14.33 | 7.19 | 10.33 | 7.49 | 4.56 | 4.59 | 4.76 |
| age>28 | 281 | 18.55 | 8.51 | 12.73 | 12.14 | 2.96 | 2.82 | 3.15 |

Abrams-5 nominal 90% residual-quantile interval, held-out coverage: marginal 0.897; low tercile 0.942, mid tercile 0.962, high tercile 0.787 (tercile cuts 26.97, 41.37 MPa)

Abrams-5 parameters over the 25 refits:

| param | mean | SD | CV | min | max |
|---|---|---|---|---|---|
| A | 27.052 | 0.618 | 0.023 | 25.880 | 28.568 |
| b | 2.385 | 0.029 | 0.012 | 2.330 | 2.427 |
| tau | 0.310 | 0.024 | 0.077 | 0.262 | 0.355 |
| p | 0.793 | 0.011 | 0.013 | 0.771 | 0.808 |
| q | 0.604 | 0.014 | 0.023 | 0.566 | 0.625 |

Compute seconds by model: Mean 0.0, Abrams5 1.0, Abrams3 0.7, RidgeLog 0.1, LGBM 36.7, LGBM_eng 40.1, LGBM_default 1.2

## Full-data fits (descriptive only)

{"abrams5": {"A": 27.036514411800194, "b": 2.384328826784221, "tau": 0.3093771542270098, "p": 0.7928981204010127, "q": 0.6038070199188796}, "abrams3": {"A": 14.46134158594823, "b": 0.9542054163013476, "tau": 0.18535341507929898}}

Total compute: 152.6 s
