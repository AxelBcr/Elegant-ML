
## Split: grouped (5 folds x 5 repeats; 1030 rows, 428 mixes)

| model | RMSE MPa [95% CI] | MAE | R2 | RMSE ratio to G1 [95% CI] | verdict 5% / 10% / 25% margin | 90% interval coverage | SD of RMSE over 5 repeats |
|---|---|---|---|---|---|---|---|
| M0 | 16.79 [15.71, 18.00] | 13.52 | -0.011 | 2.99 [2.76, 3.23] | clearly_worse / clearly_worse / clearly_worse | 0.898 | 0.078 |
| M0b | 10.57 [9.95, 11.16] | 8.35 | 0.599 | 1.88 [1.75, 2.02] | clearly_worse / clearly_worse / clearly_worse | 0.897 | 0.048 |
| R1 | 7.15 [6.66, 7.67] | 5.61 | 0.817 | 1.27 [1.18, 1.38] | clearly_worse / clearly_worse / not_established | 0.904 | 0.044 |
| P1 | 11.20 [10.37, 12.01] | 9.05 | 0.550 | 1.99 [1.82, 2.17] | clearly_worse / clearly_worse / clearly_worse | 0.894 | 0.149 |
| P2 | 10.78 [9.96, 11.60] | 8.67 | 0.583 | 1.92 [1.75, 2.09] | clearly_worse / clearly_worse / clearly_worse | 0.896 | 0.142 |
| P1s | 10.36 [9.58, 11.16] | 8.39 | 0.615 | 1.84 [1.69, 2.01] | clearly_worse / clearly_worse / clearly_worse | 0.903 | 0.134 |
| P3 | 7.78 [7.20, 8.32] | 6.01 | 0.783 | 1.38 [1.28, 1.49] | clearly_worse / clearly_worse / clearly_worse | 0.901 | 0.038 |
| P3s | 7.39 [6.84, 7.95] | 5.78 | 0.804 | 1.32 [1.22, 1.42] | clearly_worse / clearly_worse / not_established | 0.899 | 0.040 |
| G1 | 5.62 [5.15, 6.09] | 4.03 | 0.887 | 1 (reference) |  | 0.917 | 0.111 |
| G2 | 5.51 [5.01, 6.00] | 3.93 | 0.891 | 0.98 [0.95, 1.01] | equivalent / equivalent / equivalent | 0.921 | 0.140 |

RMSE difference to G1 (MPa) [95% CI]:

- M0: 11.17 [10.17, 12.22]
- M0b: 4.95 [4.41, 5.44]
- R1: 1.53 [1.05, 2.03]
- P1: 5.58 [4.77, 6.30]
- P2: 5.16 [4.36, 5.88]
- P1s: 4.74 [4.00, 5.44]
- P3: 2.16 [1.64, 2.66]
- P3s: 1.77 [1.26, 2.26]
- G2: -0.11 [-0.29, 0.06]

### Parameter stability over the 25 outer-fold fits (mean, SD, relative SD, share of fits at a bound)

- P1: A 38.394, 1.429, 0.04, 0.00; B 0.950, 0.045, 0.05, 0.00; D 0.184, 0.005, 0.03, 0.00
- P2: A 24.728, 1.407, 0.06, 0.00; B 0.953, 0.044, 0.05, 0.00; D 0.584, 0.036, 0.06, 0.00
- P1s: A 92.486, 3.062, 0.03, 0.00; B 0.961, 0.042, 0.04, 0.00; k 0.250, 0.011, 0.05, 0.00; m 0.590, 0.018, 0.03, 0.00
- P3: A 58.377, 1.743, 0.03, 0.00; B 2.467, 0.062, 0.03, 0.00; D 0.220, 0.005, 0.02, 0.00; ks 0.818, 0.024, 0.03, 0.00; kf 0.658, 0.026, 0.04, 0.00
- P3s: A 169.365, 4.935, 0.03, 0.00; B 2.298, 0.057, 0.02, 0.00; k 0.262, 0.011, 0.04, 0.00; m 0.471, 0.014, 0.03, 0.00; ks 0.770, 0.023, 0.03, 0.00; kf 0.553, 0.025, 0.05, 0.00

Replicate noise floor: 19 groups of exact-duplicate rows (same mix and age), pooled SD of strength 5.01 MPa.

## Split: random (5 folds x 5 repeats; 1030 rows, 428 mixes)

| model | RMSE MPa [95% CI] | MAE | R2 | RMSE ratio to G1 [95% CI] | verdict 5% / 10% / 25% margin | 90% interval coverage | SD of RMSE over 5 repeats |
|---|---|---|---|---|---|---|---|
| M0 | 16.71 [15.65, 17.89] | 13.47 | -0.001 | 4.21 [3.89, 4.60] | clearly_worse / clearly_worse / clearly_worse | 0.900 | 0.006 |
| M0b | 10.48 [9.88, 11.05] | 8.30 | 0.606 | 2.64 [2.44, 2.87] | clearly_worse / clearly_worse / clearly_worse | 0.900 | 0.029 |
| R1 | 7.00 [6.53, 7.48] | 5.49 | 0.824 | 1.76 [1.63, 1.93] | clearly_worse / clearly_worse / clearly_worse | 0.900 | 0.037 |
| P1 | 11.08 [10.29, 11.84] | 8.97 | 0.560 | 2.79 [2.57, 3.06] | clearly_worse / clearly_worse / clearly_worse | 0.897 | 0.017 |
| P2 | 10.66 [9.87, 11.43] | 8.59 | 0.592 | 2.68 [2.47, 2.94] | clearly_worse / clearly_worse / clearly_worse | 0.901 | 0.017 |
| P1s | 10.25 [9.50, 11.02] | 8.32 | 0.623 | 2.58 [2.38, 2.82] | clearly_worse / clearly_worse / clearly_worse | 0.903 | 0.013 |
| P3 | 7.68 [7.14, 8.21] | 5.94 | 0.788 | 1.93 [1.78, 2.14] | clearly_worse / clearly_worse / clearly_worse | 0.902 | 0.014 |
| P3s | 7.29 [6.75, 7.82] | 5.70 | 0.810 | 1.83 [1.69, 2.02] | clearly_worse / clearly_worse / clearly_worse | 0.901 | 0.016 |
| G1 | 3.97 [3.60, 4.35] | 2.58 | 0.943 | 1 (reference) |  | 0.933 | 0.040 |
| G2 | 3.93 [3.55, 4.33] | 2.56 | 0.945 | 0.99 [0.97, 1.01] | equivalent / equivalent / equivalent | 0.936 | 0.055 |
