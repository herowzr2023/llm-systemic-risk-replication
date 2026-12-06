# Table A6. Forecast Losses for Direct One-Trading-Day-Ahead Predictions

| Bank | MSE no-text | MSE text | MSE Δ% | MAE no-text | MAE text | MAE Δ% | MSE wins | MAE wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PAB | 22.06 ± 8.09 | 10.52 ± 3.22 | 52.33 | 3.84 ± 0.83 | 2.52 ± 0.39 | 34.28 | 20/20 | 20/20 |
| NBCB | 1213.23 ± 719.75 | 254.11 ± 112.54 | 79.06 | 28.03 ± 9.90 | 12.33 ± 2.81 | 56.03 | 19/20 | 19/20 |
| SPDB | 222.21 ± 170.88 | 45.86 ± 24.07 | 79.36 | 12.42 ± 4.61 | 5.25 ± 1.41 | 57.75 | 20/20 | 20/20 |
| HB | 16.28 ± 6.99 | 4.31 ± 0.89 | 73.51 | 3.44 ± 0.76 | 1.62 ± 0.17 | 52.83 | 20/20 | 20/20 |
| CMBC | 187.82 ± 261.97 | 42.37 ± 24.93 | 77.44 | 9.34 ± 5.42 | 5.09 ± 1.56 | 45.46 | 17/20 | 17/20 |
| CMB | 20.61 ± 7.40 | 14.13 ± 6.73 | 31.41 | 3.75 ± 0.71 | 2.82 ± 0.66 | 24.81 | 15/20 | 17/20 |
| BON | 985.60 ± 619.08 | 100.18 ± 44.44 | 89.84 | 21.89 ± 8.16 | 7.35 ± 1.19 | 66.45 | 19/20 | 19/20 |
| CIB | 538.52 ± 270.82 | 139.65 ± 41.73 | 74.07 | 19.02 ± 4.87 | 9.30 ± 1.37 | 51.11 | 20/20 | 20/20 |
| BOB | 17.99 ± 7.01 | 14.19 ± 4.13 | 21.10 | 3.40 ± 0.68 | 2.90 ± 0.38 | 14.74 | 12/20 | 14/20 |
| BCM | 656.17 ± 654.78 | 95.47 ± 47.90 | 85.45 | 18.04 ± 9.72 | 7.64 ± 1.66 | 57.65 | 18/20 | 18/20 |
| ICBC | 26.09 ± 11.06 | 10.51 ± 3.22 | 59.70 | 4.25 ± 0.98 | 2.56 ± 0.41 | 39.82 | 20/20 | 20/20 |
| CCB | 5.39 ± 1.38 | 4.00 ± 1.11 | 25.69 | 1.87 ± 0.26 | 1.55 ± 0.20 | 17.11 | 17/20 | 17/20 |
| BOC | 34.94 ± 35.35 | 8.99 ± 2.76 | 74.28 | 4.37 ± 2.63 | 2.39 ± 0.36 | 45.42 | 15/20 | 14/20 |
| CNCB | 16.11 ± 23.32 | 10.68 ± 3.77 | 33.66 | 2.66 ± 1.74 | 2.61 ± 0.50 | 1.81 | 8/20 | 7/20 |

Note: For each seed, losses are computed over the 416 common target dates; entries report the mean ± sample SD across 20 paired seeds (ddof = 1). MSE is reported in units of 10⁻⁴ and MAE in units of 10⁻². Δ% = 100 × (1 − mean loss_text / mean loss_no-text), computed from unrounded mean losses with no-text as the denominator. A zero denominator is reported as NA; small positive denominators and negative reductions are retained. Wins count seeds whose text loss is strictly lower than no-text loss; ties are excluded and counts are out of 20.
