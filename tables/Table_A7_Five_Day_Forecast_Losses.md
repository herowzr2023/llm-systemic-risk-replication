# Table A7. Forecast Losses for Direct Five-Trading-Day-Ahead Predictions

| Bank | MSE no-text | MSE text | MSE Δ% | MAE no-text | MAE text | MAE Δ% | MSE wins | MAE wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PAB | 28.30 ± 34.15 | 11.87 ± 3.40 | 58.05 | 3.92 ± 2.31 | 2.77 ± 0.41 | 29.40 | 12/20 | 12/20 |
| NBCB | 1103.79 ± 977.59 | 510.35 ± 141.70 | 53.76 | 24.13 ± 12.73 | 18.22 ± 2.76 | 24.49 | 13/20 | 10/20 |
| SPDB | 347.24 ± 293.70 | 78.26 ± 31.89 | 77.46 | 14.38 ± 6.94 | 6.78 ± 1.25 | 52.86 | 19/20 | 18/20 |
| HB | 21.04 ± 16.02 | 6.86 ± 1.50 | 67.41 | 3.61 ± 1.68 | 2.06 ± 0.24 | 42.91 | 17/20 | 17/20 |
| CMBC | 201.60 ± 227.37 | 80.80 ± 52.48 | 59.92 | 9.55 ± 5.76 | 6.98 ± 2.30 | 26.92 | 12/20 | 12/20 |
| CMB | 15.90 ± 4.09 | 27.82 ± 26.28 | -75.00 | 3.27 ± 0.48 | 3.92 ± 1.83 | -19.95 | 9/20 | 11/20 |
| BON | 800.60 ± 656.29 | 524.51 ± 460.13 | 34.49 | 20.42 ± 9.98 | 16.03 ± 7.27 | 21.49 | 12/20 | 12/20 |
| CIB | 685.71 ± 753.44 | 244.36 ± 75.66 | 64.36 | 19.44 ± 11.79 | 12.38 ± 2.18 | 36.34 | 13/20 | 13/20 |
| BOB | 24.61 ± 9.70 | 23.13 ± 3.74 | 6.03 | 3.82 ± 0.76 | 3.76 ± 0.31 | 1.51 | 9/20 | 10/20 |
| BCM | 284.90 ± 300.96 | 137.76 ± 69.74 | 51.65 | 11.35 ± 5.66 | 9.25 ± 2.25 | 18.46 | 12/20 | 12/20 |
| ICBC | 29.05 ± 13.14 | 15.69 ± 2.57 | 45.97 | 4.35 ± 1.11 | 3.13 ± 0.26 | 28.00 | 19/20 | 19/20 |
| CCB | 10.66 ± 8.26 | 9.68 ± 4.02 | 9.24 | 2.53 ± 0.96 | 2.46 ± 0.55 | 2.93 | 9/20 | 9/20 |
| BOC | 42.77 ± 61.91 | 42.64 ± 21.34 | 0.32 | 4.59 ± 3.63 | 5.39 ± 1.62 | -17.35 | 5/20 | 5/20 |
| CNCB | 25.52 ± 9.53 | 34.95 ± 33.66 | -36.98 | 4.03 ± 0.91 | 4.27 ± 2.08 | -6.06 | 9/20 | 10/20 |

Note: For each seed, losses are computed over the 416 common target dates; entries report the mean ± sample SD across 20 paired seeds (ddof = 1). MSE is reported in units of 10⁻⁴ and MAE in units of 10⁻². Δ% = 100 × (1 − mean loss_text / mean loss_no-text), computed from unrounded mean losses with no-text as the denominator. A zero denominator is reported as NA; small positive denominators and negative reductions are retained. Wins count seeds whose text loss is strictly lower than no-text loss; ties are excluded and counts are out of 20.
