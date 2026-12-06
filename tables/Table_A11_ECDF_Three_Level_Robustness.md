# Table A11. Recent-history ECDF three-level robustness

| h | Spec | Accuracy | Macro-F1 | Ordinal MAE | High recall | High FPR |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | no_text | 0.564123 | 0.533722 | 0.511933 | 0.673823 | 0.214336 |
| 1 | text | 0.672948 | 0.661541 | 0.345991 | 0.754741 | 0.158026 |
| 5 | no_text | 0.566209 | 0.541384 | 0.511616 | 0.560107 | 0.117252 |
| 5 | text | 0.586169 | 0.573448 | 0.471343 | 0.616057 | 0.132620 |

Note. SR = -100 × raw CoVaR. At each forecast origin, actual and predicted SR are ranked separately against the latest 252 observed SR values through and including that origin. The ECDF count is the number of history values ≤ SR. Counts below 84 give grade 0, counts 84–167 give grade 1, and counts 168–252 give grade 2. Accuracy is the fraction of matching grades; ordinal MAE is mean absolute grade distance. Macro-F1 averages the three count-based class F1 scores within a seed and is NA unless all three actual classes have positive support. High recall and High FPR treat grade 2 as the positive class; zero denominators are NA. Metrics are calculated within each seed, averaged over 20 paired seeds within each bank, then averaged equally over 14 banks. Any undefined required seed or bank makes the corresponding summary NA; available subsets do not replace strict means.
