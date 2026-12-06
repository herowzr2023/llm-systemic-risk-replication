# Table A10. Rolling-q95 robustness

| h | Spec | HR-MAE | Recall | F1 | AP | FPR |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | no_text | 0.109481 | 0.638007 | 0.600352 | 0.803008 | 0.029829 |
| 1 | text | 0.064827 | 0.715879 | 0.726413 | 0.838226 | 0.017282 |
| 5 | no_text | 0.136262 | 0.430950 | 0.501566 | 0.797196 | 0.015201 |
| 5 | text | 0.108249 | 0.494501 | 0.565758 | 0.796927 | 0.015096 |

Note. SR = -100 × raw CoVaR. Each q95 cutoff is the linearly interpolated 95th percentile of the latest 252 observed SR values through and including the forecast origin. Actual high-risk days and forecast alarms use ≥ the same cutoff. HR-MAE uses realized high-risk days. Recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN), and FPR = FP/(FP+TN). AP is noninterpolated average precision of forecast-minus-cutoff margins, with tied scores grouped. Conditional errors without realized events, rates with zero denominators, and one-class AP are NA. Metrics are calculated within each seed, averaged over 20 paired seeds within each bank, then averaged equally over 14 banks. Any undefined required seed or bank makes the corresponding summary NA; available subsets do not replace strict means.
