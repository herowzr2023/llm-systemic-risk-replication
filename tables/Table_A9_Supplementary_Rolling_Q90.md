# Table A9. Supplementary rolling-q90 metrics

| h | Spec | HR-MSE | HR-Bias | FPR | Precision |
| --- | --- | --- | --- | --- | --- |
| 1 | no_text | 0.036789 | -0.073850 | 0.044513 | NA |
| 1 | text | 0.008471 | -0.031038 | 0.024883 | 0.818012 |
| 5 | no_text | 0.042084 | -0.106893 | 0.023600 | NA |
| 5 | text | 0.022414 | -0.078943 | 0.025349 | NA |

Note. SR = -100 × raw CoVaR. Each q90 cutoff is the linearly interpolated 90th percentile of the latest 252 observed SR values through and including the forecast origin. Actual high-risk days and forecast alarms use ≥ the same cutoff. HR-MSE and HR-Bias use realized high-risk days; signed error is forecast minus realization. FPR = FP/(FP+TN) and Precision = TP/(TP+FP). Conditional errors without realized events and rates with zero denominators are NA. Metrics are calculated within each seed, averaged over 20 paired seeds within each bank, then averaged equally over 14 banks. Any undefined required seed or bank makes the corresponding summary NA; available subsets do not replace strict means.
