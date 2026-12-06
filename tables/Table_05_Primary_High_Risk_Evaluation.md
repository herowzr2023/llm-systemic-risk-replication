# Table 5. Primary high-risk evaluation of direct forecasts: rolling 252-observation q90

| h | Specification | HR MAE | Recall | Precision | F1 | AP | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Without text | 0.1069 | 0.7070 | NA | 0.6664 | 0.8379 | 0.0445 |
| 1 | With text | 0.0605 | 0.7908 | 0.8180 | 0.7871 | 0.8744 | 0.0249 |
| 5 | Without text | 0.1241 | 0.5805 | NA | 0.6296 | 0.8463 | 0.0236 |
| 5 | With text | 0.0967 | 0.6518 | NA | 0.6833 | 0.8521 | 0.0253 |

Note. SR = −100 × raw CoVaR. Each cutoff is the linear 90th percentile of the latest 252 observed SR values through and including the forecast origin. Actual high-risk days and forecast alarms use ≥ the same cutoff. HR MAE uses actual high-risk days; AP ranks prediction minus cutoff with tied scores grouped. Metrics are calculated per seed, averaged over 20 paired seeds within each bank, then averaged equally over 14 banks. NA denotes an undefined denominator or one-class AP in any required seed, propagated through both means.
