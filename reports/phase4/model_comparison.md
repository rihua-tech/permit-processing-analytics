# Phase 4 development model comparison

Historical rolling backtest for the 52 weeks ending in 2024. Bias is mean actual minus predicted.

| Candidate | Feature set | MAE | WAPE | Bias | Peak MAE | vs Naive | vs Seasonal |
|---|---:|---:|---:|---:|---:|---:|---:|
| xgboost_A__conservative | A | 16.843 | 16.03% | +1.476 | 46.839 | +15.95% | +3.12% |
| xgboost_A_plus_B__conservative | A+B | 17.025 | 16.20% | +1.528 | 49.934 | +15.04% | +2.07% |
| xgboost_B__conservative | B | 17.105 | 16.28% | -5.826 | 51.485 | +14.64% | +1.61% |
| xgboost_B__moderate | B | 17.210 | 16.38% | -6.255 | 51.450 | +14.12% | +1.01% |
| seasonal_naive | — | 17.385 | 16.54% | +7.885 | 52.500 | +13.24% | +0.00% |
| xgboost_A__moderate | A | 17.421 | 16.58% | +1.190 | 47.487 | +13.06% | -0.21% |
| xgboost_A_plus_B__moderate | A+B | 17.831 | 16.97% | +1.125 | 50.473 | +11.02% | -2.57% |
| naive | — | 20.038 | 19.07% | +0.000 | 30.500 | +0.00% | -15.27% |

See the [development report](development_report.md) for peak-week and low-volume errors and the limits of the comparison with Seasonal Naive.
