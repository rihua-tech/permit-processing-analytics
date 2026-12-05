# Model comparison for the 2025 historical final backtest

Bias is actual minus predicted. Peak weeks had at least 138 applications.

| Model | MAE | WAPE | Bias | Peak MAE | Peak bias | Peak weeks underpredicted |
|---|---:|---:|---:|---:|---:|---:|
| Naive (previous week) | 20.02 | 18.32% | +0.37 | 26.00 | +26.00 | 100% |
| Seasonal Naive (52 weeks earlier) | 17.73 | 16.23% | +4.15 | 27.50 | +27.50 | 100% |
| XGBoost (Feature Set A) | 13.17 | 12.06% | +0.13 | 29.62 | +29.62 | 100% |
