# v4.0 Pass/Rush Split Direct Margin Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (192 games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha=250.0`, weight `0.75`) + Regularized GBT (weight `0.25`)
- **Empirical Margin Residual STD:** `12.89` points

## Mathematical Performance vs. Market Baseline (2026 Holdout)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.80 pts |
| **v4.0 Learned Ensemble** | **62.8%** | 0.2206 | **9.79 pts** |
| **Market Closing Spread (Reference)** | 67.5% | 0.2121 | 9.30 pts |
