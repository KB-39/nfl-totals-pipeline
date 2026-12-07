# v4.1 Full-Metrics Direct Margin Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (192 games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha=500.0`, weight `1.00`) + Regularized GBT (weight `0.00`)
- **Empirical Margin Residual STD:** `12.84` points

## Mathematical Performance vs. Market Baseline (2026 Holdout)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.80 pts |
| **v4.1 Learned Ensemble** | **63.9%** | 0.2229 | **9.83 pts** |
| **Market Closing Spread (Reference)** | 67.5% | 0.2121 | 9.30 pts |
