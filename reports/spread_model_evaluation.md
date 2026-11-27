# v3.2 Ensemble Direct Margin Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (167 games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha=250.0`, weight `0.75`) + Regularized GBT (weight `0.25`)
- **Empirical Margin Residual STD:** `12.82` points

## Mathematical Performance vs. Market Baseline (2026 Holdout)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.80 pts |
| **v3.2 Learned Ensemble** | **63.9%** | 0.2204 | **9.73 pts** |
| **Market Closing Spread (Reference)** | 68.7% | 0.2116 | 9.37 pts |
