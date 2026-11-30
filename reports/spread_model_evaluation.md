# v3.2 Ensemble Direct Margin Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (177 games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha=250.0`, weight `0.75`) + Regularized GBT (weight `0.25`)
- **Empirical Margin Residual STD:** `12.82` points

## Mathematical Performance vs. Market Baseline (2026 Holdout)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.84 pts |
| **v3.2 Learned Ensemble** | **65.9%** | 0.2152 | **9.68 pts** |
| **Market Closing Spread (Reference)** | 69.3% | 0.2076 | 9.27 pts |
