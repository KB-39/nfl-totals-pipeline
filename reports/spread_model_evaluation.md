# v3.1 Ensemble Direct Margin Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (164 games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha=250.0`, weight `0.75`) + Regularized GBT (weight `0.25`)
- **OOF Margin Residual STD:** `12.82` points

## Mathematical Performance vs. Market Baseline (2026 Holdout)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.94 pts |
| **v3.1 Learned Ensemble** | **64.4%** | 0.2169 | **9.79 pts** |
| **Market Closing Spread (Reference)** | 68.7% | 0.2104 | 9.47 pts |
