# v3.0 Ensemble Direct Margin Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (164 games)
- **Algorithm:** 60% RidgeCV (`alpha=250.0`) + 40% Regularized GBT (`max_depth=3`)
- **Season-Blocked OOF Margin Residual STD:** `12.84` points

## Mathematical Performance (2026 Holdout)
| Metric | Result |
|--------|:------:|
| **Straight-Up Winner Accuracy** | **63.2%** |
| **Win Probability Brier Score** | 0.2163 |
| **Model Margin MAE** | 9.80 pts *(Baseline: 10.94)* |
