# v2.0 Direct Margin Model Evaluation

## Setup
- **Training Seasons:** [2019, 2020, 2021, 2022, 2023, 2024, 2025] (1840 games)
- **Holdout Test Season:** [2026] (151 games)
- **Algorithm:** Direct Margin RidgeCV (Optimal Alpha = `250.0`)
- **Empirical Margin Residual STD:** `13.29` points

## Mathematical Performance (2026 Holdout)
| Metric | Result |
|--------|:------:|
| **Straight-Up Winner Accuracy** | **62.0%** |
| **Win Probability Brier Score** | 0.2203 |
| **Model Margin MAE** | 9.95 pts *(Baseline: 10.98)* |
