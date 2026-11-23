# v2.0 Direct Margin Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (161 games)
- **Algorithm:** Direct Margin RidgeCV (Optimal Alpha = `100.0`)
- **Empirical Margin Residual STD:** `12.84` points

## Mathematical Performance (2026 Holdout)
| Metric | Result |
|--------|:------:|
| **Straight-Up Winner Accuracy** | **60.6%** |
| **Win Probability Brier Score** | 0.2163 |
| **Model Margin MAE** | 9.75 pts *(Baseline: 10.93)* |
