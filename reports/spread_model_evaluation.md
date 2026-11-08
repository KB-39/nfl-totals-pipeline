# Spread & Projected Score Model Evaluation

## Setup
- **Training Seasons:** [2019, 2020, 2021, 2022, 2023] (1296 games)
- **Testing Seasons:** [2024, 2025, 2026] (666 games)
- **Methodology:** Dual Independent Ridge Regressors (Predicting Home & Away Scores Separately)

## Mathematical Performance
| Metric | Model Result |
|--------|:------------:|
| **Straight-Up Winner Accuracy** | **62.9%** |
| **Point Differential MAE** | 10.21 points |
| **Home Score RMSE** | 9.29 points |
| **Away Score RMSE** | 9.48 points |

### Architecture
By predicting Home and Away points individually:
1. `Projected Score` = Home Score & Away Score
2. `Model Fair Spread` = Home Score - Away Score
3. `Win Probability` = Derived via Normal CDF using point differential variance
