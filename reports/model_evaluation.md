# v4.0 Pass/Rush Split Totals Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (187 games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha=1000.0`, weight `1.00`) + Regularized GBT (weight `0.00`)
- **Empirical Residual STD:** `13.32` points

## Mathematical Performance (2026 Holdout)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.2604 |
| **RidgeCV Only** | 13.8691 |
| **v4.0 Learned Ensemble** | **13.8691** |
| **Market Closing Total (Reference)** | 13.1195 |

**Improvement over Baseline:** +0.3914 points per game.
**Status:** ✅ ACCEPTED

### Learned Ridge Component Weights
- **home_rolling_adj_pass_off_epa:** +0.4470
- **home_rolling_adj_rush_off_epa:** +0.5986
- **home_rolling_adj_pass_def_epa:** +0.3138
- **home_rolling_adj_rush_def_epa:** +0.1866
- **home_rolling_off_snaps:** +0.1832
- **home_rolling_off_explosive_rate:** +0.1507
- **home_rolling_off_redzone_td_rate:** +0.4887
- **home_rolling_def_explosive_rate:** -0.4262
- **home_rolling_def_redzone_td_rate:** +0.1730
- **home_rolling_qb_epa:** +0.7256
- **home_rolling_qb_delta:** +0.3905
- **away_rolling_adj_pass_off_epa:** +0.3262
- **away_rolling_adj_rush_off_epa:** +0.4114
- **away_rolling_adj_pass_def_epa:** +0.0657
- **away_rolling_adj_rush_def_epa:** -0.0650
- **away_rolling_off_snaps:** +0.0560
- **away_rolling_off_explosive_rate:** +0.4502
- **away_rolling_off_redzone_td_rate:** +0.1044
- **away_rolling_def_explosive_rate:** +0.2817
- **away_rolling_def_redzone_td_rate:** +0.2341
- **away_rolling_qb_epa:** +0.4283
- **away_rolling_qb_delta:** +0.0686
- **is_dome:** +0.3891
- **wind:** -0.6217
- **temp:** +0.4675
- **div_game:** -0.3370
- **home_rest:** -0.0581
- **away_rest:** -0.3476
