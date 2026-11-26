# v3.1 Ensemble Totals Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (164 games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha=1000.0`, weight `0.60`) + Regularized GBT (weight `0.40`)
- **OOF Residual STD:** `13.32` | **Learned Log-Loss Scale:** `120.00`

## Mathematical Performance (2026 Holdout)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.2095 |
| **RidgeCV Only** | 13.8287 |
| **v3.1 Learned Ensemble** | **13.7806** |
| **Market Closing Total (Reference)** | 13.0867 |

**Improvement over Baseline:** +0.4289 points per game.
**Status:** ✅ ACCEPTED

### Learned Ridge Component Weights
- **home_rolling_off_epa_per_play:** +0.4099
- **home_rolling_off_snaps:** +0.1495
- **home_rolling_off_early_down_success_rate:** +0.3776
- **home_rolling_off_explosive_rate:** +0.0622
- **home_rolling_off_redzone_td_rate:** +0.4579
- **home_rolling_def_epa_per_play:** +0.0997
- **home_rolling_def_explosive_rate:** -0.4018
- **home_rolling_def_redzone_td_rate:** +0.1782
- **home_rolling_adj_off_epa:** +0.3463
- **home_rolling_adj_def_epa:** +0.3300
- **home_rolling_qb_epa:** +0.7786
- **away_rolling_off_epa_per_play:** +0.3396
- **away_rolling_off_snaps:** +0.0665
- **away_rolling_off_early_down_success_rate:** +0.0879
- **away_rolling_off_explosive_rate:** +0.3937
- **away_rolling_off_redzone_td_rate:** +0.0742
- **away_rolling_def_epa_per_play:** +0.0505
- **away_rolling_def_explosive_rate:** +0.3134
- **away_rolling_def_redzone_td_rate:** +0.2602
- **away_rolling_adj_off_epa:** +0.3685
- **away_rolling_adj_def_epa:** -0.0331
- **away_rolling_qb_epa:** +0.3902
- **is_dome:** +0.5162
- **wind:** -0.6019
- **home_rest:** -0.0408
- **away_rest:** -0.3438
