# v3.2 Ensemble Totals Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (165 games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha=1000.0`, weight `0.60`) + Regularized GBT (weight `0.40`)
- **Empirical Residual STD:** `13.32` points (Model Pure Predictive Error)

## Mathematical Performance (2026 Holdout)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.3477 |
| **RidgeCV Only** | 13.9153 |
| **v3.2 Learned Ensemble** | **13.8722** |
| **Market Closing Total (Reference)** | 13.1179 |

**Improvement over Baseline:** +0.4755 points per game.
**Status:** ✅ ACCEPTED

### Learned Ridge Component Weights
- **home_rolling_off_epa_per_play:** +0.4101
- **home_rolling_off_snaps:** +0.1495
- **home_rolling_off_early_down_success_rate:** +0.3776
- **home_rolling_off_explosive_rate:** +0.0622
- **home_rolling_off_redzone_td_rate:** +0.4577
- **home_rolling_def_epa_per_play:** +0.0998
- **home_rolling_def_explosive_rate:** -0.4021
- **home_rolling_def_redzone_td_rate:** +0.1780
- **home_rolling_adj_off_epa:** +0.3464
- **home_rolling_adj_def_epa:** +0.3300
- **home_rolling_qb_epa:** +0.7767
- **away_rolling_off_epa_per_play:** +0.3403
- **away_rolling_off_snaps:** +0.0662
- **away_rolling_off_early_down_success_rate:** +0.0880
- **away_rolling_off_explosive_rate:** +0.3940
- **away_rolling_off_redzone_td_rate:** +0.0741
- **away_rolling_def_epa_per_play:** +0.0504
- **away_rolling_def_explosive_rate:** +0.3134
- **away_rolling_def_redzone_td_rate:** +0.2605
- **away_rolling_adj_off_epa:** +0.3692
- **away_rolling_adj_def_epa:** -0.0334
- **away_rolling_qb_epa:** +0.3862
- **is_dome:** +0.5163
- **wind:** -0.6018
- **home_rest:** -0.0408
- **away_rest:** -0.3437
