# v2.0 Totals Model Evaluation Report

## Setup
- **Training Seasons:** [2019, 2020, 2021, 2022, 2023, 2024, 2025] (1840 games)
- **Holdout Test Season:** [2026] (151 games)
- **Algorithm:** RidgeCV (Optimal Learned Alpha = `1000.0`)
- **Empirical Residual STD:** `13.44` points

## Mathematical Performance (2026 Holdout)
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | 14.1606 |
| **v2.0 RidgeCV Model** | 13.8223 |

**Improvement:** +0.3383 points per game.
**Status:** ✅ ACCEPTED

### Learned Feature Weights
- **home_rolling_off_epa_per_play:** +0.3813
- **home_rolling_off_snaps:** +0.0749
- **home_rolling_off_early_down_success_rate:** +0.2134
- **home_rolling_off_explosive_rate:** +0.1148
- **home_rolling_off_redzone_td_rate:** +0.4939
- **home_rolling_def_epa_per_play:** +0.2246
- **home_rolling_def_explosive_rate:** -0.2908
- **home_rolling_def_redzone_td_rate:** +0.1262
- **home_rolling_qb_epa:** +1.1737
- **away_rolling_off_epa_per_play:** +0.2252
- **away_rolling_off_snaps:** +0.4227
- **away_rolling_off_early_down_success_rate:** +0.4177
- **away_rolling_off_explosive_rate:** +0.2146
- **away_rolling_off_redzone_td_rate:** +0.3346
- **away_rolling_def_epa_per_play:** +0.3114
- **away_rolling_def_explosive_rate:** +0.2148
- **away_rolling_def_redzone_td_rate:** -0.1366
- **away_rolling_qb_epa:** +0.6800
- **is_dome:** +0.7482
- **wind:** -0.8489
- **home_rest:** +0.0247
- **away_rest:** -0.4012
