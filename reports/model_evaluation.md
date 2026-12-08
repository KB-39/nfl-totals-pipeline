# v4.1 Full-Metrics Totals Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (193 games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha=1000.0`, weight `1.00`) + Regularized GBT (weight `0.00`)
- **Empirical Residual STD:** `13.31` points

## Mathematical Performance (2026 Holdout)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.3264 |
| **RidgeCV Only** | 13.9752 |
| **v4.1 Learned Ensemble** | **13.9752** |
| **Market Closing Total (Reference)** | 13.2904 |

**Improvement over Baseline:** +0.3512 points per game.
**Status:** ✅ ACCEPTED

### Learned Ridge Component Weights
- **home_rolling_adj_pass_off_epa:** +0.3111
- **home_rolling_adj_rush_off_epa:** +0.5162
- **home_rolling_adj_stable_off_epa:** +0.4254
- **home_rolling_adj_pass_def_epa:** +0.2263
- **home_rolling_adj_rush_def_epa:** +0.1224
- **home_rolling_adj_stable_def_epa:** +0.2366
- **home_rolling_off_sec_per_play:** +0.0063
- **home_rolling_off_pass_oe:** +0.3019
- **home_rolling_off_pass_rate:** -0.1596
- **home_rolling_off_explosive_rate:** +0.0796
- **home_rolling_off_redzone_td_rate:** +0.4415
- **home_rolling_def_explosive_rate:** -0.4340
- **home_rolling_def_redzone_td_rate:** +0.1963
- **home_rolling_st_epa:** +0.3760
- **home_rolling_qb_epa:** +0.6429
- **home_rolling_qb_delta:** +0.4041
- **home_missing_off_snaps:** +0.3086
- **home_missing_def_snaps:** +0.0178
- **away_rolling_adj_pass_off_epa:** +0.1766
- **away_rolling_adj_rush_off_epa:** +0.3613
- **away_rolling_adj_stable_off_epa:** +0.3054
- **away_rolling_adj_pass_def_epa:** +0.0353
- **away_rolling_adj_rush_def_epa:** -0.0944
- **away_rolling_adj_stable_def_epa:** +0.1084
- **away_rolling_off_sec_per_play:** +0.1657
- **away_rolling_off_pass_oe:** +0.3854
- **away_rolling_off_pass_rate:** +0.1755
- **away_rolling_off_explosive_rate:** +0.3844
- **away_rolling_off_redzone_td_rate:** +0.0460
- **away_rolling_def_explosive_rate:** +0.2722
- **away_rolling_def_redzone_td_rate:** +0.2044
- **away_rolling_st_epa:** -0.0793
- **away_rolling_qb_epa:** +0.3407
- **away_rolling_qb_delta:** +0.0992
- **away_missing_off_snaps:** -0.1876
- **away_missing_def_snaps:** +0.1372
- **is_dome:** +0.3165
- **wind:** -0.4185
- **temp:** +0.4371
- **div_game:** -0.3609
- **wind_x_pass:** -0.4457
- **home_rest:** -0.0652
- **away_rest:** -0.3609
