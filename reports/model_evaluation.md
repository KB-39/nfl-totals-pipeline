# v2.0 Totals Model Evaluation Report

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (151 games)
- **Algorithm:** RidgeCV (Optimal Learned Alpha = `1000.0`)
- **Empirical Residual STD:** `13.34` points

## Mathematical Performance (2026 Holdout)
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | 14.2118 |
| **v2.0 RidgeCV Model** | 13.8199 |

**Improvement:** +0.3919 points per game.
**Status:** ✅ ACCEPTED

### Learned Feature Weights
- **home_rolling_off_epa_per_play:** +0.5055
- **home_rolling_off_snaps:** +0.1663
- **home_rolling_off_early_down_success_rate:** +0.4121
- **home_rolling_off_explosive_rate:** +0.1008
- **home_rolling_off_redzone_td_rate:** +0.5006
- **home_rolling_def_epa_per_play:** +0.2051
- **home_rolling_def_explosive_rate:** -0.3535
- **home_rolling_def_redzone_td_rate:** +0.2118
- **home_rolling_qb_epa:** +0.8199
- **away_rolling_off_epa_per_play:** +0.4616
- **away_rolling_off_snaps:** +0.0994
- **away_rolling_off_early_down_success_rate:** +0.2423
- **away_rolling_off_explosive_rate:** +0.4376
- **away_rolling_off_redzone_td_rate:** +0.1016
- **away_rolling_def_epa_per_play:** +0.0414
- **away_rolling_def_explosive_rate:** +0.3134
- **away_rolling_def_redzone_td_rate:** +0.2557
- **away_rolling_qb_epa:** +0.4066
- **is_dome:** +0.5287
- **wind:** -0.6252
- **home_rest:** -0.0413
- **away_rest:** -0.3384
