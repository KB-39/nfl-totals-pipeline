# v2.0 Totals Model Evaluation Report

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (163 games)
- **Algorithm:** RidgeCV (Optimal Learned Alpha = `1000.0`)
- **Empirical Residual STD:** `13.34` points

## Mathematical Performance (2026 Holdout)
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | 14.2458 |
| **v2.0 RidgeCV Model** | 13.8945 |

**Improvement:** +0.3513 points per game.
**Status:** ✅ ACCEPTED

### Learned Feature Weights
- **home_rolling_off_epa_per_play:** +0.5038
- **home_rolling_off_snaps:** +0.1661
- **home_rolling_off_early_down_success_rate:** +0.4257
- **home_rolling_off_explosive_rate:** +0.1034
- **home_rolling_off_redzone_td_rate:** +0.4979
- **home_rolling_def_epa_per_play:** +0.2293
- **home_rolling_def_explosive_rate:** -0.3587
- **home_rolling_def_redzone_td_rate:** +0.2099
- **home_rolling_qb_epa:** +0.8224
- **away_rolling_off_epa_per_play:** +0.4507
- **away_rolling_off_snaps:** +0.1014
- **away_rolling_off_early_down_success_rate:** +0.1385
- **away_rolling_off_explosive_rate:** +0.4558
- **away_rolling_off_redzone_td_rate:** +0.1160
- **away_rolling_def_epa_per_play:** +0.0229
- **away_rolling_def_explosive_rate:** +0.3073
- **away_rolling_def_redzone_td_rate:** +0.2616
- **away_rolling_qb_epa:** +0.4361
- **is_dome:** +0.5131
- **wind:** -0.6148
- **home_rest:** -0.0425
- **away_rest:** -0.3413
