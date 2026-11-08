# Model Evaluation Report

## Setup
- **Training Seasons:** [2019, 2020, 2021, 2022, 2023] (1296 games)
- **Testing Seasons:** [2024, 2025, 2026] (666 games)
- **Algorithm:** Ridge Regression (Standardized, L2 Regularization alpha=10.0)

## Features Included
- **Efficiency:** Trailing Offensive & Defensive EPA/Play
- **Drive Finishing:** Trailing Red Zone TD Conversion Rate
- **Game Speed:** Trailing Pace (Snaps) & Explosive Play Rate (20+ yard gains)
- **Environment:** Stadium Dome Status (`is_dome`) & Wind Speed (`wind`)

## Mathematical Performance
| Metric | RMSE |
|--------|------|
| **Naive Baseline** | 13.5952 |
| **Ridge Model (Enhanced)** | 13.3930 |

**Improvement over Baseline:** 0.2022 points per game.
**Status:** ✅ ACCEPTED

### Learned Coefficients
- **home_rolling_off_epa_per_play:** +1.8559
- **home_rolling_off_snaps:** +0.3434
- **home_rolling_off_early_down_success_rate:** -1.2480
- **home_rolling_off_explosive_rate:** +1.0942
- **home_rolling_off_redzone_td_rate:** +0.5146
- **home_rolling_def_epa_per_play:** +0.2440
- **away_rolling_off_epa_per_play:** +0.3839
- **away_rolling_off_snaps:** +0.7626
- **away_rolling_off_early_down_success_rate:** +0.4811
- **away_rolling_off_explosive_rate:** +0.3771
- **away_rolling_off_redzone_td_rate:** +0.5384
- **away_rolling_def_epa_per_play:** +0.3235
- **is_dome:** +1.2505
- **wind:** -1.2071
