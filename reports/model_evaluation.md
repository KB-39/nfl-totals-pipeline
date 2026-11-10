# Model Evaluation Report

## Features Included
- **Team Efficiency:** Trailing Offensive & Defensive EPA/Play
- **Tempo & Drive Finishing:** Snaps, Red Zone TD Rate, Explosive Play Rate
- **Environment:** Dome Status & Kickoff Wind Speed

## Mathematical Performance
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | 13.6135 |
| **Ridge Model** | 13.4234 |

**Improvement:** 0.1901 points per game.
**Status:** ✅ ACCEPTED

### Learned Feature Weights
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
