# Model Evaluation Report

## Features Included
- **Team Efficiency:** Trailing Offensive & Defensive EPA/Play
- **Tempo & Drive Finishing:** Snaps, Red Zone TD Rate, Explosive Play Rate
- **Environment:** Dome Status & Kickoff Wind Speed

## Mathematical Performance
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | 13.6013 |
| **Ridge Model** | 13.3169 |

**Improvement:** 0.2844 points per game.
**Status:** ✅ ACCEPTED

### Learned Feature Weights
- **home_rolling_off_epa_per_play:** +0.4337
- **home_rolling_off_snaps:** +0.2088
- **home_rolling_off_early_down_success_rate:** -0.3567
- **home_rolling_off_explosive_rate:** +0.6033
- **home_rolling_off_redzone_td_rate:** +0.7315
- **home_rolling_def_epa_per_play:** +0.8018
- **home_rolling_def_explosive_rate:** -0.5905
- **home_rolling_def_redzone_td_rate:** +0.3263
- **home_rolling_qb_epa:** +1.4905
- **away_rolling_off_epa_per_play:** -0.8812
- **away_rolling_off_snaps:** +0.6698
- **away_rolling_off_early_down_success_rate:** +1.0559
- **away_rolling_off_explosive_rate:** +0.6966
- **away_rolling_off_redzone_td_rate:** +0.3477
- **away_rolling_def_epa_per_play:** +0.2913
- **away_rolling_def_explosive_rate:** +0.5095
- **away_rolling_def_redzone_td_rate:** -0.3710
- **away_rolling_qb_epa:** +0.9777
- **is_dome:** +1.3584
- **wind:** -1.1497
