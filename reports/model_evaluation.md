# Model Evaluation Report

## Features Included
- **Team Efficiency:** Trailing Offensive & Defensive EPA/Play
- **Tempo & Drive Finishing:** Snaps, Red Zone TD Rate, Explosive Play Rate
- **Environment:** Dome Status & Kickoff Wind Speed

## Mathematical Performance
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | 13.6013 |
| **Ridge Model** | 13.3156 |

**Improvement:** 0.2857 points per game.
**Status:** ✅ ACCEPTED

### Learned Feature Weights
- **home_rolling_off_epa_per_play:** +0.4479
- **home_rolling_off_snaps:** +0.2231
- **home_rolling_off_early_down_success_rate:** -0.3853
- **home_rolling_off_explosive_rate:** +0.5681
- **home_rolling_off_redzone_td_rate:** +0.7203
- **home_rolling_def_epa_per_play:** +0.8847
- **home_rolling_def_explosive_rate:** -0.6261
- **home_rolling_def_redzone_td_rate:** +0.2581
- **home_rolling_qb_epa:** +1.5739
- **away_rolling_off_epa_per_play:** -0.9876
- **away_rolling_off_snaps:** +0.6566
- **away_rolling_off_early_down_success_rate:** +1.1240
- **away_rolling_off_explosive_rate:** +0.6654
- **away_rolling_off_redzone_td_rate:** +0.3073
- **away_rolling_def_epa_per_play:** +0.2720
- **away_rolling_def_explosive_rate:** +0.5338
- **away_rolling_def_redzone_td_rate:** -0.3587
- **away_rolling_qb_epa:** +1.0988
- **is_dome:** +1.3521
- **wind:** -1.1513
