# Model Evaluation Report (QB-Adjusted)

## Features Included
- **Starting Quarterback:** Trailing Individual QB EPA / Play
- **Team Efficiency:** Trailing Offensive & Defensive EPA / Play
- **Tempo & Drive Finishing:** Snaps, Red Zone TD Rate, Explosive Play Rate
- **Environment:** Dome Status & Kickoff Wind Speed

## Mathematical Performance
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | 13.5952 |
| **Ridge Model (QB-Enhanced)** | 13.2452 |

**Improvement:** 0.3500 points per game.
**Status:** ✅ ACCEPTED

### Learned Feature Weights
- **home_rolling_off_epa_per_play:** +1.0370
- **home_rolling_off_snaps:** +0.3803
- **home_rolling_off_early_down_success_rate:** -1.1620
- **home_rolling_off_explosive_rate:** +1.0162
- **home_rolling_off_redzone_td_rate:** +0.5178
- **home_rolling_def_epa_per_play:** +0.3654
- **home_rolling_qb_epa:** +1.2093
- **away_rolling_off_epa_per_play:** -0.7815
- **away_rolling_off_snaps:** +0.6972
- **away_rolling_off_early_down_success_rate:** +0.6927
- **away_rolling_off_explosive_rate:** +0.1756
- **away_rolling_off_redzone_td_rate:** +0.4661
- **away_rolling_def_epa_per_play:** +0.5076
- **away_rolling_qb_epa:** +1.6402
- **is_dome:** +1.1079
- **wind:** -1.2077
