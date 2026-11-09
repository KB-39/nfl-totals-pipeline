# Model Evaluation Report

## Features Included
- **Team Efficiency:** Trailing Offensive & Defensive EPA/Play
- **Tempo & Drive Finishing:** Snaps, Red Zone TD Rate, Explosive Play Rate
- **Environment:** Dome Status & Kickoff Wind Speed

## Mathematical Performance
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | 13.6139 |
| **Ridge Model** | 13.3798 |

**Improvement:** 0.2341 points per game.
**Status:** ✅ ACCEPTED

### Learned Feature Weights
- **home_rolling_off_epa_per_play:** +1.6642
- **home_rolling_off_snaps:** -0.0157
- **home_rolling_off_early_down_success_rate:** -0.6964
- **home_rolling_off_explosive_rate:** +1.2110
- **home_rolling_off_redzone_td_rate:** +0.1864
- **home_rolling_def_epa_per_play:** -0.0622
- **away_rolling_off_epa_per_play:** +0.3452
- **away_rolling_off_snaps:** +1.1157
- **away_rolling_off_early_down_success_rate:** +0.6316
- **away_rolling_off_explosive_rate:** +0.0308
- **away_rolling_off_redzone_td_rate:** +0.5776
- **away_rolling_def_epa_per_play:** +0.4284
- **is_dome:** +0.8823
- **wind:** -1.6312
