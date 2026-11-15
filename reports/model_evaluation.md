# Model Evaluation Report

## Features Included
- **Team Efficiency:** Trailing Offensive & Defensive EPA/Play
- **Tempo & Drive Finishing:** Snaps, Red Zone TD Rate, Explosive Play Rate
- **Environment:** Dome Status & Kickoff Wind Speed

## Mathematical Performance
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | 13.6036 |
| **Ridge Model** | 13.2550 |

**Improvement:** 0.3486 points per game.
**Status:** ✅ ACCEPTED

### Learned Feature Weights
- **home_rolling_off_epa_per_play:** +0.9793
- **home_rolling_off_snaps:** +0.3859
- **home_rolling_off_early_down_success_rate:** -1.1508
- **home_rolling_off_explosive_rate:** +1.0135
- **home_rolling_off_redzone_td_rate:** +0.5190
- **home_rolling_def_epa_per_play:** +0.3756
- **home_rolling_qb_epa:** +1.2908
- **away_rolling_off_epa_per_play:** -0.8380
- **away_rolling_off_snaps:** +0.6923
- **away_rolling_off_early_down_success_rate:** +0.7117
- **away_rolling_off_explosive_rate:** +0.1694
- **away_rolling_off_redzone_td_rate:** +0.4674
- **away_rolling_def_epa_per_play:** +0.5200
- **away_rolling_qb_epa:** +1.7177
- **is_dome:** +1.0988
- **wind:** -1.2131
