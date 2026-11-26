# v3.0 Ensemble Totals Model Evaluation

## Setup
- **Training Seasons:** [2022, 2023, 2024, 2025] (1087 games)
- **Holdout Test Season:** [2026] (164 games)
- **Algorithm:** 60% RidgeCV (`alpha=1000.0`) + 40% Regularized GBT (`max_depth=3`)
- **Season-Blocked OOF Residual STD:** `13.31` | **Learned Calibration Scale:** `120.00`

## Mathematical Performance (2026 Holdout)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.2095 |
| **RidgeCV Only** | 13.8211 |
| **v3.0 Ensemble (Ridge + GBT)** | **13.7917** |

**Improvement over Baseline:** +0.4178 points per game.
**Status:** ✅ ACCEPTED

### Learned Ridge Component Weights
- **home_rolling_off_epa_per_play:** +0.4077
- **home_rolling_off_snaps:** +0.1750
- **home_rolling_off_early_down_success_rate:** +0.3740
- **home_rolling_off_explosive_rate:** +0.0651
- **home_rolling_off_redzone_td_rate:** +0.4668
- **home_rolling_def_epa_per_play:** +0.0967
- **home_rolling_def_explosive_rate:** -0.4013
- **home_rolling_def_redzone_td_rate:** +0.1847
- **home_rolling_adj_off_epa:** +0.3678
- **home_rolling_adj_def_epa:** +0.3557
- **home_rolling_qb_epa:** +0.7729
- **away_rolling_off_epa_per_play:** +0.3361
- **away_rolling_off_snaps:** +0.0915
- **away_rolling_off_early_down_success_rate:** +0.0853
- **away_rolling_off_explosive_rate:** +0.3986
- **away_rolling_off_redzone_td_rate:** +0.0848
- **away_rolling_def_epa_per_play:** +0.0464
- **away_rolling_def_explosive_rate:** +0.3144
- **away_rolling_def_redzone_td_rate:** +0.2656
- **away_rolling_adj_off_epa:** +0.3890
- **away_rolling_adj_def_epa:** -0.0074
- **away_rolling_qb_epa:** +0.3854
- **is_dome:** +0.5118
- **wind:** -0.6091
- **home_rest:** -0.0412
- **away_rest:** -0.3485
