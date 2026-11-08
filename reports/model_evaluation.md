# Model Evaluation Report

## Setup
- **Training Seasons:** [2019, 2020, 2021, 2022, 2023] (1296 games)
- **Testing Seasons:** [2024, 2025, 2026] (666 games)
- **Target Variable:** Actual Total Points
- **Algorithm:** Ridge Regression (Standardized Features, L2 Regularization)

## Feature Set (No Look-Ahead Bias)
All features are strictly trailing 8-game averages calculated prior to kickoff.

## Mathematical Performance
We strictly compare the Model's RMSE against a Naive Baseline (predicting the historical train average of 45.61 points for every game).

| Metric | RMSE |
|--------|------|
| **Naive Baseline** | 13.5952 |
| **Ridge Model** | 13.3953 |

### Conclusion
**Improvement over Baseline:** 0.1999 points per game.
**Status:** ✅ ACCEPTED - The model successfully proves mathematical edge over a naive guess.

### Learned Coefficients
- **home_rolling_off_epa_per_play:** 2.9781
- **home_rolling_off_snaps:** 0.2904
- **home_rolling_off_early_down_success_rate:** -1.5340
- **home_rolling_def_epa_per_play:** 0.5001
- **away_rolling_off_epa_per_play:** 0.8492
- **away_rolling_off_snaps:** 0.6831
- **away_rolling_off_early_down_success_rate:** 0.4368
- **away_rolling_def_epa_per_play:** 0.3551
