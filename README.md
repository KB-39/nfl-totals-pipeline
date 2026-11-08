# NFL Total Points Prediction Pipeline

A fully automated, machine learning pipeline designed to predict NFL Pregame Total Points using strictly historical play-by-play data. 

### Project Rules
1. **Zero Betting / Zero Odds:** This is a pure mathematical exercise in predicting total points. There is no web scraping of sportsbooks, no betting odds, and no betting advice.
2. **Free Data Only:** Built entirely on top of `nfl_data_py` (the Python wrapper for nflfastR).
3. **No Look-Ahead Bias:** Features are rigorously constructed using strictly trailing rolling averages prior to kickoff.
4. **No Guessed Coefficients:** Every parameter is learned empirically by a Ridge regression model trained on historical data.

### Pipeline Architecture
- **Phase 1:** Data & Feature Engineering (Trailing Rolling Averages for Offense/Defense)
- **Phase 2:** Model & Evaluation (Ridge Regression, Holdout Validation)
- **Phase 3:** PMF & Projections (Mathematical Threshold Extraction)
- **Phase 4:** Forward Logging & Scoring (Brier Score, MAE tracking)
- **Phase 5:** Automation (GitHub Actions Daily Runs)
