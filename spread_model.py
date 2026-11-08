import pandas as pd
import numpy as np
import os
import pickle
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score
import config

def train_spread_models():
    print("Loading modeling features for Spread & Score Prediction...")
    data_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print("modeling_features.csv not found. Run features.py first.")
        return

    # Filter to completed games
    df = df[df['home_score'].notnull() & df['away_score'].notnull()].copy()

    feature_cols = [
        col for col in df.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
    ] + ['is_dome', 'wind']

    # Train / Test split strictly by season
    train_df = df[df['season'].isin(config.TRAIN_YEARS)].copy()
    test_df = df[df['season'].isin(config.TEST_YEARS)].copy()

    X_train = train_df[feature_cols]
    y_train_home = train_df['home_score']
    y_train_away = train_df['away_score']

    X_test = test_df[feature_cols]
    y_test_home = test_df['home_score']
    y_test_away = test_df['away_score']

    print(f"Training independent Home and Away scoring models on {len(train_df)} games...")

    # 1. Model for Home Score
    home_model = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=10.0))
    ])
    home_model.fit(X_train, y_train_home)

    # 2. Model for Away Score
    away_model = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=10.0))
    ])
    away_model.fit(X_train, y_train_away)

    # Save both models
    with open(os.path.join(config.MODEL_DIR, 'home_score_model.pkl'), 'wb') as f:
        pickle.dump(home_model, f)
    with open(os.path.join(config.MODEL_DIR, 'away_score_model.pkl'), 'wb') as f:
        pickle.dump(away_model, f)

    # Evaluate on Test Set
    test_df['pred_home_score'] = home_model.predict(X_test)
    test_df['pred_away_score'] = away_model.predict(X_test)
    
    test_df['actual_margin'] = test_df['home_score'] - test_df['away_score']
    test_df['pred_margin'] = test_df['pred_home_score'] - test_df['pred_away_score']

    # Win Accuracy (% of time model picked the outright winner)
    actual_winner = (test_df['actual_margin'] > 0).astype(int)
    predicted_winner = (test_df['pred_margin'] > 0).astype(int)
    win_accuracy = accuracy_score(actual_winner, predicted_winner)

    margin_mae = mean_absolute_error(test_df['actual_margin'], test_df['pred_margin'])
    home_rmse = np.sqrt(mean_squared_error(test_df['home_score'], test_df['pred_home_score']))
    away_rmse = np.sqrt(mean_squared_error(test_df['away_score'], test_df['pred_away_score']))

    # Write Evaluation Report
    report_path = os.path.join(config.REPORTS_DIR, 'spread_model_evaluation.md')
    report_content = f"""# Spread & Projected Score Model Evaluation

## Setup
- **Training Seasons:** {config.TRAIN_YEARS} ({len(train_df)} games)
- **Testing Seasons:** {config.TEST_YEARS} ({len(test_df)} games)
- **Methodology:** Dual Independent Ridge Regressors (Predicting Home & Away Scores Separately)

## Mathematical Performance
| Metric | Model Result |
|--------|:------------:|
| **Straight-Up Winner Accuracy** | **{win_accuracy * 100:.1f}%** |
| **Point Differential MAE** | {margin_mae:.2f} points |
| **Home Score RMSE** | {home_rmse:.2f} points |
| **Away Score RMSE** | {away_rmse:.2f} points |

### Architecture
By predicting Home and Away points individually:
1. `Projected Score` = Home Score & Away Score
2. `Model Fair Spread` = Home Score - Away Score
3. `Win Probability` = Derived via Normal CDF using point differential variance
"""
    with open(report_path, 'w') as f:
        f.write(report_content)

    print(f"Spread model trained! Evaluation report written: {report_path}")

if __name__ == "__main__":
    train_spread_models()
