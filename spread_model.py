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
    print("Training Home and Away scoring models in spread_model.py...")
    data_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    
    df = pd.read_csv(data_path)
    df = df[df['home_score'].notnull() & df['away_score'].notnull()].copy()

    feature_cols = [
        col for col in df.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
    ] + ['is_dome', 'wind']

    train_df = df[df['season'].isin(config.TRAIN_YEARS)].copy()
    test_df = df[df['season'].isin(config.TEST_YEARS)].copy()

    X_train = train_df[feature_cols]
    y_train_home = train_df['home_score']
    y_train_away = train_df['away_score']

    X_test = test_df[feature_cols]
    y_test_home = test_df['home_score']
    y_test_away = test_df['away_score']

    print(f"Training on {len(train_df)} games with {len(feature_cols)} features...")

    # Train Home Score Model
    home_model = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=10.0))
    ])
    home_model.fit(X_train, y_train_home)

    # Train Away Score Model
    away_model = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=10.0))
    ])
    away_model.fit(X_train, y_train_away)

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    home_path = os.path.join(config.MODEL_DIR, 'home_score_model.pkl')
    away_path = os.path.join(config.MODEL_DIR, 'away_score_model.pkl')

    with open(home_path, 'wb') as f:
        pickle.dump(home_model, f)
    with open(away_path, 'wb') as f:
        pickle.dump(away_model, f)

    print(f"Success! Models saved to {home_path} and {away_path}")

    # Evaluation
    test_df['pred_home_score'] = home_model.predict(X_test)
    test_df['pred_away_score'] = away_model.predict(X_test)
    test_df['actual_margin'] = test_df['home_score'] - test_df['away_score']
    test_df['pred_margin'] = test_df['pred_home_score'] - test_df['pred_away_score']

    actual_winner = (test_df['actual_margin'] > 0).astype(int)
    predicted_winner = (test_df['pred_margin'] > 0).astype(int)
    win_accuracy = accuracy_score(actual_winner, predicted_winner)
    margin_mae = mean_absolute_error(test_df['actual_margin'], test_df['pred_margin'])

    report_path = os.path.join(config.REPORTS_DIR, 'spread_model_evaluation.md')
    report_content = f"""# Spread & Score Model Evaluation

## Setup
- Training Seasons: {config.TRAIN_YEARS} ({len(train_df)} games)
- Testing Seasons: {config.TEST_YEARS} ({len(test_df)} games)

## Mathematical Performance
| Metric | Model Result |
|--------|:------------:|
| **Straight-Up Winner Accuracy** | **{win_accuracy * 100:.1f}%** |
| **Point Differential MAE** | {margin_mae:.2f} points |
"""
    with open(report_path, 'w') as f:
        f.write(report_content)
    print(f"Spread evaluation written to {report_path}")

if __name__ == "__main__":
    train_spread_models()
