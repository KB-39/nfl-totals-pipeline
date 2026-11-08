import pandas as pd
import numpy as np
import os
import pickle
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import config

def train_and_evaluate():
    print("Loading modeling features...")
    data_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print("modeling_features.csv not found. Run features.py first.")
        return

    # Automatically identify all rolling features + environmental stadium features
    feature_cols = [
        col for col in df.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
    ] + ['is_dome', 'wind']
    
    # Filter to games where score is present
    df = df[df[config.TARGET_COL].notnull()].copy()
    
    # Train / Test Split strictly by Time
    train_df = df[df['season'].isin(config.TRAIN_YEARS)].copy()
    test_df = df[df['season'].isin(config.TEST_YEARS)].copy()
    
    X_train = train_df[feature_cols]
    y_train = train_df[config.TARGET_COL]
    
    X_test = test_df[feature_cols]
    y_test = test_df[config.TARGET_COL]
    
    print(f"Training on {len(train_df)} games with {len(feature_cols)} features...")
    print(f"Testing on {len(test_df)} games...")
    
    # Ridge handles multicollinearity among EPA, Explosive rate, and Red Zone stats
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=10.0))  # Slightly higher regularization for expanded feature space
    ])
    
    model.fit(X_train, y_train)
    
    # Save model
    model_path = os.path.join(config.MODEL_DIR, 'ridge_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Predictions
    test_df['model_predicted_total'] = model.predict(X_test)
    naive_baseline_prediction = y_train.mean()
    test_df['baseline_predicted_total'] = naive_baseline_prediction
    
    # Evaluation
    model_rmse = np.sqrt(mean_squared_error(test_df[config.TARGET_COL], test_df['model_predicted_total']))
    baseline_rmse = np.sqrt(mean_squared_error(test_df[config.TARGET_COL], test_df['baseline_predicted_total']))
    rmse_improvement = baseline_rmse - model_rmse
    is_positive_value = rmse_improvement > 0
    
    # Save Report
    report_path = os.path.join(config.REPORTS_DIR, 'model_evaluation.md')
    report_content = f"""# Model Evaluation Report

## Setup
- **Training Seasons:** {config.TRAIN_YEARS} ({len(train_df)} games)
- **Testing Seasons:** {config.TEST_YEARS} ({len(test_df)} games)
- **Algorithm:** Ridge Regression (Standardized, L2 Regularization alpha=10.0)

## Features Included
- **Efficiency:** Trailing Offensive & Defensive EPA/Play
- **Drive Finishing:** Trailing Red Zone TD Conversion Rate
- **Game Speed:** Trailing Pace (Snaps) & Explosive Play Rate (20+ yard gains)
- **Environment:** Stadium Dome Status (`is_dome`) & Wind Speed (`wind`)

## Mathematical Performance
| Metric | RMSE |
|--------|------|
| **Naive Baseline** | {baseline_rmse:.4f} |
| **Ridge Model (Enhanced)** | {model_rmse:.4f} |

**Improvement over Baseline:** {rmse_improvement:.4f} points per game.
**Status:** {'✅ ACCEPTED' if is_positive_value else '❌ REJECTED'}

### Learned Coefficients
"""
    ridge_step = model.named_steps['ridge']
    for feature, coef in zip(feature_cols, ridge_step.coef_):
        report_content += f"- **{feature}:** {coef:+.4f}\n"
        
    with open(report_path, 'w') as f:
        f.write(report_content)
        
    print(f"Evaluation report written: {report_path}")

if __name__ == "__main__":
    train_and_evaluate()
