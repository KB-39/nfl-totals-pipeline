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
    print("Loading modeling features with QB EPA...")
    data_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print("modeling_features.csv not found. Run features.py first.")
        return

    # Automatically identify all rolling team & QB features + environment
    feature_cols = [
        col for col in df.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
    ] + ['is_dome', 'wind']
    
    df = df[df[config.TARGET_COL].notnull()].copy()
    
    train_df = df[df['season'].isin(config.TRAIN_YEARS)].copy()
    test_df = df[df['season'].isin(config.TEST_YEARS)].copy()
    
    X_train = train_df[feature_cols]
    y_train = train_df[config.TARGET_COL]
    
    X_test = test_df[feature_cols]
    y_test = test_df[config.TARGET_COL]
    
    print(f"Training Totals Ridge Model on {len(train_df)} games with {len(feature_cols)} features...")
    
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=10.0))
    ])
    model.fit(X_train, y_train)
    
    # Save model
    with open(os.path.join(config.MODEL_DIR, 'ridge_model.pkl'), 'wb') as f:
        pickle.dump(model, f)
    
    # Evaluation
    test_df['model_predicted_total'] = model.predict(X_test)
    naive_baseline = y_train.mean()
    test_df['baseline_predicted_total'] = naive_baseline
    
    model_rmse = np.sqrt(mean_squared_error(test_df[config.TARGET_COL], test_df['model_predicted_total']))
    baseline_rmse = np.sqrt(mean_squared_error(test_df[config.TARGET_COL], test_df['baseline_predicted_total']))
    rmse_improvement = baseline_rmse - model_rmse
    
    report_path = os.path.join(config.REPORTS_DIR, 'model_evaluation.md')
    report_content = f"""# Model Evaluation Report (QB-Adjusted)

## Features Included
- **Starting Quarterback:** Trailing Individual QB EPA / Play
- **Team Efficiency:** Trailing Offensive & Defensive EPA / Play
- **Tempo & Drive Finishing:** Snaps, Red Zone TD Rate, Explosive Play Rate
- **Environment:** Dome Status & Kickoff Wind Speed

## Mathematical Performance
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | {baseline_rmse:.4f} |
| **Ridge Model (QB-Enhanced)** | {model_rmse:.4f} |

**Improvement:** {rmse_improvement:.4f} points per game.
**Status:** {'✅ ACCEPTED' if rmse_improvement > 0 else '❌ REJECTED'}

### Learned Feature Weights
"""
    ridge_step = model.named_steps['ridge']
    for feature, coef in zip(feature_cols, ridge_step.coef_):
        report_content += f"- **{feature}:** {coef:+.4f}\n"
        
    with open(report_path, 'w') as f:
        f.write(report_content)
    print(f"Totals evaluation written: {report_path}")

if __name__ == "__main__":
    train_and_evaluate()
