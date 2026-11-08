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

    # Define Feature Columns
    feature_cols = [col for col in df.columns if col.startswith('home_rolling_') or col.startswith('away_rolling_')]
    
    # Train / Test Split strictly by Time (No Look-Ahead)
    train_df = df[df['season'].isin(config.TRAIN_YEARS)].copy()
    test_df = df[df['season'].isin(config.TEST_YEARS)].copy()
    
    X_train = train_df[feature_cols]
    y_train = train_df[config.TARGET_COL]
    
    X_test = test_df[feature_cols]
    y_test = test_df[config.TARGET_COL]
    
    print(f"Training on {len(train_df)} games (Seasons: {config.TRAIN_YEARS})")
    print(f"Testing on {len(test_df)} games (Seasons: {config.TEST_YEARS})")
    
    # Mathematical Modeling: Standardize features, apply Ridge Regression
    # Ridge handles multicollinearity naturally via L2 regularization
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=1.0))
    ])
    
    print("Fitting Ridge Regression Model...")
    model.fit(X_train, y_train)
    
    # Save the trained model
    model_path = os.path.join(config.MODEL_DIR, 'ridge_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {model_path}")
    
    # Predictions
    test_df['model_predicted_total'] = model.predict(X_test)
    
    # ---------------------------------------------------------
    # Strict Mathematical Evaluation
    # ---------------------------------------------------------
    # Baseline: The naive approach is just predicting the Historical Train Average Total
    naive_baseline_prediction = y_train.mean()
    test_df['baseline_predicted_total'] = naive_baseline_prediction
    
    # Calculate RMSE (Root Mean Squared Error)
    model_rmse = np.sqrt(mean_squared_error(test_df[config.TARGET_COL], test_df['model_predicted_total']))
    baseline_rmse = np.sqrt(mean_squared_error(test_df[config.TARGET_COL], test_df['baseline_predicted_total']))
    
    rmse_improvement = baseline_rmse - model_rmse
    is_positive_value = rmse_improvement > 0
    
    print(f"Model RMSE: {model_rmse:.4f}")
    print(f"Baseline RMSE: {baseline_rmse:.4f}")
    
    # Generate Markdown Report
    report_path = os.path.join(config.REPORTS_DIR, 'model_evaluation.md')
    report_content = f"""# Model Evaluation Report

## Setup
- **Training Seasons:** {config.TRAIN_YEARS} ({len(train_df)} games)
- **Testing Seasons:** {config.TEST_YEARS} ({len(test_df)} games)
- **Target Variable:** Actual Total Points
- **Algorithm:** Ridge Regression (Standardized Features, L2 Regularization)

## Feature Set (No Look-Ahead Bias)
All features are strictly trailing {config.ROLLING_WINDOW}-game averages calculated prior to kickoff.

## Mathematical Performance
We strictly compare the Model's RMSE against a Naive Baseline (predicting the historical train average of {naive_baseline_prediction:.2f} points for every game).

| Metric | RMSE |
|--------|------|
| **Naive Baseline** | {baseline_rmse:.4f} |
| **Ridge Model** | {model_rmse:.4f} |

### Conclusion
**Improvement over Baseline:** {rmse_improvement:.4f} points per game.
**Status:** {'✅ ACCEPTED' if is_positive_value else '❌ REJECTED'} - The model {'successfully proves' if is_positive_value else 'fails to prove'} mathematical edge over a naive guess.

### Learned Coefficients
"""
    # Extract coefficients to log in the report
    ridge_step = model.named_steps['ridge']
    coefficients = ridge_step.coef_
    
    for feature, coef in zip(feature_cols, coefficients):
        report_content += f"- **{feature}:** {coef:.4f}\n"
        
    with open(report_path, 'w') as f:
        f.write(report_content)
        
    print(f"Evaluation report generated: {report_path}")

if __name__ == "__main__":
    train_and_evaluate()
