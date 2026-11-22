import pandas as pd
import numpy as np
import os
import pickle
from sklearn.linear_model import Ridge, RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_squared_error
import config

def train_and_evaluate():
    print("Training v2.0 Totals Model (RidgeCV + Empirical Probability Calibration)...")
    data_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    df = pd.read_csv(data_path)

    feature_cols = [
        col for col in df.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
    ] + ['is_dome', 'wind', 'home_rest', 'away_rest']
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    df = df[df[config.TARGET_COL].notnull()].copy()
    train_df = df[df['season'].isin(config.TRAIN_YEARS)].copy()
    test_df = df[df['season'].isin(config.TEST_YEARS)].copy()
    
    X_train, y_train = train_df[feature_cols], train_df[config.TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[config.TARGET_COL]
    
    # 1. Learn optimal regularization penalty via Cross-Validation
    cv_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=[25.0, 50.0, 100.0, 250.0, 500.0, 1000.0], cv=5))
    ])
    cv_pipe.fit(X_train, y_train)
    best_alpha = float(cv_pipe.named_steps['ridge'].alpha_)
    print(f" -> Optimal Totals Alpha learned by RidgeCV: {best_alpha}")

    # 2. Out-of-Fold CV Predictions for Honest Calibration (Zero Leakage)
    oof_pipe = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=best_alpha))])
    oof_preds = cross_val_predict(oof_pipe, X_train, y_train, cv=5)
    total_std = float(np.std(y_train - oof_preds))

    # 3. Empirical Probability Calibrator vs Market Total
    cal_mask = train_df['total_line'].notnull() & (y_train != train_df['total_line'])
    X_cal = (oof_preds[cal_mask] - train_df.loc[cal_mask, 'total_line']).values.reshape(-1, 1)
    y_cal = (y_train[cal_mask] > train_df.loc[cal_mask, 'total_line']).astype(int)
    total_calibrator = LogisticRegression()
    total_calibrator.fit(X_cal, y_cal)

    # Save Models & Calibrators
    with open(os.path.join(config.MODEL_DIR, 'ridge_model.pkl'), 'wb') as f:
        pickle.dump(cv_pipe, f)
    with open(os.path.join(config.MODEL_DIR, 'total_calibrator.pkl'), 'wb') as f:
        pickle.dump(total_calibrator, f)
    with open(os.path.join(config.MODEL_DIR, 'total_std.pkl'), 'wb') as f:
        pickle.dump(total_std, f)

    # 4. Evaluate on Strictly Out-of-Sample 2026 Holdout
    test_preds = cv_pipe.predict(X_test)
    baseline_pred = np.full(len(y_test), y_train.mean())
    
    model_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
    rmse_imp = baseline_rmse - model_rmse

    report_path = os.path.join(config.REPORTS_DIR, 'model_evaluation.md')
    report = f"""# v2.0 Totals Model Evaluation Report

## Setup
- **Training Seasons:** {config.TRAIN_YEARS} ({len(train_df)} games)
- **Holdout Test Season:** {config.TEST_YEARS} ({len(test_df)} games)
- **Algorithm:** RidgeCV (Optimal Learned Alpha = `{best_alpha}`)
- **Empirical Residual STD:** `{total_std:.2f}` points

## Mathematical Performance (2026 Holdout)
| Metric | RMSE |
|--------|:----:|
| **Naive Baseline** | {baseline_rmse:.4f} |
| **v2.0 RidgeCV Model** | {model_rmse:.4f} |

**Improvement:** {rmse_imp:+.4f} points per game.
**Status:** {'✅ ACCEPTED' if rmse_imp > 0 else '⚠️ REVIEW'}

### Learned Feature Weights
"""
    for feat, coef in zip(feature_cols, cv_pipe.named_steps['ridge'].coef_):
        report += f"- **{feat}:** {coef:+.4f}\n"

    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Totals v2.0 evaluation written: {report_path}")

if __name__ == "__main__":
    train_and_evaluate()
