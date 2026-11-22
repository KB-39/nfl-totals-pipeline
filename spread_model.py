import pandas as pd
import numpy as np
import os
import pickle
from sklearn.linear_model import Ridge, RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_absolute_error, accuracy_score, brier_score_loss
import config

def train_spread_models():
    print("Training v2.0 Direct Margin Model (RidgeCV + Win & Cover Calibrators)...")
    data_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    df = pd.read_csv(data_path)
    df = df[df['home_score'].notnull() & df['away_score'].notnull()].copy()
    df['actual_margin'] = df['home_score'] - df['away_score']

    feature_cols = [
        col for col in df.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
    ] + ['is_dome', 'wind', 'rest_diff']
    feature_cols = [c for c in feature_cols if c in df.columns]

    train_df = df[df['season'].isin(config.TRAIN_YEARS)].copy()
    test_df = df[df['season'].isin(config.TEST_YEARS)].copy()

    X_train, y_train = train_df[feature_cols], train_df['actual_margin']
    X_test, y_test = test_df[feature_cols], test_df['actual_margin']

    # 1. Direct Margin Model with RidgeCV (Cures Double-Shrinkage Underdog Bias)
    margin_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=[25.0, 50.0, 100.0, 250.0, 500.0, 1000.0], cv=5))
    ])
    margin_pipe.fit(X_train, y_train)
    best_alpha = float(margin_pipe.named_steps['ridge'].alpha_)
    print(f" -> Optimal Margin Alpha learned by RidgeCV: {best_alpha}")

    # 2. Out-of-Fold CV Predictions for Empirical Calibrators
    oof_pipe = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=best_alpha))])
    oof_margin = cross_val_predict(oof_pipe, X_train, y_train, cv=5)
    margin_std = float(np.std(y_train - oof_margin))

    # Calibrate Win Probability from Margin
    win_mask = y_train != 0
    win_cal = LogisticRegression()
    win_cal.fit(oof_margin[win_mask].reshape(-1, 1), (y_train[win_mask] > 0).astype(int))

    # Calibrate Spread Cover Probability from (Model Margin - Market Spread)
    sp_mask = train_df['spread_line'].notnull() & (y_train != train_df['spread_line'])
    X_sp_cal = (oof_margin[sp_mask] - train_df.loc[sp_mask, 'spread_line']).values.reshape(-1, 1)
    y_sp_cal = (y_train[sp_mask] > train_df.loc[sp_mask, 'spread_line']).astype(int)
    spread_cal = LogisticRegression()
    spread_cal.fit(X_sp_cal, y_sp_cal)

    # Save Models & Calibrators
    with open(os.path.join(config.MODEL_DIR, 'margin_model.pkl'), 'wb') as f:
        pickle.dump(margin_pipe, f)
    with open(os.path.join(config.MODEL_DIR, 'win_prob_calibrator.pkl'), 'wb') as f:
        pickle.dump(win_cal, f)
    with open(os.path.join(config.MODEL_DIR, 'spread_calibrator.pkl'), 'wb') as f:
        pickle.dump(spread_cal, f)
    with open(os.path.join(config.MODEL_DIR, 'margin_std.pkl'), 'wb') as f:
        pickle.dump(margin_std, f)

    # 3. Evaluate on 2026 Holdout
    test_margin = margin_pipe.predict(X_test)
    baseline_margin = np.full(len(y_test), y_train.mean())
    
    model_mae = mean_absolute_error(y_test, test_margin)
    base_mae = mean_absolute_error(y_test, baseline_margin)
    
    valid_win = y_test != 0
    su_acc = accuracy_score((y_test[valid_win] > 0).astype(int), (test_margin[valid_win] > 0).astype(int))
    win_probs = win_cal.predict_proba(test_margin[valid_win].reshape(-1, 1))[:, 1]
    win_brier = brier_score_loss((y_test[valid_win] > 0).astype(int), win_probs)

    report_path = os.path.join(config.REPORTS_DIR, 'spread_model_evaluation.md')
    report = f"""# v2.0 Direct Margin Model Evaluation

## Setup
- **Training Seasons:** {config.TRAIN_YEARS} ({len(train_df)} games)
- **Holdout Test Season:** {config.TEST_YEARS} ({len(test_df)} games)
- **Algorithm:** Direct Margin RidgeCV (Optimal Alpha = `{best_alpha}`)
- **Empirical Margin Residual STD:** `{margin_std:.2f}` points

## Mathematical Performance (2026 Holdout)
| Metric | Result |
|--------|:------:|
| **Straight-Up Winner Accuracy** | **{su_acc * 100:.1f}%** |
| **Win Probability Brier Score** | {win_brier:.4f} |
| **Model Margin MAE** | {model_mae:.2f} pts *(Baseline: {base_mae:.2f})* |
"""
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Spread v2.0 evaluation written: {report_path}")

if __name__ == "__main__":
    train_spread_models()
