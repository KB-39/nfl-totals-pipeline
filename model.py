import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_squared_error, log_loss
import config

def train_and_evaluate():
    print("Training v3.0 Ensemble Totals Model (Season-Blocked CV + Optimal Log-Loss Scale)...")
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
    groups = train_df['season'].values
    
    ridge_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=[25.0, 50.0, 100.0, 250.0, 500.0, 1000.0], cv=5))
    ])
    gbt = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=150,
        min_samples_leaf=40, l2_regularization=10.0, random_state=42
    )
    ensemble = VotingRegressor([('ridge', ridge_pipe), ('gbt', gbt)], weights=[0.6, 0.4])
    ensemble.fit(X_train, y_train)

    best_alpha = float(ensemble.named_estimators_['ridge'].named_steps['ridge'].alpha_)

    # Season-Blocked Leave-One-Season-Out Out-of-Fold CV
    gkf = GroupKFold(n_splits=len(train_df['season'].unique()))
    ridge_oof = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=best_alpha))])
    oof_ens = VotingRegressor([('ridge', ridge_oof), ('gbt', gbt)], weights=[0.6, 0.4])
    oof_preds = cross_val_predict(oof_ens, X_train, y_train, cv=gkf, groups=groups)
    total_std = float(np.std(y_train - oof_preds, ddof=1))

    # Empirically learn positive probability scale via OOF Log-Loss minimization (Zero Guessed Multipliers)
    cal_mask = train_df['total_line'].notnull() & (y_train != train_df['total_line'])
    diffs_cal = (oof_preds[cal_mask] - train_df.loc[cal_mask, 'total_line']).values
    y_cal = (y_train[cal_mask] > train_df.loc[cal_mask, 'total_line']).astype(int).values

    res = minimize_scalar(
        lambda s: log_loss(y_cal, np.clip(norm.cdf(diffs_cal / s), 1e-6, 1.0 - 1e-6)),
        bounds=(10.0, 120.0), method='bounded'
    )
    opt_total_scale = float(res.x)
    print(f" -> Learned OOF Residual STD={total_std:.2f} | Optimal Log-Loss Calibration Scale={opt_total_scale:.2f}")

    with open(os.path.join(config.MODEL_DIR, 'ridge_model.pkl'), 'wb') as f:
        pickle.dump(ensemble, f)
    with open(os.path.join(config.MODEL_DIR, 'total_std.pkl'), 'wb') as f:
        pickle.dump(total_std, f)
    with open(os.path.join(config.MODEL_DIR, 'total_scale.pkl'), 'wb') as f:
        pickle.dump(opt_total_scale, f)

    test_ens = ensemble.predict(X_test)
    test_ridge = ensemble.named_estimators_['ridge'].predict(X_test)
    baseline_pred = np.full(len(y_test), y_train.mean())
    
    ens_rmse = np.sqrt(mean_squared_error(y_test, test_ens))
    ridge_rmse = np.sqrt(mean_squared_error(y_test, test_ridge))
    base_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
    rmse_imp = base_rmse - ens_rmse

    report_path = os.path.join(config.REPORTS_DIR, 'model_evaluation.md')
    report = f"""# v3.0 Ensemble Totals Model Evaluation

## Setup
- **Training Seasons:** {config.TRAIN_YEARS} ({len(train_df)} games)
- **Holdout Test Season:** {config.TEST_YEARS} ({len(test_df)} games)
- **Algorithm:** 60% RidgeCV (`alpha={best_alpha}`) + 40% Regularized GBT (`max_depth=3`)
- **Season-Blocked OOF Residual STD:** `{total_std:.2f}` | **Learned Calibration Scale:** `{opt_total_scale:.2f}`

## Mathematical Performance (2026 Holdout)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | {base_rmse:.4f} |
| **RidgeCV Only** | {ridge_rmse:.4f} |
| **v3.0 Ensemble (Ridge + GBT)** | **{ens_rmse:.4f}** |

**Improvement over Baseline:** {rmse_imp:+.4f} points per game.
**Status:** {'✅ ACCEPTED' if rmse_imp > 0 else '⚠️ REVIEW'}

### Learned Ridge Component Weights
"""
    for feat, coef in zip(feature_cols, ensemble.named_estimators_['ridge'].named_steps['ridge'].coef_):
        report += f"- **{feat}:** {coef:+.4f}\n"

    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Totals v3.0 evaluation written: {report_path}")

if __name__ == "__main__":
    train_and_evaluate()
