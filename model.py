import pandas as pd
import numpy as np
import os
import pickle
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_squared_error
import config

def train_and_evaluate():
    print("Training v3.2 Totals Model (Season-Blocked CV + Model Pure Residual Curve)...")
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
    groups = train_df['season'].values
    gkf = GroupKFold(n_splits=len(np.unique(groups)))

    # 1. Causal Alpha Selection on Wide Grid
    alphas = [50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0]
    best_alpha, best_ridge_mse, best_oof_ridge = alphas[0], float('inf'), None
    for a in alphas:
        pipe = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=a))])
        oof = cross_val_predict(pipe, X_train, y_train, cv=gkf, groups=groups)
        mse = mean_squared_error(y_train, oof)
        if mse < best_ridge_mse:
            best_ridge_mse, best_alpha, best_oof_ridge = mse, a, oof

    # 2. Empirically Learned Ensemble Weights
    gbt = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=150,
        min_samples_leaf=40, l2_regularization=10.0, random_state=42
    )
    oof_gbt = cross_val_predict(gbt, X_train, y_train, cv=gkf, groups=groups)

    best_w, best_ens_mse, oof_preds = 1.0, best_ridge_mse, best_oof_ridge
    for w in [0.0, 0.25, 0.5, 0.6, 0.75, 1.0]:
        blend = w * best_oof_ridge + (1.0 - w) * oof_gbt
        mse = mean_squared_error(y_train, blend)
        if mse < best_ens_mse:
            best_ens_mse, best_w, oof_preds = mse, w, blend

    ridge_final = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=best_alpha))])
    ensemble = VotingRegressor([('ridge', ridge_final), ('gbt', gbt)], weights=[best_w, 1.0 - best_w])
    ensemble.fit(X_train, y_train)
    print(f" -> Totals Alpha={best_alpha} | Blend=(Ridge {best_w:.2f}, GBT {1.0 - best_w:.2f})")

    # True Empirical Residual Standard Deviation (Zero Guessed Multipliers)
    total_std = float(np.std(y_train - oof_preds, ddof=1))

    with open(os.path.join(config.MODEL_DIR, 'ridge_model.pkl'), 'wb') as f:
        pickle.dump(ensemble, f)
    with open(os.path.join(config.MODEL_DIR, 'total_std.pkl'), 'wb') as f:
        pickle.dump(total_std, f)

    # 3. Evaluate on Holdout
    report_path = os.path.join(config.REPORTS_DIR, 'model_evaluation.md')
    if len(test_df) == 0:
        with open(report_path, 'w') as f:
            f.write("# v3.2 Totals Evaluation\n\n*No completed holdout games available yet.*\n")
        return

    X_test, y_test = test_df[feature_cols], test_df[config.TARGET_COL]
    test_ens = ensemble.predict(X_test)
    test_ridge = ensemble.named_estimators_['ridge'].predict(X_test)
    baseline_pred = np.full(len(y_test), y_train.mean())
    
    ens_rmse = np.sqrt(mean_squared_error(y_test, test_ens))
    ridge_rmse = np.sqrt(mean_squared_error(y_test, test_ridge))
    base_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
    rmse_imp = base_rmse - ens_rmse

    mkt_mask = test_df['total_line'].notnull()
    mkt_rmse = np.sqrt(mean_squared_error(y_test[mkt_mask], test_df.loc[mkt_mask, 'total_line'])) if mkt_mask.any() else np.nan

    report = f"""# v3.2 Ensemble Totals Model Evaluation

## Setup
- **Training Seasons:** {config.TRAIN_YEARS} ({len(train_df)} games)
- **Holdout Test Season:** {config.TEST_YEARS} ({len(test_df)} games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha={best_alpha}`, weight `{best_w:.2f}`) + Regularized GBT (weight `{1.0 - best_w:.2f}`)
- **Empirical Residual STD:** `{total_std:.2f}` points (Model Pure Predictive Error)

## Mathematical Performance (2026 Holdout)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | {base_rmse:.4f} |
| **RidgeCV Only** | {ridge_rmse:.4f} |
| **v3.2 Learned Ensemble** | **{ens_rmse:.4f}** |
| **Market Closing Total (Reference)** | {mkt_rmse:.4f} |

**Improvement over Baseline:** {rmse_imp:+.4f} points per game.
**Status:** {'✅ ACCEPTED' if rmse_imp > 0 else '⚠️ REVIEW'}

### Learned Ridge Component Weights
"""
    for feat, coef in zip(feature_cols, ensemble.named_estimators_['ridge'].named_steps['ridge'].coef_):
        report += f"- **{feat}:** {coef:+.4f}\n"

    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Totals v3.2 evaluation written: {report_path}")

if __name__ == "__main__":
    train_and_evaluate()
