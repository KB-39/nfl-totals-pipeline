import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, accuracy_score, brier_score_loss
import config

def train_spread_models():
    print("Training v4.1 Direct Margin Model (Non-QB Injuries, Tempo, PROE, ST, Stable EPA)...")
    data_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    df = pd.read_csv(data_path)
    df = df[df['home_score'].notnull() & df['away_score'].notnull()].copy()
    df['actual_margin'] = df['home_score'] - df['away_score']

    feature_cols = [
        col for col in df.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
        or col.startswith('home_missing_') or col.startswith('away_missing_')
    ] + ['is_dome', 'wind', 'temp', 'div_game', 'wind_x_pass', 'rest_diff']
    feature_cols = [c for c in feature_cols if c in df.columns]

    train_df = df[df['season'].isin(config.TRAIN_YEARS)].copy()
    test_df = df[df['season'].isin(config.TEST_YEARS)].copy()

    X_train, y_train = train_df[feature_cols], train_df['actual_margin']
    groups = train_df['season'].values
    gkf = GroupKFold(n_splits=len(np.unique(groups)))

    alphas = [50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0]
    best_alpha, best_ridge_mse, best_oof_ridge = alphas[0], float('inf'), None
    for a in alphas:
        pipe = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=a))])
        oof = cross_val_predict(pipe, X_train, y_train, cv=gkf, groups=groups)
        mse = np.mean((y_train - oof) ** 2)
        if mse < best_ridge_mse:
            best_ridge_mse, best_alpha, best_oof_ridge = mse, a, oof

    gbt = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=150,
        min_samples_leaf=40, l2_regularization=10.0, random_state=42
    )
    oof_gbt = cross_val_predict(gbt, X_train, y_train, cv=gkf, groups=groups)

    best_w, best_ens_mse, oof_margin = 1.0, best_ridge_mse, best_oof_ridge
    for w in [0.0, 0.25, 0.5, 0.6, 0.75, 1.0]:
        blend = w * best_oof_ridge + (1.0 - w) * oof_gbt
        mse = np.mean((y_train - blend) ** 2)
        if mse < best_ens_mse:
            best_ens_mse, best_w, oof_margin = mse, w, blend

    ridge_final = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=best_alpha))])
    margin_ens = VotingRegressor([('ridge', ridge_final), ('gbt', gbt)], weights=[best_w, 1.0 - best_w])
    margin_ens.fit(X_train, y_train)
    print(f" -> v4.1 Margin Alpha={best_alpha} | Blend=(Ridge {best_w:.2f}, GBT {1.0 - best_w:.2f})")

    margin_std = float(np.std(y_train - oof_margin, ddof=1))

    win_mask = y_train != 0
    win_cal = LogisticRegression(fit_intercept=False)
    win_cal.fit(oof_margin[win_mask].reshape(-1, 1), (y_train[win_mask] > 0).astype(int))

    sp_mask = train_df['spread_line'].notnull() & (y_train != train_df['spread_line'])
    X_sp_cal = (oof_margin[sp_mask] - train_df.loc[sp_mask, 'spread_line']).values.reshape(-1, 1)
    y_sp_cal = (y_train[sp_mask] > train_df.loc[sp_mask, 'spread_line']).astype(int)
    spread_cal = LogisticRegression(fit_intercept=False)
    spread_cal.fit(X_sp_cal, y_sp_cal)

    with open(os.path.join(config.MODEL_DIR, 'margin_model.pkl'), 'wb') as f: pickle.dump(margin_ens, f)
    with open(os.path.join(config.MODEL_DIR, 'win_prob_calibrator.pkl'), 'wb') as f: pickle.dump(win_cal, f)
    with open(os.path.join(config.MODEL_DIR, 'spread_calibrator.pkl'), 'wb') as f: pickle.dump(spread_cal, f)
    with open(os.path.join(config.MODEL_DIR, 'margin_std.pkl'), 'wb') as f: pickle.dump(margin_std, f)

    report_path = os.path.join(config.REPORTS_DIR, 'spread_model_evaluation.md')
    if len(test_df) == 0:
        with open(report_path, 'w') as f:
            f.write("# v4.1 Margin Evaluation\n\n*No completed holdout games available yet.*\n")
        return

    X_test, y_test = test_df[feature_cols], test_df['actual_margin']
    test_margin = margin_ens.predict(X_test)
    baseline_margin = np.full(len(y_test), y_train.mean())
    
    valid_win = y_test != 0
    su_acc = accuracy_score((y_test[valid_win] > 0).astype(int), (test_margin[valid_win] > 0).astype(int))
    win_probs = win_cal.predict_proba(test_margin[valid_win].reshape(-1, 1))[:, 1]
    win_brier = brier_score_loss((y_test[valid_win] > 0).astype(int), win_probs)
    model_mae = mean_absolute_error(y_test, test_margin)
    base_mae = mean_absolute_error(y_test, baseline_margin)

    mkt_mask = valid_win & test_df['spread_line'].notnull() & (test_df['spread_line'] != 0)
    if mkt_mask.any():
        mkt_actuals = y_test[mkt_mask]
        mkt_lines = test_df.loc[mkt_mask, 'spread_line']
        mkt_acc = accuracy_score((mkt_actuals > 0).astype(int), (mkt_lines > 0).astype(int))
        mkt_margin_std = float(np.std(mkt_actuals - mkt_lines, ddof=1))
        mkt_brier = brier_score_loss((mkt_actuals > 0).astype(int), norm.cdf(mkt_lines / mkt_margin_std))
        mkt_mae = mean_absolute_error(mkt_actuals, mkt_lines)
    else:
        mkt_acc, mkt_brier, mkt_mae = np.nan, np.nan, np.nan

    report = f"""# v4.1 Full-Metrics Direct Margin Evaluation

## Setup
- **Training Seasons:** {config.TRAIN_YEARS} ({len(train_df)} games)
- **Holdout Test Season:** {config.TEST_YEARS} ({len(test_df)} games)
- **Algorithm:** Season-Blocked CV Ridge (`alpha={best_alpha}`, weight `{best_w:.2f}`) + Regularized GBT (weight `{1.0 - best_w:.2f}`)
- **Empirical Margin Residual STD:** `{margin_std:.2f}` points

## Mathematical Performance vs. Market Baseline (2026 Holdout)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | {base_mae:.2f} pts |
| **v4.1 Learned Ensemble** | **{su_acc * 100:.1f}%** | {win_brier:.4f} | **{model_mae:.2f} pts** |
| **Market Closing Spread (Reference)** | {mkt_acc * 100:.1f}% | {mkt_brier:.4f} | {mkt_mae:.2f} pts |
"""
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Spread v4.1 evaluation written: {report_path}")

if __name__ == "__main__":
    train_spread_models()
