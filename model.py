import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge, LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_squared_error
import config

def compute_oof_orthogonal_test(oof_preds, lines, actuals, seasons):
    """Computes strictly out-of-fold orthogonal residuals e_B = B - E[B | A] across seasons."""
    gkf = GroupKFold(n_splits=len(np.unique(seasons)))
    oof_eb = np.zeros(len(oof_preds))
    for tr_idx, val_idx in gkf.split(oof_preds, actuals, groups=seasons):
        reg = LinearRegression().fit(lines[tr_idx].reshape(-1, 1), oof_preds[tr_idx])
        oof_eb[val_idx] = oof_preds[val_idx] - reg.predict(lines[val_idx].reshape(-1, 1))
    full_reg = LinearRegression().fit(lines.reshape(-1, 1), oof_preds)
    return oof_eb, full_reg

def eval_ortho_performance(eb, lines, actuals):
    valid = actuals != lines
    if valid.sum() < 10:
        return 0.0, 1.0, 0, 0, 0, 0
    eb_v, act_v, line_v = eb[valid], actuals[valid], lines[valid]
    r_val, p_val = pearsonr(eb_v, act_v - line_v)
    hits_all = int(((eb_v > 0) == (act_v > line_v)).sum())
    tot_all = int(len(eb_v))
    strong = np.abs(eb_v) >= 1.5
    hits_str = int(((eb_v[strong] > 0) == (act_v[strong] > line_v[strong])).sum()) if strong.any() else 0
    tot_str = int(strong.sum())
    return float(r_val), float(p_val), hits_all, tot_all, hits_str, tot_str

def train_and_evaluate():
    print("Training v4.2 Totals Model + Orthogonal Market Alpha Test...")
    data_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    df = pd.read_csv(data_path)

    feature_cols = [
        col for col in df.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
        or col.startswith('home_missing_') or col.startswith('away_missing_')
    ] + ['is_dome', 'wind', 'temp', 'div_game', 'wind_x_pass', 'home_rest', 'away_rest']
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    df = df[df[config.TARGET_COL].notnull()].copy()
    train_df = df[df['season'].isin(config.TRAIN_YEARS)].copy()
    test_df = df[df['season'].isin(config.TEST_YEARS)].copy()
    
    X_train, y_train = train_df[feature_cols], train_df[config.TARGET_COL]
    groups = train_df['season'].values
    gkf = GroupKFold(n_splits=len(np.unique(groups)))

    alphas = [50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0]
    best_alpha, best_ridge_mse, best_oof_ridge = alphas[0], float('inf'), None
    for a in alphas:
        pipe = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=a))])
        oof = cross_val_predict(pipe, X_train, y_train, cv=gkf, groups=groups)
        mse = mean_squared_error(y_train, oof)
        if mse < best_ridge_mse:
            best_ridge_mse, best_alpha, best_oof_ridge = mse, a, oof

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
    total_std = float(np.std(y_train - oof_preds, ddof=1))

    # Orthogonal Residual Test on Training OOF (2022-2025)
    tr_mask = train_df['total_line'].notnull().values
    tr_lines = train_df.loc[tr_mask, 'total_line'].values
    tr_acts = y_train.values[tr_mask]
    tr_seasons = train_df.loc[tr_mask, 'season'].values
    oof_eb, tot_mkt_reg = compute_oof_orthogonal_test(oof_preds[tr_mask], tr_lines, tr_acts, tr_seasons)
    oof_r, oof_p, oof_h, oof_t, oof_sh, oof_st = eval_ortho_performance(oof_eb, tr_lines, tr_acts)

    # Fit Calibrator on Orthogonal Residuals
    valid_cal = tr_acts != tr_lines
    tot_prob_cal = LogisticRegression(fit_intercept=False)
    tot_prob_cal.fit(oof_eb[valid_cal].reshape(-1, 1), (tr_acts[valid_cal] > tr_lines[valid_cal]).astype(int))
    cal_coef = float(tot_prob_cal.coef_[0][0])

    with open(os.path.join(config.MODEL_DIR, 'ridge_model.pkl'), 'wb') as f: pickle.dump(ensemble, f)
    with open(os.path.join(config.MODEL_DIR, 'total_std.pkl'), 'wb') as f: pickle.dump(total_std, f)
    with open(os.path.join(config.MODEL_DIR, 'tot_mkt_reg.pkl'), 'wb') as f: pickle.dump(tot_mkt_reg, f)
    with open(os.path.join(config.MODEL_DIR, 'tot_prob_cal.pkl'), 'wb') as f: pickle.dump(tot_prob_cal, f)

    report_path = os.path.join(config.REPORTS_DIR, 'model_evaluation.md')
    if len(test_df) == 0:
        with open(report_path, 'w') as f:
            f.write("# v4.2 Totals Evaluation\n\n*No completed holdout games available yet.*\n")
        return

    X_test, y_test = test_df[feature_cols], test_df[config.TARGET_COL]
    test_ens = ensemble.predict(X_test)
    baseline_pred = np.full(len(y_test), y_train.mean())
    ens_rmse = np.sqrt(mean_squared_error(y_test, test_ens))
    base_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

    mkt_mask = test_df['total_line'].notnull().values
    mkt_rmse = np.sqrt(mean_squared_error(y_test.values[mkt_mask], test_df.loc[mkt_mask, 'total_line'].values)) if mkt_mask.any() else np.nan
    test_lines = test_df.loc[mkt_mask, 'total_line'].values
    test_eb = test_ens[mkt_mask] - tot_mkt_reg.predict(test_lines.reshape(-1, 1))
    te_r, te_p, te_h, te_t, te_sh, te_st = eval_ortho_performance(test_eb, test_lines, y_test.values[mkt_mask])

    oof_pct = f"{(oof_h/oof_t)*100:.1f}%" if oof_t > 0 else "—"
    oof_spct = f"{(oof_sh/oof_st)*100:.1f}%" if oof_st > 0 else "—"
    te_pct = f"{(te_h/te_t)*100:.1f}%" if te_t > 0 else "—"
    te_spct = f"{(te_sh/te_st)*100:.1f}%" if te_st > 0 else "—"

    report = f"""# v4.2 Totals Model & Orthogonal Alpha Evaluation

## Raw Football Accuracy (2026 Holdout: {len(test_df)} games)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | {base_rmse:.4f} |
| **v4.2 Learned Ensemble** (`alpha={best_alpha}`, Ridge `{best_w:.2f}` / GBT `{1.0 - best_w:.2f}`) | **{ens_rmse:.4f}** |
| **Market Closing Total (Reference)** | {mkt_rmse:.4f} |

## 🔬 Orthogonal Market Alpha Test (`e_B = Proj - E[Proj | Market_Line]`)
*Tests whether the model adds genuine predictive signal **on top of** NFL closing totals without shrinkage bias:*

| Sample | Pearson `r` | `p-value` | All Games O/U | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF ({oof_t} games)** | `{oof_r:+.4f}` | `{oof_p:.4f}` | **{oof_h}–{oof_t - oof_h}** ({oof_pct}) | **{oof_sh}–{oof_st - oof_sh}** ({oof_spct}) |
| **2026 Holdout ({te_t} games)** | `{te_r:+.4f}` | `{te_p:.4f}` | **{te_h}–{te_t - te_h}** ({te_pct}) | **{te_sh}–{te_st - te_sh}** ({te_spct}) |

- **Calibrator Logit Slope:** `{cal_coef:+.4f}` ({'✅ Positive Signal' if cal_coef > 0 else '❌ Zero/Negative Closing-Line Alpha'})
"""
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Totals v4.2 orthogonal audit written: {report_path}")

if __name__ == "__main__":
    train_and_evaluate()
