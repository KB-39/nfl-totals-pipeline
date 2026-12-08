import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm, pearsonr
from sklearn.linear_model import Ridge, LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, accuracy_score, brier_score_loss
import config

def compute_oof_orthogonal_test(oof_preds, lines, actuals, seasons):
    gkf = GroupKFold(n_splits=len(np.unique(seasons)))
    oof_eb = np.zeros(len(oof_preds))
    for tr_idx, val_idx in gkf.split(oof_preds, actuals, groups=seasons):
        reg = LinearRegression().fit(lines[tr_idx].reshape(-1, 1), oof_preds[tr_idx])
        oof_eb[val_idx] = oof_preds[val_idx] - reg.predict(lines[val_idx].reshape(-1, 1))
    full_reg = LinearRegression().fit(lines.reshape(-1, 1), oof_preds)
    return oof_eb, full_reg

def eval_ortho_ats(eb, lines, actuals):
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

def train_spread_models():
    print("Training v4.2 Direct Margin Model + Orthogonal ATS Alpha Test...")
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
    margin_std = float(np.std(y_train - oof_margin, ddof=1))

    win_mask = y_train != 0
    win_cal = LogisticRegression(fit_intercept=False)
    win_cal.fit(oof_margin[win_mask].reshape(-1, 1), (y_train[win_mask] > 0).astype(int))

    # Orthogonal Residual Test on Training OOF (2022-2025)
    tr_mask = train_df['spread_line'].notnull().values
    tr_lines = train_df.loc[tr_mask, 'spread_line'].values
    tr_acts = y_train.values[tr_mask]
    tr_seasons = train_df.loc[tr_mask, 'season'].values
    oof_eb, sp_mkt_reg = compute_oof_orthogonal_test(oof_margin[tr_mask], tr_lines, tr_acts, tr_seasons)
    oof_r, oof_p, oof_h, oof_t, oof_sh, oof_st = eval_ortho_ats(oof_eb, tr_lines, tr_acts)

    valid_cal = tr_acts != tr_lines
    spread_cal = LogisticRegression(fit_intercept=False)
    spread_cal.fit(oof_eb[valid_cal].reshape(-1, 1), (tr_acts[valid_cal] > tr_lines[valid_cal]).astype(int))
    sp_coef = float(spread_cal.coef_[0][0])

    with open(os.path.join(config.MODEL_DIR, 'margin_model.pkl'), 'wb') as f: pickle.dump(margin_ens, f)
    with open(os.path.join(config.MODEL_DIR, 'win_prob_calibrator.pkl'), 'wb') as f: pickle.dump(win_cal, f)
    with open(os.path.join(config.MODEL_DIR, 'spread_calibrator.pkl'), 'wb') as f: pickle.dump(spread_cal, f)
    with open(os.path.join(config.MODEL_DIR, 'sp_mkt_reg.pkl'), 'wb') as f: pickle.dump(sp_mkt_reg, f)
    with open(os.path.join(config.MODEL_DIR, 'margin_std.pkl'), 'wb') as f: pickle.dump(margin_std, f)

    report_path = os.path.join(config.REPORTS_DIR, 'spread_model_evaluation.md')
    if len(test_df) == 0:
        with open(report_path, 'w') as f:
            f.write("# v4.2 Margin Evaluation\n\n*No completed holdout games available yet.*\n")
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
        mkt_actuals, mkt_lines = y_test[mkt_mask], test_df.loc[mkt_mask, 'spread_line']
        mkt_acc = accuracy_score((mkt_actuals > 0).astype(int), (mkt_lines > 0).astype(int))
        mkt_margin_std = float(np.std(mkt_actuals - mkt_lines, ddof=1))
        mkt_brier = brier_score_loss((mkt_actuals > 0).astype(int), norm.cdf(mkt_lines / mkt_margin_std))
        mkt_mae = mean_absolute_error(mkt_actuals, mkt_lines)
    else:
        mkt_acc, mkt_brier, mkt_mae = np.nan, np.nan, np.nan

    sp_te_mask = test_df['spread_line'].notnull().values
    te_lines = test_df.loc[sp_te_mask, 'spread_line'].values
    test_eb = test_margin[sp_te_mask] - sp_mkt_reg.predict(te_lines.reshape(-1, 1))
    te_r, te_p, te_h, te_t, te_sh, te_st = eval_ortho_ats(test_eb, te_lines, y_test.values[sp_te_mask])

    oof_pct = f"{(oof_h/oof_t)*100:.1f}%" if oof_t > 0 else "—"
    oof_spct = f"{(oof_sh/oof_st)*100:.1f}%" if oof_st > 0 else "—"
    te_pct = f"{(te_h/te_t)*100:.1f}%" if te_t > 0 else "—"
    te_spct = f"{(te_sh/te_st)*100:.1f}%" if te_st > 0 else "—"

    report = f"""# v4.2 Direct Margin & Orthogonal ATS Alpha Evaluation

## Raw Football Performance (2026 Holdout: {len(test_df)} games)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | {base_mae:.2f} pts |
| **v4.2 Learned Ensemble** (`alpha={best_alpha}`, `{best_w:.2f}` / `{1.0 - best_w:.2f}`) | **{su_acc * 100:.1f}%** | {win_brier:.4f} | **{model_mae:.2f} pts** |
| **Market Closing Spread (Reference)** | {mkt_acc * 100:.1f}% | {mkt_brier:.4f} | {mkt_mae:.2f} pts |

## 🔬 Orthogonal ATS Alpha Test (`e_B = Margin_Proj - E[Margin_Proj | Spread_Line]`)
*Eliminates underdog shrinkage bias cleanly and tests true ATS edge across 1,260+ games:*

| Sample | Pearson `r` | `p-value` | All Games ATS | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF ({oof_t} games)** | `{oof_r:+.4f}` | `{oof_p:.4f}` | **{oof_h}–{oof_t - oof_h}** ({oof_pct}) | **{oof_sh}–{oof_st - oof_sh}** ({oof_spct}) |
| **2026 Holdout ({te_t} games)** | `{te_r:+.4f}` | `{te_p:.4f}` | **{te_h}–{te_t - te_h}** ({te_pct}) | **{te_sh}–{te_st - te_sh}** ({te_spct}) |

- **ATS Calibrator Logit Slope:** `{sp_coef:+.4f}` ({'✅ Positive Signal' if sp_coef > 0 else '❌ Zero/Negative Closing-Line Alpha'})
"""
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Spread v4.2 orthogonal audit written: {report_path}")

if __name__ == "__main__":
    train_spread_models()
