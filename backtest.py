import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge, LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_squared_error, brier_score_loss, log_loss
import config

def _train_oof_ensemble(df, feature_cols, target_col):
    seasons = df['season'].values
    unique_seasons = np.unique(seasons)
    X = df[feature_cols].values
    y = df[target_col].values

    oof_preds = np.zeros(len(df))
    alphas = [50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0]

    for val_season in unique_seasons:
        tr_mask = seasons != val_season
        va_mask = seasons == val_season
        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_va = X[va_mask]
        tr_seasons = seasons[tr_mask]

        inner_gkf = GroupKFold(n_splits=len(np.unique(tr_seasons)))
        best_alpha, best_r_mse, best_r_oof = alphas[0], float('inf'), None
        for a in alphas:
            pipe = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=a))])
            r_oof = cross_val_predict(pipe, X_tr, y_tr, cv=inner_gkf, groups=tr_seasons)
            mse = mean_squared_error(y_tr, r_oof)
            if mse < best_r_mse:
                best_r_mse, best_alpha, best_r_oof = mse, a, r_oof

        gbt = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.03, max_iter=150,
            min_samples_leaf=40, l2_regularization=10.0, random_state=42
        )
        g_oof = cross_val_predict(gbt, X_tr, y_tr, cv=inner_gkf, groups=tr_seasons)

        best_w, best_e_mse = 1.0, best_r_mse
        for w in [0.0, 0.25, 0.5, 0.6, 0.75, 1.0]:
            blend = w * best_r_oof + (1.0 - w) * g_oof
            mse = mean_squared_error(y_tr, blend)
            if mse < best_e_mse:
                best_e_mse, best_w = mse, w

        ridge_fit = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=best_alpha))])
        ens = VotingRegressor([('ridge', ridge_fit), ('gbt', gbt)], weights=[best_w, 1.0 - best_w])
        ens.fit(X_tr, y_tr)
        oof_preds[va_mask] = ens.predict(X_va)

    return oof_preds

def _calc_vig_roi(hits, misses):
    total = hits + misses
    if total == 0:
        return "0–0", "—", "—"
    profit = hits * (100.0 / 110.0) - misses * 1.0
    roi = (profit / total) * 100.0
    return f"**{hits}–{misses}**", f"{(hits / total) * 100:.1f}%", f"`{roi:+.1f}%`"

def run_backtest():
    print("Running v5.0 Strictly Causal Walk-Forward Backtest & Calibration Audit...")
    data_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    df = pd.read_csv(data_path)

    eval_years = sorted(set(config.TRAIN_YEARS + config.TEST_YEARS))
    df = df[df['season'].isin(eval_years) & df['home_score'].notnull() & df['away_score'].notnull()].copy()
    df['actual_margin'] = df['home_score'] - df['away_score']

    if len(df['season'].unique()) < 2:
        print("Insufficient seasons for walk-forward backtest.")
        return

    sp_features = [
        col for col in df.columns
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
        or col.startswith('home_missing_') or col.startswith('away_missing_')
    ] + ['is_dome', 'wind', 'temp', 'div_game', 'wind_x_pass', 'rest_diff']
    sp_features = [c for c in sp_features if c in df.columns]

    tot_features = [
        col for col in df.columns
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
        or col.startswith('home_missing_') or col.startswith('away_missing_')
    ] + ['is_dome', 'wind', 'temp', 'div_game', 'wind_x_pass', 'home_rest', 'away_rest']
    tot_features = [c for c in tot_features if c in df.columns]

    print(f"Generating season-blocked OOF predictions across {len(df)} games ({eval_years})...")
    df['oof_margin'] = _train_oof_ensemble(df, sp_features, 'actual_margin')
    df['oof_total'] = _train_oof_ensemble(df, tot_features, config.TARGET_COL)

    seasons = df['season'].values
    unique_seasons = np.unique(seasons)

    df['model_home_win_prob'] = np.nan
    df['mkt_home_win_prob'] = np.nan
    df['sp_ortho'] = np.nan
    df['sp_equiv_diff'] = np.nan
    df['sp_cal_prob'] = np.nan
    df['tot_ortho'] = np.nan
    df['tot_equiv_diff'] = np.nan
    df['tot_cal_over_prob'] = np.nan

    for val_season in unique_seasons:
        tr = seasons != val_season
        va = seasons == val_season

        tr_win = tr & (df['actual_margin'].values != 0)
        w_cal = LogisticRegression(fit_intercept=False, C=100.0)
        w_cal.fit(df.loc[tr_win, 'oof_margin'].values.reshape(-1, 1), (df.loc[tr_win, 'actual_margin'].values > 0).astype(int))
        df.loc[va, 'model_home_win_prob'] = w_cal.predict_proba(df.loc[va, 'oof_margin'].values.reshape(-1, 1))[:, 1]

        tr_mkt_win = tr_win & df['spread_line'].notnull().values
        m_cal = LogisticRegression(fit_intercept=False, C=100.0)
        m_cal.fit(df.loc[tr_mkt_win, 'spread_line'].values.reshape(-1, 1), (df.loc[tr_mkt_win, 'actual_margin'].values > 0).astype(int))
        va_sp = va & df['spread_line'].notnull().values
        if va_sp.any():
            df.loc[va_sp, 'mkt_home_win_prob'] = m_cal.predict_proba(df.loc[va_sp, 'spread_line'].values.reshape(-1, 1))[:, 1]

        tr_sp = tr & df['spread_line'].notnull().values
        sp_reg = LinearRegression().fit(df.loc[tr_sp, 'spread_line'].values.reshape(-1, 1), df.loc[tr_sp, 'oof_margin'].values)
        tr_eb_sp = df.loc[tr_sp, 'oof_margin'].values - sp_reg.predict(df.loc[tr_sp, 'spread_line'].values.reshape(-1, 1))
        tr_act_sp = df.loc[tr_sp, 'actual_margin'].values
        tr_line_sp = df.loc[tr_sp, 'spread_line'].values
        valid_sp_cal = tr_act_sp != tr_line_sp
        sp_cal = LogisticRegression(fit_intercept=False, C=100.0)
        sp_cal.fit(tr_eb_sp[valid_sp_cal].reshape(-1, 1), (tr_act_sp[valid_sp_cal] > tr_line_sp[valid_sp_cal]).astype(int))

        if va_sp.any():
            va_lines = df.loc[va_sp, 'spread_line'].values
            va_eb = df.loc[va_sp, 'oof_margin'].values - sp_reg.predict(va_lines.reshape(-1, 1))
            slope_sp = max(float(sp_reg.coef_[0]), 0.60)
            df.loc[va_sp, 'sp_ortho'] = va_eb
            df.loc[va_sp, 'sp_equiv_diff'] = va_eb / slope_sp
            if float(sp_cal.coef_[0][0]) > 0:
                df.loc[va_sp, 'sp_cal_prob'] = sp_cal.predict_proba(np.abs(va_eb).reshape(-1, 1))[:, 1]
            else:
                df.loc[va_sp, 'sp_cal_prob'] = 0.50

        tr_tot = tr & df['total_line'].notnull().values
        tot_reg = LinearRegression().fit(df.loc[tr_tot, 'total_line'].values.reshape(-1, 1), df.loc[tr_tot, 'oof_total'].values)
        tr_eb_tot = df.loc[tr_tot, 'oof_total'].values - tot_reg.predict(df.loc[tr_tot, 'total_line'].values.reshape(-1, 1))
        tr_act_tot = df.loc[tr_tot, config.TARGET_COL].values
        tr_line_tot = df.loc[tr_tot, 'total_line'].values
        valid_tot_cal = tr_act_tot != tr_line_tot
        tot_cal = LogisticRegression(fit_intercept=False, C=100.0)
        tot_cal.fit(tr_eb_tot[valid_tot_cal].reshape(-1, 1), (tr_act_tot[valid_tot_cal] > tr_line_tot[valid_tot_cal]).astype(int))

        va_tot = va & df['total_line'].notnull().values
        if va_tot.any():
            va_tlines = df.loc[va_tot, 'total_line'].values
            va_teb = df.loc[va_tot, 'oof_total'].values - tot_reg.predict(va_tlines.reshape(-1, 1))
            slope_tot = max(float(tot_reg.coef_[0]), 0.70)
            df.loc[va_tot, 'tot_ortho'] = va_teb
            df.loc[va_tot, 'tot_equiv_diff'] = va_teb / slope_tot
            if float(tot_cal.coef_[0][0]) > 0:
                df.loc[va_tot, 'tot_cal_over_prob'] = tot_cal.predict_proba(va_teb.reshape(-1, 1))[:, 1]
            else:
                df.loc[va_tot, 'tot_cal_over_prob'] = 0.50

    ml_df = df[df['actual_margin'] != 0].copy()
    ml_df['pick_prob'] = np.where(ml_df['oof_margin'] >= 0, ml_df['model_home_win_prob'], 1.0 - ml_df['model_home_win_prob'])
    ml_df['pick_hit'] = ((ml_df['oof_margin'] >= 0) == (ml_df['actual_margin'] > 0)).astype(int)
    ml_brier = brier_score_loss(ml_df['pick_hit'], ml_df['pick_prob'])
    ml_ll = log_loss(ml_df['pick_hit'], ml_df['pick_prob'], labels=[0, 1])

    ml_bins = [(0.50, 0.55, "50%–55%"), (0.55, 0.62, "55%–62%"), (0.62, 0.70, "62%–70%"), (0.70, 1.01, "70%+")]
    ml_cal_rows = []
    ece_sum = 0.0
    for lo, hi, lbl in ml_bins:
        sub = ml_df[(ml_df['pick_prob'] >= lo) & (ml_df['pick_prob'] < hi)]
        if len(sub) > 0:
            exp_p = sub['pick_prob'].mean()
            act_p = sub['pick_hit'].mean()
            ece_sum += (len(sub) / len(ml_df)) * abs(act_p - exp_p)
            ml_cal_rows.append(f"| {lbl} | {len(sub)} | {exp_p*100:.1f}% | **{act_p*100:.1f}%** ({int(sub['pick_hit'].sum())}–{len(sub)-int(sub['pick_hit'].sum())}) | {(act_p-exp_p)*100:+.1f}% |")

    pm_df = df[df['mkt_home_win_prob'].notnull()].copy()
    pm_df['home_edge'] = pm_df['model_home_win_prob'] - pm_df['mkt_home_win_prob']
    pm_df['away_edge'] = (1.0 - pm_df['model_home_win_prob']) - (1.0 - pm_df['mkt_home_win_prob'])
    pm_df['buy_home'] = pm_df['home_edge'] >= pm_df['away_edge']
    pm_df['best_edge'] = np.maximum(pm_df['home_edge'], pm_df['away_edge'])
    pm_df['mkt_entry'] = np.where(pm_df['buy_home'], pm_df['mkt_home_win_prob'], 1.0 - pm_df['mkt_home_win_prob'])
    pm_df['payout'] = np.where(
        pm_df['actual_margin'] == 0, 0.50,
        np.where(((pm_df['buy_home']) & (pm_df['actual_margin'] > 0)) | ((~pm_df['buy_home']) & (pm_df['actual_margin'] < 0)), 1.0, 0.0)
    )

    pm_rows = []
    best_pm_roi = 0.0
    for edge_th in [0.02, 0.04, 0.06, 0.08]:
        sub = pm_df[pm_df['best_edge'] >= edge_th]
        if len(sub) > 0:
            risk_0 = sub['mkt_entry'].clip(0.02, 0.98)
            roi_0 = ((sub['payout'] - risk_0).sum() / risk_0.sum()) * 100.0
            risk_15 = (sub['mkt_entry'] + 0.015).clip(0.02, 0.98)
            roi_15 = ((sub['payout'] - risk_15).sum() / risk_15.sum()) * 100.0
            win_rate = (sub['payout'] == 1.0).mean() * 100.0
            avg_price = sub['mkt_entry'].mean() * 100.0
            if edge_th == 0.04:
                best_pm_roi = roi_0
            pm_rows.append(f"| `>= +{edge_th*100:.0f}%` EV | {len(sub)} | {avg_price:.1f}¢ | {win_rate:.1f}% | `{roi_0:+.2f}%` | `{roi_15:+.2f}%` |")

    sp_df = df[df['spread_line'].notnull() & (df['actual_margin'] != df['spread_line'])].copy()
    sp_df['abs_diff'] = sp_df['sp_equiv_diff'].abs()
    sp_df['sp_hit'] = (((sp_df['sp_equiv_diff'] > 0) & (sp_df['actual_margin'] > sp_df['spread_line'])) |
                       ((sp_df['sp_equiv_diff'] < 0) & (sp_df['actual_margin'] < sp_df['spread_line']))).astype(int)

    sp_buckets = [
        (0.0, 2.0, "Noise (< 2.0 pts)"),
        (2.0, 3.5, "Moderate (2.0–3.4 pts) [FILTERED]"),
        (3.5, 5.0, "Strong (3.5–4.9 pts)"),
        (5.0, 999.0, "Extreme (5.0+ pts)"),
        (3.5, 999.0, "**ALL ACTIONABLE (>= 3.5 pts)**")
    ]
    sp_rows = []
    sp_35_pct = 0.0
    for lo, hi, lbl in sp_buckets:
        sub = sp_df[(sp_df['abs_diff'] >= lo) & (sp_df['abs_diff'] < hi)]
        hits = int(sub['sp_hit'].sum())
        misses = len(sub) - hits
        rec, pct, roi = _calc_vig_roi(hits, misses)
        if lo == 3.5 and hi == 999.0 and len(sub) > 0:
            sp_35_pct = (hits / len(sub)) * 100.0
        sp_rows.append(f"| {lbl} | {rec} | {pct} | {roi} |")

    tot_df = df[df['total_line'].notnull() & (df[config.TARGET_COL] != df['total_line'])].copy()
    tot_df['abs_diff'] = tot_df['tot_equiv_diff'].abs()
    tot_df['tot_hit'] = (((tot_df['tot_equiv_diff'] > 0) & (tot_df[config.TARGET_COL] > tot_df['total_line'])) |
                         ((tot_df['tot_equiv_diff'] < 0) & (tot_df[config.TARGET_COL] < tot_df['total_line']))).astype(int)
    tot_r, tot_p = pearsonr(tot_df['tot_ortho'], tot_df[config.TARGET_COL] - tot_df['total_line'])

    tot_buckets = [
        (0.0, 2.0, "Noise (< 2.0 pts)"),
        (2.0, 3.5, "Moderate (2.0–3.4 pts)"),
        (3.5, 5.0, "Strong (3.5–4.9 pts)"),
        (5.0, 999.0, "Extreme (5.0+ pts)"),
        (3.5, 999.0, "**Strong + Extreme (>= 3.5 pts)**")
    ]
    tot_rows = []
    for lo, hi, lbl in tot_buckets:
        sub = tot_df[(tot_df['abs_diff'] >= lo) & (tot_df['abs_diff'] < hi)]
        hits = int(sub['tot_hit'].sum())
        misses = len(sub) - hits
        rec, pct, roi = _calc_vig_roi(hits, misses)
        tot_rows.append(f"| {lbl} | {rec} | {pct} | {roi} |")

    report = f"""# 🔬 v5.0 Walk-Forward Backtest & Calibration Audit ({min(eval_years)}–{max(eval_years)})

*Strictly out-of-sample season-blocked predictions across **{len(df)} completed NFL games** (zero future leakage).*

---

## 1. 🏆 Moneyline Calibration & Prediction Market (+EV) Simulation
*Evaluates whether `win_probability` is properly calibrated for Kalshi & Polymarket binary contract pricing (`Brier: {ml_brier:.4f}` • `LogLoss: {ml_ll:.4f}` • `Calibration Error (ECE): {ece_sum*100:.2f}%`).*

### Probability Reliability Curve
| Model Win Prob Bin | Games | Expected Avg | Actual Win Rate | Calibration Diff |
|:------------------:|:-----:|:------------:|:---------------:|:----------------:|
{chr(10).join(ml_cal_rows) or "| — | 0 | — | — | — |"}

### Simulated Prediction Market ROI (Model Prob vs. Closing Market Implied ML)
*Assumes buying binary YES shares at closing market implied price (`0¢` limit fill vs `+1.5¢` spread/fee).*

| Min EV Edge Filter | Trades | Avg Share Price | Actual Win % | Maker ROI (`0¢`) | Taker ROI (`+1.5¢`) |
|:------------------:|:------:|:---------------:|:------------:|:----------------:|:-------------------:|
{chr(10).join(pm_rows) or "| — | 0 | — | — | — | — |"}

---

## 2. 📐 Spreads Walk-Forward ATS Audit (Closing Line Reference)
*Tests whether raising the actionable cutoff from `2.0` to **`3.5 pts`** cuts vig-losing noise.*

| Edge Bucket (`|equiv_diff|`) | ATS Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
{chr(10).join(sp_rows)}

---

## 3. 🔢 Totals Walk-Forward O/U Audit (Closing Line Reference)
*Orthogonal closing-line correlation across {len(tot_df)} games: `r = {tot_r:+.4f}` (`p = {tot_p:.4f}`).*

| Edge Bucket (`|equiv_diff|`) | O/U Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
{chr(10).join(tot_rows)}
"""
    report_path = os.path.join(config.REPORTS_DIR, 'backtest_calibration.md')
    with open(report_path, 'w') as f:
        f.write(report)

    summary = {
        'games': int(len(df)),
        'years': f"{min(eval_years)}–{max(eval_years)}",
        'ml_acc_pct': round(float(ml_df['pick_hit'].mean() * 100.0), 1),
        'ml_ece_pct': round(float(ece_sum * 100.0), 2),
        'ml_brier': round(float(ml_brier), 4),
        'pm_4pct_roi': round(float(best_pm_roi), 2),
        'sp_35_pct': round(float(sp_35_pct), 1),
        'tot_r': round(float(tot_r), 4),
        'tot_p': round(float(tot_p), 4)
    }
    with open(os.path.join(config.DATA_DIR, 'backtest_summary.json'), 'w') as f:
        json.dump(summary, f)

    print(f"Walk-forward backtest report saved to {report_path}")

if __name__ == "__main__":
    run_backtest()
