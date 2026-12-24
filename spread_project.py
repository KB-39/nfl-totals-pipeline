import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm
import config
from live_rosters import get_live_starters, get_live_unavailable_players
from weather_api import fetch_live_weather
from project import compute_live_missing_snaps
from espn_lines import fetch_espn_lines

def generate_spread_projections():
    print("Generating v5.0 Empirically Calibrated Spreads & Moneyline Projections...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    ratings_path = os.path.join(config.DATA_DIR, 'current_team_ratings.csv')
    qb_ratings_path = os.path.join(config.DATA_DIR, 'current_qb_ratings.csv')
    core_path = os.path.join(config.DATA_DIR, 'current_core_starters.csv')
    totals_proj_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    
    margin_path = os.path.join(config.MODEL_DIR, 'margin_model.pkl')
    win_cal_path = os.path.join(config.MODEL_DIR, 'win_prob_calibrator.pkl')
    sp_cal_path = os.path.join(config.MODEL_DIR, 'spread_calibrator.pkl')
    mstd_path = os.path.join(config.MODEL_DIR, 'margin_std.pkl')
    sp_reg_path = os.path.join(config.MODEL_DIR, 'sp_mkt_reg.pkl')
    base_path = os.path.join(config.MODEL_DIR, 'qb_baseline.pkl')
    wind_path = os.path.join(config.MODEL_DIR, 'wind_med.pkl')
    temp_path = os.path.join(config.MODEL_DIR, 'temp_med.pkl')

    if not os.path.exists(margin_path) or not os.path.exists(win_cal_path) or not os.path.exists(sp_cal_path):
        import spread_model
        spread_model.train_spread_models()

    schedules = pd.read_csv(sched_path)
    current_df = pd.read_csv(ratings_path)
    qb_ratings_df = pd.read_csv(qb_ratings_path)
    core_df = pd.read_csv(core_path) if os.path.exists(core_path) else pd.DataFrame()
    with open(margin_path, 'rb') as f: margin_model = pickle.load(f)
    with open(win_cal_path, 'rb') as f: win_cal = pickle.load(f)
    with open(sp_cal_path, 'rb') as f: spread_cal = pickle.load(f)
    with open(sp_reg_path, 'rb') as f: sp_mkt_reg = pickle.load(f)
    with open(mstd_path, 'rb') as f: margin_std = float(pickle.load(f))
    with open(base_path, 'rb') as f: backup_qb_baseline = float(pickle.load(f))
    with open(wind_path, 'rb') as f: train_wind_med = float(pickle.load(f))
    with open(temp_path, 'rb') as f: train_temp_med = float(pickle.load(f))

    empty_cols = [
        'game_id', 'season', 'week', 'away_team', 'home_team',
        'away_qb_display', 'home_qb_display', 'away_qb_snaps', 'home_qb_snaps',
        'away_missing_display', 'home_missing_display',
        'is_dome', 'wind', 'temp', 'precip',
        'projected_fair_total', 'proj_margin', 'proj_home_score', 'proj_away_score',
        'home_win_prob', 'away_win_prob', 'projected_winner', 'win_probability', 'win_edge',
        'spread_line', 'spread_diff', 'spread_cover_prob'
    ]

    upcoming_games = schedules[schedules['home_score'].isna()].copy()
    if len(upcoming_games) == 0:
        print("No unplayed games remaining. Saving empty spread projections CSV.")
        pd.DataFrame(columns=empty_cols).to_csv(os.path.join(config.DATA_DIR, 'latest_spread_projections.csv'), index=False)
        return

    espn_odds = fetch_espn_lines()
    if len(espn_odds) > 0 and 'espn_spread' in espn_odds.columns:
        upcoming_games = pd.merge(upcoming_games, espn_odds[['home_team', 'away_team', 'espn_spread']], on=['home_team', 'away_team'], how='left')
        upcoming_games['spread_line'] = upcoming_games['espn_spread'].fillna(upcoming_games['spread_line'])
        upcoming_games = upcoming_games.drop(columns=['espn_spread'])

    w_map = fetch_live_weather(upcoming_games, default_temp=train_temp_med, default_wind=train_wind_med)
    upcoming_games['is_dome'] = [int(w_map[g]['is_dome']) for g in upcoming_games['game_id']]
    upcoming_games['wind'] = [float(w_map[g]['wind']) for g in upcoming_games['game_id']]
    upcoming_games['temp'] = [float(w_map[g]['temp']) for g in upcoming_games['game_id']]
    upcoming_games['precip'] = [float(w_map[g]['precip']) for g in upcoming_games['game_id']]
    upcoming_games['div_game'] = pd.to_numeric(upcoming_games.get('div_game', 0), errors='coerce').fillna(0).astype(int)
    for col in ['home_rest', 'away_rest']:
        upcoming_games[col] = pd.to_numeric(upcoming_games.get(col, 7.0), errors='coerce').fillna(7.0).clip(3.0, 14.0)
    upcoming_games['rest_diff'] = upcoming_games['home_rest'] - upcoming_games['away_rest']

    live_starters = get_live_starters(schedules)
    unavail_set = get_live_unavailable_players()
    miss_off_map, miss_def_map, miss_labels = compute_live_missing_snaps(core_df, unavail_set)

    qb_epa_map = dict(zip(qb_ratings_df['qb_key'], qb_ratings_df['rolling_qb_epa']))
    qb_snaps_map = dict(zip(qb_ratings_df['qb_key'], qb_ratings_df['career_snaps']))

    current_df['starter_qb'] = current_df['team'].map(live_starters).fillna('Unknown')
    qb_ratings, qb_deltas, qb_labels, qb_snaps = [], [], [], []
    for _, row in current_df.iterrows():
        disp_name = row['starter_qb']
        qkey = config.normalize_qb(disp_name)
        snaps = int(qb_snaps_map.get(qkey, 0))
        epa = float(qb_epa_map.get(qkey, backup_qb_baseline))
        team_qb_base = float(row.get('rolling_team_qb_epa', epa))
        if pd.isna(team_qb_base): team_qb_base = epa
        qb_ratings.append(epa)
        qb_deltas.append(epa - team_qb_base)
        qb_snaps.append(snaps)
        qb_labels.append(f"{disp_name} (Low Snaps)" if snaps < 30 else disp_name)

    current_df['rolling_qb_epa'] = qb_ratings
    current_df['rolling_qb_delta'] = qb_deltas
    current_df['qb_display'] = qb_labels
    current_df['qb_snaps'] = qb_snaps
    current_df['missing_off_snaps'] = current_df['team'].map(miss_off_map).fillna(0.0)
    current_df['missing_def_snaps'] = current_df['team'].map(miss_def_map).fillna(0.0)
    current_df['missing_display'] = current_df['team'].map(miss_labels).fillna('')

    helper_cols = [c for c in ['rolling_off_snaps', 'rolling_team_qb_epa', 'rolling_adj_off_epa', 'rolling_adj_def_epa'] if c in current_df.columns]
    if helper_cols:
        current_df = current_df.drop(columns=helper_cols)

    team_feat_cols = [c for c in current_df.columns if c.startswith('rolling_') or c.startswith('missing_')]

    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"home_{col}" for col in team_feat_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'home_qb_display', 'qb_snaps': 'home_qb_snaps', 'missing_display': 'home_missing_display'})

    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"away_{col}" for col in team_feat_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'away_qb_display', 'qb_snaps': 'away_qb_snaps', 'missing_display': 'away_missing_display'})

    proj_data['wind_x_pass'] = proj_data['wind'] * (proj_data['home_rolling_off_pass_rate'] + proj_data['away_rolling_off_pass_rate'])

    model_features = list(margin_model.feature_names_in_)
    missing = set(model_features) - set(proj_data.columns)
    assert not missing, f"Missing model features in spread_project.py: {missing}"
    assert proj_data[model_features].isna().sum().sum() == 0, "NaN in inference features (spread_project.py)"
    for c in model_features:
        assert proj_data[c].dtype.kind in "fi", f"Non-numeric feature {c}: {proj_data[c].dtype}"

    proj_data['proj_margin'] = margin_model.predict(proj_data[model_features])

    assert os.path.exists(totals_proj_path), "CRITICAL: latest_projections.csv not found! Run project.py first."
    tot_df = pd.read_csv(totals_proj_path)
    assert len(tot_df) > 0, "CRITICAL: latest_projections.csv is empty!"
    proj_data = pd.merge(proj_data, tot_df[['game_id', 'projected_fair_total']], on='game_id', how='left')
    assert proj_data['projected_fair_total'].notna().all(), "CRITICAL: Missing projected_fair_total!"

    proj_data['proj_home_score'] = (proj_data['projected_fair_total'] + proj_data['proj_margin']) / 2.0
    proj_data['proj_away_score'] = (proj_data['projected_fair_total'] - proj_data['proj_margin']) / 2.0

    proj_data['home_win_prob'] = win_cal.predict_proba(proj_data['proj_margin'].values.reshape(-1, 1))[:, 1]
    proj_data['away_win_prob'] = 1.0 - proj_data['home_win_prob']
    proj_data['projected_winner'] = np.where(proj_data['proj_margin'] >= 0, proj_data['home_team'], proj_data['away_team'])
    proj_data['win_probability'] = np.where(proj_data['proj_margin'] >= 0, proj_data['home_win_prob'], proj_data['away_win_prob'])

    if 'spread_line' in proj_data.columns:
        proj_data['spread_line'] = pd.to_numeric(proj_data['spread_line'], errors='coerce')
        valid_sp = proj_data['spread_line'].notnull()
        proj_data['spread_diff'] = np.nan
        proj_data['spread_cover_prob'] = np.nan
        proj_data['win_edge'] = np.nan
        if valid_sp.any():
            sl_vals = proj_data.loc[valid_sp, 'spread_line'].values
            pm_vals = proj_data.loc[valid_sp, 'proj_margin'].values
            ortho_sp = pm_vals - sp_mkt_reg.predict(sl_vals.reshape(-1, 1))
            slope_c1 = max(float(sp_mkt_reg.coef_[0]), 0.60)
            equiv_diff = ortho_sp / slope_c1
            proj_data.loc[valid_sp, 'spread_diff'] = equiv_diff

            sp_slope = float(spread_cal.coef_[0][0])
            if sp_slope > 0.0:
                proj_data.loc[valid_sp, 'spread_cover_prob'] = spread_cal.predict_proba(np.abs(ortho_sp).reshape(-1, 1))[:, 1]
            else:
                proj_data.loc[valid_sp, 'spread_cover_prob'] = 0.50

            blended_home_win = norm.cdf(((pm_vals + sl_vals) / 2.0) / margin_std)
            mkt_home_win = norm.cdf(sl_vals / margin_std)
            blended_pick = np.where(pm_vals >= 0, blended_home_win, 1.0 - blended_home_win)
            mkt_pick = np.where(pm_vals >= 0, mkt_home_win, 1.0 - mkt_home_win)
            proj_data.loc[valid_sp, 'win_edge'] = blended_pick - mkt_pick
    else:
        proj_data['spread_line'] = np.nan
        proj_data['spread_diff'] = np.nan
        proj_data['spread_cover_prob'] = np.nan
        proj_data['win_edge'] = np.nan

    out_csv = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    proj_data.to_csv(out_csv, index=False)
    print(f"Success! v5.0 Calibrated spreads saved to {out_csv}")

if __name__ == "__main__":
    generate_spread_projections()
