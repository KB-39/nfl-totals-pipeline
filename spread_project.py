import pandas as pd
import numpy as np
import os
import pickle
import config
from live_rosters import get_live_starters
from weather_api import fetch_live_weather

def generate_spread_projections():
    print("Generating v4.0 Direct Margin Spreads & Scores (Live Weather + Pass/Rush + QB Delta)...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    ratings_path = os.path.join(config.DATA_DIR, 'current_team_ratings.csv')
    qb_ratings_path = os.path.join(config.DATA_DIR, 'current_qb_ratings.csv')
    totals_proj_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    
    margin_path = os.path.join(config.MODEL_DIR, 'margin_model.pkl')
    win_cal_path = os.path.join(config.MODEL_DIR, 'win_prob_calibrator.pkl')
    sp_cal_path = os.path.join(config.MODEL_DIR, 'spread_calibrator.pkl')
    base_path = os.path.join(config.MODEL_DIR, 'qb_baseline.pkl')
    wind_path = os.path.join(config.MODEL_DIR, 'wind_med.pkl')
    temp_path = os.path.join(config.MODEL_DIR, 'temp_med.pkl')

    if not os.path.exists(margin_path) or not os.path.exists(win_cal_path):
        import spread_model
        spread_model.train_spread_models()

    schedules = pd.read_csv(sched_path)
    current_df = pd.read_csv(ratings_path)
    qb_ratings_df = pd.read_csv(qb_ratings_path)
    with open(margin_path, 'rb') as f: margin_model = pickle.load(f)
    with open(win_cal_path, 'rb') as f: win_cal = pickle.load(f)
    with open(sp_cal_path, 'rb') as f: spread_cal = pickle.load(f)
    with open(base_path, 'rb') as f: backup_qb_baseline = float(pickle.load(f))
    with open(wind_path, 'rb') as f: train_wind_med = float(pickle.load(f))
    with open(temp_path, 'rb') as f: train_temp_med = float(pickle.load(f))

    empty_cols = [
        'game_id', 'season', 'week', 'away_team', 'home_team',
        'away_qb_display', 'home_qb_display', 'away_qb_snaps', 'home_qb_snaps',
        'is_dome', 'wind', 'temp', 'precip',
        'projected_fair_total', 'proj_margin', 'proj_home_score', 'proj_away_score',
        'home_win_prob', 'away_win_prob', 'projected_winner', 'win_probability',
        'spread_line', 'spread_diff', 'spread_cover_prob'
    ]

    upcoming_games = schedules[schedules['home_score'].isna()].copy()
    if len(upcoming_games) == 0:
        print("No unplayed games remaining. Saving empty spread projections CSV.")
        pd.DataFrame(columns=empty_cols).to_csv(os.path.join(config.DATA_DIR, 'latest_spread_projections.csv'), index=False)
        return

    # 1. Fetch Live Kickoff Weather Forecasts via Open-Meteo
    w_map = fetch_live_weather(upcoming_games, default_temp=train_temp_med, default_wind=train_wind_med)
    upcoming_games['is_dome'] = [int(w_map[g]['is_dome']) for g in upcoming_games['game_id']]
    upcoming_games['wind'] = [float(w_map[g]['wind']) for g in upcoming_games['game_id']]
    upcoming_games['temp'] = [float(w_map[g]['temp']) for g in upcoming_games['game_id']]
    upcoming_games['precip'] = [float(w_map[g]['precip']) for g in upcoming_games['game_id']]

    if 'div_game' in upcoming_games.columns:
        upcoming_games['div_game'] = pd.to_numeric(upcoming_games['div_game'], errors='coerce').fillna(0).astype(int)
    else:
        upcoming_games['div_game'] = 0

    for col in ['home_rest', 'away_rest']:
        if col in upcoming_games.columns:
            upcoming_games[col] = pd.to_numeric(upcoming_games[col], errors='coerce').fillna(7.0).clip(3.0, 14.0)
        else:
            upcoming_games[col] = 7.0
    upcoming_games['rest_diff'] = upcoming_games['home_rest'] - upcoming_games['away_rest']

    # 2. Live 3-Layer Consensus QB Lookup + QB Delta Calculation
    live_starters = get_live_starters(schedules)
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

    helper_cols = [c for c in ['rolling_team_qb_epa', 'rolling_adj_off_epa', 'rolling_adj_def_epa'] if c in current_df.columns]
    if helper_cols:
        current_df = current_df.drop(columns=helper_cols)

    rolling_cols = [c for c in current_df.columns if c.startswith('rolling_')]

    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"home_{col}" for col in rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'home_qb_display', 'qb_snaps': 'home_qb_snaps'})

    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"away_{col}" for col in rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'away_qb_display', 'qb_snaps': 'away_qb_snaps'})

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
        proj_data['spread_diff'] = proj_data['proj_margin'] - proj_data['spread_line']
        valid_sp = proj_data['spread_line'].notnull()
        proj_data['spread_cover_prob'] = np.nan
        if valid_sp.any():
            diffs = proj_data.loc[valid_sp, 'spread_diff'].values.reshape(-1, 1)
            p_home_cov = spread_cal.predict_proba(diffs)[:, 1]
            proj_data.loc[valid_sp, 'spread_cover_prob'] = np.where(diffs.ravel() >= 0, p_home_cov, 1.0 - p_home_cov)
    else:
        proj_data['spread_line'] = np.nan
        proj_data['spread_diff'] = np.nan
        proj_data['spread_cover_prob'] = np.nan

    out_csv = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    proj_data.to_csv(out_csv, index=False)
    print(f"Success! v4.0 spreads saved to {out_csv}")

if __name__ == "__main__":
    generate_spread_projections()
