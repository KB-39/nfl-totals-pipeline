import pandas as pd
import numpy as np
import os
import pickle
import config
from features import compute_season_damped_ewm

def generate_spread_projections():
    print("Generating v2.0 Direct Margin Spreads & Calibrated Scores...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    totals_proj_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    
    margin_path = os.path.join(config.MODEL_DIR, 'margin_model.pkl')
    win_cal_path = os.path.join(config.MODEL_DIR, 'win_prob_calibrator.pkl')
    sp_cal_path = os.path.join(config.MODEL_DIR, 'spread_calibrator.pkl')
    base_path = os.path.join(config.MODEL_DIR, 'qb_baseline.pkl')

    if not os.path.exists(margin_path) or not os.path.exists(win_cal_path):
        import spread_model
        spread_model.train_spread_models()

    schedules = pd.read_csv(sched_path)
    stats = pd.read_csv(stats_path)
    with open(margin_path, 'rb') as f:
        margin_model = pickle.load(f)
    with open(win_cal_path, 'rb') as f:
        win_cal = pickle.load(f)
    with open(sp_cal_path, 'rb') as f:
        spread_cal = pickle.load(f)
    with open(base_path, 'rb') as f:
        backup_qb_baseline = pickle.load(f)

    upcoming_games = schedules[schedules['home_score'].isna()].copy()
    if len(upcoming_games) == 0:
        upcoming_games = schedules.tail(16).copy()

    if 'roof' in upcoming_games.columns:
        upcoming_games['is_dome'] = upcoming_games['roof'].fillna('').str.lower().isin(['dome', 'closed']).astype(int)
    else:
        upcoming_games['is_dome'] = 0

    if 'wind' in upcoming_games.columns:
        upcoming_games['wind'] = pd.to_numeric(upcoming_games['wind'], errors='coerce')
        upcoming_games.loc[upcoming_games['is_dome'] == 1, 'wind'] = 0.0
        upcoming_games['wind'] = upcoming_games['wind'].fillna(5.0)
    else:
        upcoming_games['wind'] = 0.0

    for col in ['home_rest', 'away_rest']:
        if col in upcoming_games.columns:
            upcoming_games[col] = pd.to_numeric(upcoming_games[col], errors='coerce').fillna(7.0).clip(3.0, 14.0)
        else:
            upcoming_games[col] = 7.0
    upcoming_games['rest_diff'] = upcoming_games['home_rest'] - upcoming_games['away_rest']

    completed_ids = set(schedules[schedules['home_score'].notnull()]['game_id'])
    game_info = schedules[['game_id', 'season', 'week']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='left')
    stats_comp = stats[stats['game_id'].isin(completed_ids)].sort_values(by=['season', 'week'])

    team_features = [
        'off_epa_per_play', 'off_snaps', 'off_early_down_success_rate',
        'off_explosive_rate', 'off_redzone_td_rate',
        'def_epa_per_play', 'def_explosive_rate', 'def_redzone_td_rate'
    ]
    train_stats = stats_comp[stats_comp['season'].isin(config.TRAIN_YEARS)]
    anchors = {c: float(train_stats[c].mean()) for c in team_features}
    target_season = int(upcoming_games['season'].max())

    current_team_stats = []
    for team, team_data in stats_comp.groupby('team'):
        td = team_data.sort_values(by=['season', 'week']).copy()
        dummy = pd.DataFrame([{'team': team, 'season': target_season, 'week': 99, **{c: np.nan for c in team_features}}])
        td_full = pd.concat([td, dummy], ignore_index=True)
        td_full = compute_season_damped_ewm(td_full, team_features, config.ROLLING_WINDOW, anchors, decay=0.35)
        last_row = td_full.iloc[-1]
        row_dict = {'team': team}
        for c in team_features:
            row_dict[f'rolling_{c}'] = last_row[f'rolling_{c}']
        current_team_stats.append(row_dict)
    current_df = pd.DataFrame(current_team_stats)

    # Normalized QB Lookup
    qb_stats = pd.read_csv(qb_path)
    qb_stats = pd.merge(qb_stats[qb_stats['game_id'].isin(completed_ids)], game_info, on='game_id', how='left').sort_values(by=['season', 'week'])
    if 'qb_key' not in qb_stats.columns:
        qb_stats['qb_key'] = qb_stats['starter_qb'].apply(config.normalize_qb)

    qb_career_snaps = qb_stats.groupby('qb_key')['starter_dropbacks'].sum().to_dict()
    qb_ewm_epa = {
        qk: qd.sort_values(by=['season', 'week'])['starter_epa'].ewm(span=10, min_periods=1).mean().iloc[-1]
        for qk, qd in qb_stats.groupby('qb_key')
    }

    current_df['starter_qb'] = current_df['team'].map(config.OFFICIAL_STARTERS).fillna('Unknown')
    qb_ratings, qb_labels = [], []
    for _, row in current_df.iterrows():
        disp_name = row['starter_qb']
        qkey = config.normalize_qb(disp_name)
        if qb_career_snaps.get(qkey, 0) < 30 or qkey not in qb_ewm_epa:
            qb_ratings.append(backup_qb_baseline)
            qb_labels.append(f"{disp_name} (DEBUT)")
        else:
            qb_ratings.append(qb_ewm_epa[qkey])
            qb_labels.append(disp_name)

    current_df['rolling_qb_epa'] = qb_ratings
    current_df['qb_display'] = qb_labels
    all_rolling_cols = [f'rolling_{c}' for c in team_features] + ['rolling_qb_epa']

    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"home_{col}" for col in all_rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'home_qb_display'})

    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"away_{col}" for col in all_rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'away_qb_display'})

    model_features = [f"home_{c}" for c in all_rolling_cols] + [f"away_{c}" for c in all_rolling_cols] + ['is_dome', 'wind', 'rest_diff']
    model_features = [c for c in model_features if c in proj_data.columns]

    # 1. Direct Margin Prediction
    proj_data['proj_margin'] = margin_model.predict(proj_data[model_features])

    # 2. Merge Fair Total for Unified Score Decomposition
    if os.path.exists(totals_proj_path):
        tot_df = pd.read_csv(totals_proj_path)[['game_id', 'projected_fair_total']]
        proj_data = pd.merge(proj_data, tot_df, on='game_id', how='left')
        proj_data['projected_fair_total'] = proj_data['projected_fair_total'].fillna(44.0)
    else:
        proj_data['projected_fair_total'] = 44.0

    proj_data['proj_home_score'] = (proj_data['projected_fair_total'] + proj_data['proj_margin']) / 2.0
    proj_data['proj_away_score'] = (proj_data['projected_fair_total'] - proj_data['proj_margin']) / 2.0

    # 3. Calibrated Win Probabilities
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
    print(f"Success! v2.0 Direct Margin spreads saved to {out_csv}")

if __name__ == "__main__":
    generate_spread_projections()
