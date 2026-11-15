import nfl_data_py as nfl
import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm
import config

def get_automated_depth_chart_starters(year, fallback_starters):
    """Automatically pulls the live NFL depth charts to detect current QB1s."""
    starters = dict(fallback_starters)
    try:
        dc = nfl.import_depth_charts([year])
        team_col = [c for c in ['club_code', 'team'] if c in dc.columns][0]
        pos_col = [c for c in ['pos_name', 'pos_abb', 'position'] if c in dc.columns][0]
        rank_col = [c for c in ['pos_rank', 'depth_team', 'rank'] if c in dc.columns][0]
        name_col = [c for c in ['player_name', 'full_name', 'name'] if c in dc.columns][0]

        qb_dc = dc[(dc[pos_col].astype(str).str.upper() == 'QB') & (dc[rank_col].astype(str) == '1')].copy()
        
        for _, row in qb_dc.iterrows():
            t = str(row[team_col]).strip()
            raw_name = str(row[name_col]).strip()
            parts = raw_name.split()
            if len(parts) >= 2:
                formatted_name = f"{parts[0][0]}.{parts[-1]}"
            else:
                formatted_name = raw_name
            starters[t] = formatted_name
    except Exception:
        pass
    return starters

def generate_spread_projections():
    print("Generating Automated QB-Adjusted Scores and Spreads...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    home_model_path = os.path.join(config.MODEL_DIR, 'home_score_model.pkl')
    away_model_path = os.path.join(config.MODEL_DIR, 'away_score_model.pkl')

    try:
        schedules = pd.read_csv(sched_path)
        stats = pd.read_csv(stats_path)
        qb_stats = pd.read_csv(qb_path)
        with open(home_model_path, 'rb') as f:
            home_model = pickle.load(f)
        with open(away_model_path, 'rb') as f:
            away_model = pickle.load(f)
    except FileNotFoundError:
        print("Required files not found. Ensure previous steps are complete.")
        return

    upcoming_games = schedules[schedules['home_score'].isna()].copy()
    if len(upcoming_games) == 0:
        upcoming_games = schedules.tail(16).copy()

    # Stadium & Weather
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

    # Team Stats
    team_features = [
        'off_epa_per_play', 'off_snaps', 
        'off_early_down_success_rate',
        'off_explosive_rate', 'off_redzone_td_rate',
        'def_epa_per_play'
    ]
    
    current_team_stats = []
    for team, team_data in stats.groupby('team'):
        team_data = team_data.sort_values(by='game_id')
        recent_games = team_data.tail(config.ROLLING_WINDOW)
        team_dict = {'team': team}
        for col in team_features:
            team_dict[f'rolling_{col}'] = recent_games[col].mean()
        current_team_stats.append(team_dict)
    current_df = pd.DataFrame(current_team_stats)

    # QB Database
    qb_career_dropbacks = qb_stats.groupby('starter_qb')['starter_dropbacks'].sum().to_dict()
    qb_trailing_epa = {}
    for qb, qb_data in qb_stats.groupby('starter_qb'):
        recent_qb = qb_data.sort_values(by='game_id').tail(10)
        qb_trailing_epa[qb] = recent_qb['starter_epa'].mean()

    team_latest_starter = {}
    for team, group in qb_stats.groupby('team'):
        last_game = group.sort_values(by='game_id').iloc[-1]
        team_latest_starter[team] = last_game['starter_qb']

    # AUTOMATED LIVE DEPTH CHART LOOKUP
    current_year = max(config.DATA_YEARS)
    live_starters = get_automated_depth_chart_starters(current_year, team_latest_starter)

    ROOKIE_DEBUT_PENALTY = -0.15
    current_df['starter_qb'] = current_df['team'].map(live_starters)
    
    qb_ratings = []
    qb_labels = []
    for _, row in current_df.iterrows():
        qb = row['starter_qb']
        career_snaps = qb_career_dropbacks.get(qb, 0)
        
        if career_snaps < 30:
            qb_ratings.append(ROOKIE_DEBUT_PENALTY)
            qb_labels.append(f"{qb} (DEBUT)")
        else:
            epa_val = qb_trailing_epa.get(qb, ROOKIE_DEBUT_PENALTY)
            qb_ratings.append(epa_val)
            qb_labels.append(qb)

    current_df['rolling_qb_epa'] = qb_ratings
    current_df['qb_display'] = qb_labels

    all_rolling_cols = [f'rolling_{c}' for c in team_features] + ['rolling_qb_epa']

    # Merge
    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"home_{col}" for col in all_rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'home_qb_display'})

    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"away_{col}" for col in all_rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'away_qb_display'})

    rolling_model_features = [
        col for col in proj_data.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
    ]
    model_features = rolling_model_features + ['is_dome', 'wind']
    X_proj = proj_data[model_features]

    # Score & Spread Predictions
    proj_data['proj_home_score'] = home_model.predict(X_proj)
    proj_data['proj_away_score'] = away_model.predict(X_proj)
    proj_data['proj_margin'] = proj_data['proj_home_score'] - proj_data['proj_away_score']

    SPREAD_STD = 13.8
    proj_data['home_win_prob'] = norm.cdf(proj_data['proj_margin'], loc=0, scale=SPREAD_STD)
    proj_data['away_win_prob
