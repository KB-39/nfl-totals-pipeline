import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm
import config

def generate_spread_projections():
    print("Generating Syndicate-Grade (EWMA + Symmetrical Defense + QB) Spreads...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    home_model_path = os.path.join(config.MODEL_DIR, 'home_score_model.pkl')
    away_model_path = os.path.join(config.MODEL_DIR, 'away_score_model.pkl')

    if not os.path.exists(home_model_path) or not os.path.exists(away_model_path):
        print("Spread models not found. Training on the fly...")
        import spread_model
        spread_model.train_spread_models()

    schedules = pd.read_csv(sched_path)
    stats = pd.read_csv(stats_path)
    with open(home_model_path, 'rb') as f:
        home_model = pickle.load(f)
    with open(away_model_path, 'rb') as f:
        away_model = pickle.load(f)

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

    # Chronological merge for EWMA ordering
    game_info = schedules[['game_id', 'season', 'week']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='left').sort_values(by=['season', 'week'])

    team_features = [
        'off_epa_per_play', 'off_snaps', 'off_early_down_success_rate',
        'off_explosive_rate', 'off_redzone_td_rate',
        'def_epa_per_play', 'def_explosive_rate', 'def_redzone_td_rate'
    ]
    
    current_team_stats = []
    for team, team_data in stats.groupby('team'):
        team_data = team_data.sort_values(by=['season', 'week'])
        team_dict = {'team': team}
        for col in team_features:
            team_dict[f'rolling_{col}'] = team_data[col].ewm(
                span=config.ROLLING_WINDOW, min_periods=1
            ).mean().iloc[-1]
        current_team_stats.append(team_dict)
    current_df = pd.DataFrame(current_team_stats)

    # 1. Map Official 32-Team Starting QBs
    current_df['starter_qb'] = current_df['team'].map(config.OFFICIAL_STARTERS).fillna('Backup')

    # 2. Historical QB Recency-Weighted EPA
    qb_trailing_epa = {}
    qb_career_dropbacks = {}
    if os.path.exists(qb_path):
        try:
            qb_stats = pd.read_csv(qb_path)
            qb_stats = pd.merge(qb_stats, game_info, on='game_id', how='left').sort_values(by=['season', 'week'])
            qb_career_dropbacks = qb_stats.groupby('starter_qb')['starter_dropbacks'].sum().to_dict()
            for qb, qb_data in qb_stats.groupby('starter_qb'):
                qb_data = qb_data.sort_values(by=['season', 'week'])
                qb_trailing_epa[qb] = qb_data['starter_epa'].ewm(span=10, min_periods=1).mean().iloc[-1]
        except Exception:
            pass

    ROOKIE_DEBUT_PENALTY = -0.15
    qb_ratings = []
    qb_labels = []

    for _, row in current_df.iterrows():
        qb = row['starter_qb']
        career_snaps = qb_career_dropbacks.get(qb, 0)
        
        if career_snaps < 30 and qb in ['F.Mendoza', 'C.Beck', 'K.McCord', 'T.Shough', 'C.Ward']:
            qb_ratings.append(ROOKIE_DEBUT_PENALTY)
            qb_labels.append(f"{qb} (DEBUT)")
        else:
            epa_val = qb_trailing_epa.get(qb, 0.05)
            qb_ratings.append(epa_val)
            qb_labels.append(qb)

    current_df['rolling_qb_epa'] = qb_ratings
    current_df['qb_display'] = qb_labels

    all_rolling_cols = [f'rolling_{c}' for c in team_features] + ['rolling_qb_epa']

    # Merge Home & Away
    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"home_{col}" for col in all_rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'home_qb_display'})

    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"away_{col}" for col in all_rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'away_qb_display'})

    # Match exact feature order expected by model
    model_features = [f"home_{c}" for c in all_rolling_cols] + [f"away_{c}" for c in all_rolling_cols] + ['is_dome', 'wind']
    X_proj = proj_data[model_features]

    # Predict
    proj_data['proj_home_score'] = home_model.predict(X_proj)
    proj_data['proj_away_score'] = away_model.predict(X_proj)
    proj_data['proj_margin'] = proj_data['proj_home_score'] - proj_data['proj_away_score']

    SPREAD_STD = 13.8
    proj_data['home_win_prob'] = norm.cdf(proj_data['proj_margin'], loc=0, scale=SPREAD_STD)
    proj_data['away_win_prob'] = 1 - proj_data['home_win_prob']

    proj_data['projected_winner'] = np.where(
        proj_data['proj_margin'] >= 0, 
        proj_data['home_team'], 
        proj_data['away_team']
    )
    proj_data['win_probability'] = np.where(
        proj_data['proj_margin'] >= 0, 
        proj_data['home_win_prob'], 
        proj_data['away_win_prob']
    )

    if 'spread_line' in proj_data.columns:
        proj_data['spread_line'] = pd.to_numeric(proj_data['spread_line'], errors='coerce')
        proj_data['spread_diff'] = proj_data['proj_margin'] - proj_data['spread_line']
    else:
        proj_data['spread_line'] = np.nan
        proj_data['spread_diff'] = np.nan

    out_csv = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    proj_data.to_csv(out_csv, index=False)
    print(f"Success! Syndicate-grade spread projections saved to {out_csv}")

if __name__ == "__main__":
    generate_spread_projections()
