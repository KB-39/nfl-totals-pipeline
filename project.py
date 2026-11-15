import nfl_data_py as nfl
import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm
import config

def get_automated_depth_chart_starters(year, fallback_starters):
    """Automatically pulls the live NFL depth charts to detect current QB1s."""
    print("Pulling live automated depth charts from NFL database...")
    starters = dict(fallback_starters)
    try:
        dc = nfl.import_depth_charts([year])
        team_col = [c for c in ['club_code', 'team'] if c in dc.columns][0]
        pos_col = [c for c in ['pos_name', 'pos_abb', 'position'] if c in dc.columns][0]
        rank_col = [c for c in ['pos_rank', 'depth_team', 'rank'] if c in dc.columns][0]
        name_col = [c for c in ['player_name', 'full_name', 'name'] if c in dc.columns][0]

        # Filter strictly for QB1
        qb_dc = dc[(dc[pos_col].astype(str).str.upper() == 'QB') & (dc[rank_col].astype(str) == '1')].copy()
        
        for _, row in qb_dc.iterrows():
            t = str(row[team_col]).strip()
            raw_name = str(row[name_col]).strip()
            
            # Format to standard first initial + last name (e.g. S.Sanders)
            parts = raw_name.split()
            if len(parts) >= 2:
                formatted_name = f"{parts[0][0]}.{parts[-1]}"
            else:
                formatted_name = raw_name
                
            starters[t] = formatted_name
            print(f" -> Live Depth Chart: {t} QB1 = {formatted_name}")
    except Exception as e:
        print(f"Depth chart live pull unavailable ({e}). Using last starter fallback.")
    return starters

def generate_projections():
    print("Loading data and models...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    model_path = os.path.join(config.MODEL_DIR, 'ridge_model.pkl')
    
    try:
        schedules = pd.read_csv(sched_path)
        stats = pd.read_csv(stats_path)
        qb_stats = pd.read_csv(qb_path)
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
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

    # Team Current Power Ratings (Trailing 8 games)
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

    # Historical QB Database
    qb_career_dropbacks = qb_stats.groupby('starter_qb')['starter_dropbacks'].sum().to_dict()
    qb_trailing_epa = {}
    for qb, qb_data in qb_stats.groupby('starter_qb'):
        recent_qb = qb_data.sort_values(by='game_id').tail(10)
        qb_trailing_epa[qb] = recent_qb['starter_epa'].mean()

    # Fallback Starters
    team_latest_starter = {}
    for team, group in qb_stats.groupby('team'):
        last_game = group.sort_values(by='game_id').iloc[-1]
        team_latest_starter[team] = last_game['starter_qb']

    # AUTOMATED LIVE DEPTH CHART LOOKUP
    current_year = max(config.DATA_YEARS)
    live_starters = get_automated_depth_chart_starters(current_year, team_latest_starter)

    ROOKIE_DEBUT_PENALTY = -0.15
    current_df['starter_qb'] = current_df['team'].map(live_starters)
    
    # Calculate QB EPA + Detect Debut
    qb_ratings = []
    qb_labels = []
    for _, row in current_df.iterrows():
        qb = row['starter_qb']
        career_snaps = qb_career_dropbacks.get(qb, 0)
        
        # If fewer than 30 career dropbacks -> Flag as DEBUT & Apply Penalty
        if career_snaps < 30:
            qb_ratings.append(ROOKIE_DEBUT_PENALTY)
            qb_labels.append(f"{qb} (DEBUT)")
            print(f" -> 🚨 NFL DEBUT DETECTED: {row['team']} starting {qb}. Penalty applied (-0.15 EPA).")
        else:
            epa_val = qb_trailing_epa.get(qb, ROOKIE_DEBUT_PENALTY)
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

    rolling_model_features = [
        col for col in proj_data.columns 
        if col.startswith('home_rolling_') or col.startswith('away_rolling_')
    ]
    model_features = rolling_model_features + ['is_dome', 'wind']
    X_proj = proj_data[model_features]

    # Predict Fair Total
    proj_data['projected_fair_total'] = model.predict(X_proj)

    # Probabilities
    EMPIRICAL_STD = 13.5
    if 'total_line' in proj_data.columns:
        proj_data['market_diff'] = proj_data['projected_fair_total'] - proj_data['total_line']
        proj_data['prob_over_market'] = 1 - norm.cdf(proj_data['total_line'], loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)
        proj_data['prob_under_market'] = norm.cdf(proj_data['total_line'], loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)
    else:
        proj_data['total_line'] = np.nan
        proj_data['market_diff'] = np.nan
        proj_data['prob_over_market'] = np.nan
        proj_data['prob_under_market'] = np.nan

    thresholds = [41.5, 45.5, 49.5]
    for t in thresholds:
        proj_data[f'prob_over_{t}'] = 1 - norm.cdf(t, loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)
        proj_data[f'prob_under_{t}'] = norm.cdf(t, loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)

    output_cols = [
        'game_id', 'season', 'week', 'away_team', 'home_team', 
        'away_qb_display', 'home_qb_display',
        'total_line', 'projected_fair_total', 'market_diff',
        'prob_over_market', 'prob_under_market'
    ] + [col for col in proj_data.columns if 'prob_over_4' in col or 'prob_under_4' in col]

    final_projections = proj_data[output_cols].round(4)
    out_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    final_projections.to_csv(out_path, index=False)
    print(f"Success! Automated QB & Debut-Adjusted totals saved: {out_path}")

if __name__ == "__main__":
    generate_projections()
