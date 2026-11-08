import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm
import config

def generate_projections():
    print("Loading data and model...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    model_path = os.path.join(config.MODEL_DIR, 'ridge_model.pkl')
    
    try:
        schedules = pd.read_csv(sched_path)
        stats = pd.read_csv(stats_path)
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        print("Required files not found. Ensure Phase 1 and 2 are complete.")
        return

    # 1. Identify upcoming games (Games where the score is missing)
    upcoming_games = schedules[schedules['home_score'].isna()].copy()
    
    if len(upcoming_games) == 0:
        print("No unplayed games found. Defaulting to project the most recent week of games.")
        upcoming_games = schedules.tail(16).copy()
        
    print(f"Found {len(upcoming_games)} games to project.")

    # 2. Construct Current Power Ratings (Trailing Averages)
    feature_cols = [
        'off_epa_per_play', 'off_snaps', 
        'off_early_down_success_rate', 'def_epa_per_play'
    ]
    
    current_team_stats = []
    for team, team_data in stats.groupby('team'):
        team_data = team_data.sort_values(by='game_id')
        recent_games = team_data.tail(config.ROLLING_WINDOW)
        
        team_dict = {'team': team}
        for col in feature_cols:
            team_dict[f'rolling_{col}'] = recent_games[col].mean()
            
        current_team_stats.append(team_dict)
        
    current_df = pd.DataFrame(current_team_stats)
    
    # 3. Merge Current Stats to Upcoming Schedule
    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner')
    proj_data = proj_data.rename(columns={f"rolling_{c}": f"home_rolling_{c}" for c in feature_cols})
    proj_data = proj_data.drop(columns=['team'])
    
    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner')
    proj_data = proj_data.rename(columns={f"rolling_{c}": f"away_rolling_{c}" for c in feature_cols})
    proj_data = proj_data.drop(columns=['team'])
    
    model_features = [col for col in proj_data.columns if col.startswith('home_rolling_') or col.startswith('away_rolling_')]
    X_proj = proj_data[model_features]
    
    # 4. Generate the Fair Total Point Projection
    proj_data['projected_fair_total'] = model.predict(X_proj)
    
    # 5. Extract Probabilities using Empirical Standard Deviation
    EMPIRICAL_STD = 13.5
    
    # Evaluate against the Market Consensus line if present
    if 'total_line' in proj_data.columns:
        proj_data['market_diff'] = proj_data['projected_fair_total'] - proj_data['total_line']
        proj_data['prob_over_market'] = 1 - norm.cdf(proj_data['total_line'], loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)
        proj_data['prob_under_market'] = norm.cdf(proj_data['total_line'], loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)
    else:
        proj_data['total_line'] = np.nan
        proj_data['market_diff'] = np.nan
        proj_data['prob_over_market'] = np.nan
        proj_data['prob_under_market'] = np.nan

    # Also compute static thresholds for backwards compatibility
    thresholds = [41.5, 45.5, 49.5]
    for t in thresholds:
        proj_data[f'prob_over_{t}'] = 1 - norm.cdf(t, loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)
        proj_data[f'prob_under_{t}'] = norm.cdf(t, loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)

    # 6. Save final projections
    output_cols = [
        'game_id', 'season', 'week', 'away_team', 'home_team', 
        'total_line', 'projected_fair_total', 'market_diff',
        'prob_over_market', 'prob_under_market'
    ] + [col for col in proj_data.columns if 'prob_over_4' in col or 'prob_under_4' in col]
    
    final_projections = proj_data[output_cols].round(4)
    
    out_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    final_projections.to_csv(out_path, index=False)
    
    print(f"Success! Projections with Market Benchmarks saved: {out_path}")

if __name__ == "__main__":
    generate_projections()
