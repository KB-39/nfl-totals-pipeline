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
    
    # Fallback: If season is over or no future games exist, project the last 16 games for testing
    if len(upcoming_games) == 0:
        print("No unplayed games found. Defaulting to project the most recent week of games.")
        upcoming_games = schedules.tail(16).copy()
        
    print(f"Found {len(upcoming_games)} games to project.")

    # 2. Construct Current Power Ratings (Trailing Averages)
    # We take strictly the last ROLLING_WINDOW games for each team to form their CURRENT state.
    feature_cols = [
        'off_epa_per_play', 'off_snaps', 
        'off_early_down_success_rate', 'def_epa_per_play'
    ]
    
    current_team_stats = []
    for team, team_data in stats.groupby('team'):
        # Sort chronologically by game_id to be safe
        team_data = team_data.sort_values(by='game_id')
        recent_games = team_data.tail(config.ROLLING_WINDOW)
        
        team_dict = {'team': team}
        for col in feature_cols:
            team_dict[f'rolling_{col}'] = recent_games[col].mean()
            
        current_team_stats.append(team_dict)
        
    current_df = pd.DataFrame(current_team_stats)
    
    # 3. Merge Current Stats to Upcoming Schedule
    # Home Team
    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner')
    proj_data = proj_data.rename(columns={f"rolling_{c}": f"home_rolling_{c}" for c in feature_cols})
    proj_data = proj_data.drop(columns=['team'])
    
    # Away Team
    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner')
    proj_data = proj_data.rename(columns={f"rolling_{c}": f"away_rolling_{c}" for c in feature_cols})
    proj_data = proj_data.drop(columns=['team'])
    
    # Extract just the features needed for the model in the exact order
    model_features = [col for col in proj_data.columns if col.startswith('home_rolling_') or col.startswith('away_rolling_')]
    X_proj = proj_data[model_features]
    
    # 4. Generate the Fair Total Point Projection
    proj_data['projected_fair_total'] = model.predict(X_proj)
    
    # 5. Extract Threshold Probabilities using a Distribution (PMF approximation)
    # NFL Totals historically have a standard deviation of roughly 13.5 points
    EMPIRICAL_STD = 13.5
    
    thresholds = [41.5, 45.5, 49.5]
    
    for t in thresholds:
        # Calculate mathematical probability of going OVER the threshold
        # 1 - CDF (Cumulative Distribution Function)
        proj_data[f'prob_over_{t}'] = 1 - norm.cdf(t, loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)
        
        # Calculate mathematical probability of going UNDER the threshold
        # Exact CDF
        proj_data[f'prob_under_{t}'] = norm.cdf(t, loc=proj_data['projected_fair_total'], scale=EMPIRICAL_STD)

    # 6. Clean up output and save
    output_cols = [
        'game_id', 'season', 'week', 'away_team', 'home_team', 
        'projected_fair_total'
    ] + [col for col in proj_data.columns if 'prob_' in col]
    
    final_projections = proj_data[output_cols].round(4)
    
    out_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    final_projections.to_csv(out_path, index=False)
    
    print(f"Success! Projections and exact threshold probabilities generated: {out_path}")
    
    # Display a sneak peek of the top 3 games
    print("\n--- Sneak Peek: Top 3 Projections ---")
    sneak_peek = final_projections[['away_team', 'home_team', 'projected_fair_total']].head(3)
    print(sneak_peek.to_string(index=False))

if __name__ == "__main__":
    generate_projections()
