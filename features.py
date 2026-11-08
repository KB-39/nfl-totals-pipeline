import pandas as pd
import os
import config

def build_features():
    print("Loading raw data...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    
    try:
        schedules = pd.read_csv(sched_path)
        stats = pd.read_csv(stats_path)
    except FileNotFoundError:
        print("Data files not found. Ensure dataset.py has been run first.")
        return
        
    # Merge season and week into stats so we can sort chronologically
    game_info = schedules[['game_id', 'season', 'week']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='left')
    
    # Sort chronologically: strictly by season, then week
    stats = stats.sort_values(by=['season', 'week'])
    
    # Define the core metrics we want to average out
    feature_cols = [
        'off_epa_per_play', 
        'off_snaps', 
        'off_early_down_success_rate', 
        'def_epa_per_play'
    ]
    
    print(f"Calculating strictly trailing {config.ROLLING_WINDOW}-game averages (Zero Look-Ahead Bias)...")
    
    # Calculate shifted rolling averages per team
    rolling_stats = []
    for team, team_data in stats.groupby('team'):
        team_data = team_data.copy()
        
        for col in feature_cols:
            # min_periods=1 allows the model to use whatever history exists early in the first season
            # shift(1) is the strict math enforcing NO look-ahead bias
            team_data[f'rolling_{col}'] = team_data[col].rolling(
                window=config.ROLLING_WINDOW, 
                min_periods=1 
            ).mean().shift(1)
            
        rolling_stats.append(team_data)
        
    all_rolling_stats = pd.concat(rolling_stats)
    
    # Isolate the newly created features
    rolling_cols = [f'rolling_{c}' for c in feature_cols]
    final_team_stats = all_rolling_stats[['game_id', 'team'] + rolling_cols].copy()
    
    print("Mapping trailing features to Home and Away teams...")
    
    # 1. Merge Features for the Home Team
    model_data = pd.merge(
        schedules, 
        final_team_stats, 
        left_on=['game_id', 'home_team'], 
        right_on=['game_id', 'team'], 
        how='inner'
    )
    model_data = model_data.drop(columns=['team'])
    
    home_rename = {col: f"home_{col}" for col in rolling_cols}
    model_data = model_data.rename(columns=home_rename)
    
    # 2. Merge Features for the Away Team
    model_data = pd.merge(
        model_data, 
        final_team_stats, 
        left_on=['game_id', 'away_team'], 
        right_on=['game_id', 'team'], 
        how='inner'
    )
    model_data = model_data.drop(columns=['team'])
    
    away_rename = {col: f"away_{col}" for col in rolling_cols}
    model_data = model_data.rename(columns=away_rename)
    
    # 3. Clean up missing data
    # The first game for every team will be NaN because of the shift(1). We must drop these.
    initial_len = len(model_data)
    model_data = model_data.dropna()
    final_len = len(model_data)
    
    print(f"Dropped {initial_len - final_len} games due to zero prior history (Week 1 of first season).")
    
    # 4. Save Final Modeling Dataset
    out_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    model_data.to_csv(out_path, index=False)
    
    print(f"Success! Final mathematical features saved to: {out_path}")

if __name__ == "__main__":
    build_features()
