import pandas as pd
import numpy as np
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
        
    # Process Stadium Environment
    if 'roof' in schedules.columns:
        schedules['is_dome'] = schedules['roof'].fillna('').str.lower().isin(['dome', 'closed']).astype(int)
    else:
        schedules['is_dome'] = 0

    if 'wind' in schedules.columns:
        schedules['wind'] = pd.to_numeric(schedules['wind'], errors='coerce')
        # Domes have 0 wind
        schedules.loc[schedules['is_dome'] == 1, 'wind'] = 0.0
        # Impute missing outdoor wind with median
        schedules['wind'] = schedules['wind'].fillna(schedules['wind'].median()).fillna(5.0)
    else:
        schedules['wind'] = 0.0

    # Merge schedule info into stats for sorting
    game_info = schedules[['game_id', 'season', 'week']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='left')
    stats = stats.sort_values(by=['season', 'week'])
    
    # Core features to roll per team
    feature_cols = [
        'off_epa_per_play', 
        'off_snaps', 
        'off_early_down_success_rate',
        'off_explosive_rate',
        'off_redzone_td_rate',
        'def_epa_per_play'
    ]
    
    print(f"Calculating strictly trailing {config.ROLLING_WINDOW}-game averages (Zero Look-Ahead Bias)...")
    
    rolling_stats = []
    for team, team_data in stats.groupby('team'):
        team_data = team_data.copy()
        
        for col in feature_cols:
            # Strictly trailing with shift(1)
            team_data[f'rolling_{col}'] = team_data[col].rolling(
                window=config.ROLLING_WINDOW, 
                min_periods=1 
            ).mean().shift(1)
            
        rolling_stats.append(team_data)
        
    all_rolling_stats = pd.concat(rolling_stats)
    
    rolling_cols = [f'rolling_{c}' for c in feature_cols]
    final_team_stats = all_rolling_stats[['game_id', 'team'] + rolling_cols].copy()
    
    print("Mapping features to Home, Away, and Game Environment...")
    
    # Merge Home Team Features
    model_data = pd.merge(
        schedules, 
        final_team_stats, 
        left_on=['game_id', 'home_team'], 
        right_on=['game_id', 'team'], 
        how='inner'
    ).drop(columns=['team'])
    
    home_rename = {col: f"home_{col}" for col in rolling_cols}
    model_data = model_data.rename(columns=home_rename)
    
    # Merge Away Team Features
    model_data = pd.merge(
        model_data, 
        final_team_stats, 
        left_on=['game_id', 'away_team'], 
        right_on=['game_id', 'team'], 
        how='inner'
    ).drop(columns=['team'])
    
    away_rename = {col: f"away_{col}" for col in rolling_cols}
    model_data = model_data.rename(columns=away_rename)
    
    # Drop rows without trailing history (e.g. Week 1 of 2019)
    initial_len = len(model_data)
    model_data = model_data.dropna(subset=[f"home_{col}" for col in rolling_cols] + [f"away_{col}" for col in rolling_cols])
    final_len = len(model_data)
    
    print(f"Dropped {initial_len - final_len} games lacking trailing history.")
    
    out_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    model_data.to_csv(out_path, index=False)
    
    print(f"Success! Enhanced modeling features saved to: {out_path}")

if __name__ == "__main__":
    build_features()
