import pandas as pd
import numpy as np
import os
import config

def build_features():
    print("Loading raw data including QB statistics...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    
    try:
        schedules = pd.read_csv(sched_path)
        stats = pd.read_csv(stats_path)
        qb_stats = pd.read_csv(qb_path)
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
        schedules.loc[schedules['is_dome'] == 1, 'wind'] = 0.0
        schedules['wind'] = schedules['wind'].fillna(schedules['wind'].median()).fillna(5.0)
    else:
        schedules['wind'] = 0.0

    # Chronological sort
    game_info = schedules[['game_id', 'season', 'week']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='left').sort_values(by=['season', 'week'])
    qb_stats = pd.merge(qb_stats, game_info, on='game_id', how='left').sort_values(by=['season', 'week'])

    # 1. Team Rolling Features
    feature_cols = [
        'off_epa_per_play', 'off_snaps', 
        'off_early_down_success_rate',
        'off_explosive_rate', 'off_redzone_td_rate',
        'def_epa_per_play'
    ]
    
    print(f"Calculating trailing {config.ROLLING_WINDOW}-game team averages...")
    rolling_stats = []
    for team, team_data in stats.groupby('team'):
        team_data = team_data.copy()
        for col in feature_cols:
            team_data[f'rolling_{col}'] = team_data[col].rolling(
                window=config.ROLLING_WINDOW, min_periods=1
            ).mean().shift(1)
        rolling_stats.append(team_data)
    all_rolling_stats = pd.concat(rolling_stats)
    rolling_cols = [f'rolling_{c}' for c in feature_cols]
    final_team_stats = all_rolling_stats[['game_id', 'team'] + rolling_cols].copy()

    # 2. Individual QB Trailing EPA (Zero Look-Ahead Bias)
    print("Calculating individual trailing QB EPA per player...")
    REPLACEMENT_QB_EPA = -0.10  # Standard analytical baseline for backup/rookie QBs
    
    rolling_qb_list = []
    for qb, qb_data in qb_stats.groupby('starter_qb'):
        qb_data = qb_data.copy()
        # Trailing 10-game efficiency for this specific QB, shifted by 1
        qb_data['rolling_qb_epa'] = qb_data['starter_epa'].rolling(window=10, min_periods=1).mean().shift(1)
        rolling_qb_list.append(qb_data)
    all_rolling_qb = pd.concat(rolling_qb_list)
    
    # Fill brand new rookie/backup starts with replacement baseline
    all_rolling_qb['rolling_qb_epa'] = all_rolling_qb['rolling_qb_epa'].fillna(REPLACEMENT_QB_EPA)
    final_qb_stats = all_rolling_qb[['game_id', 'team', 'starter_qb', 'rolling_qb_epa']].copy()

    # 3. Combine Team Features + QB Features
    full_game_team = pd.merge(final_team_stats, final_qb_stats, on=['game_id', 'team'], how='left')
    full_game_team['rolling_qb_epa'] = full_game_team['rolling_qb_epa'].fillna(REPLACEMENT_QB_EPA)

    print("Mapping features to Home and Away teams...")
    all_features = rolling_cols + ['rolling_qb_epa']
    
    # Merge Home
    model_data = pd.merge(
        schedules, full_game_team,
        left_on=['game_id', 'home_team'], right_on=['game_id', 'team'], how='inner'
    ).drop(columns=['team', 'starter_qb'])
    model_data = model_data.rename(columns={col: f"home_{col}" for col in all_features})

    # Merge Away
    model_data = pd.merge(
        model_data, full_game_team,
        left_on=['game_id', 'away_team'], right_on=['game_id', 'team'], how='inner'
    ).drop(columns=['team', 'starter_qb'])
    model_data = model_data.rename(columns={col: f"away_{col}" for col in all_features})

    # Clean missing rows from week 1 of first season
    check_cols = [f"home_{col}" for col in rolling_cols] + [f"away_{col}" for col in rolling_cols]
    model_data = model_data.dropna(subset=check_cols)

    out_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    model_data.to_csv(out_path, index=False)
    print(f"Success! Enhanced modeling features with QB EPA saved to: {out_path}")

if __name__ == "__main__":
    build_features()
