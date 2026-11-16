import pandas as pd
import numpy as np
import os
import config

def build_features():
    print("Loading raw data for Recency-Weighted (EWMA) Feature Engineering...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    
    schedules = pd.read_csv(sched_path)
    stats = pd.read_csv(stats_path)
    qb_stats = pd.read_csv(qb_path)
        
    # Stadium Environment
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

    # Symmetrical Offensive & Defensive Feature Matrix
    feature_cols = [
        'off_epa_per_play', 'off_snaps', 'off_early_down_success_rate',
        'off_explosive_rate', 'off_redzone_td_rate',
        'def_epa_per_play', 'def_explosive_rate', 'def_redzone_td_rate'
    ]
    
    print(f"Calculating Recency-Weighted EWMA (span={config.ROLLING_WINDOW}) with shift(1)...")
    rolling_stats = []
    for team, team_data in stats.groupby('team'):
        team_data = team_data.sort_values(by=['season', 'week']).copy()
        for col in feature_cols:
            # EWMA weights recent weeks heaviest while fading older games, shifted by 1
            team_data[f'rolling_{col}'] = team_data[col].ewm(
                span=config.ROLLING_WINDOW, min_periods=1
            ).mean().shift(1)
        rolling_stats.append(team_data)
        
    all_rolling_stats = pd.concat(rolling_stats)
    rolling_cols = [f'rolling_{c}' for c in feature_cols]
    final_team_stats = all_rolling_stats[['game_id', 'team'] + rolling_cols].copy()

    # Individual QB Recency-Weighted Efficiency
    print("Calculating Recency-Weighted QB EPA...")
    ROOKIE_DEBUT_PENALTY = -0.15
    rolling_qb_list = []
    for qb, qb_data in qb_stats.groupby('starter_qb'):
        qb_data = qb_data.sort_values(by=['season', 'week']).copy()
        qb_data['rolling_qb_epa'] = qb_data['starter_epa'].ewm(span=10, min_periods=1).mean().shift(1)
        rolling_qb_list.append(qb_data)
    all_rolling_qb = pd.concat(rolling_qb_list)
    all_rolling_qb['rolling_qb_epa'] = all_rolling_qb['rolling_qb_epa'].fillna(ROOKIE_DEBUT_PENALTY)
    final_qb_stats = all_rolling_qb[['game_id', 'team', 'starter_qb', 'rolling_qb_epa']].copy()

    # Combine Team + QB Features
    full_game_team = pd.merge(final_team_stats, final_qb_stats, on=['game_id', 'team'], how='left')
    full_game_team['rolling_qb_epa'] = full_game_team['rolling_qb_epa'].fillna(ROOKIE_DEBUT_PENALTY)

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

    check_cols = [f"home_{col}" for col in rolling_cols] + [f"away_{col}" for col in rolling_cols]
    model_data = model_data.dropna(subset=check_cols)

    out_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    model_data.to_csv(out_path, index=False)
    print(f"Success! Enhanced 20-feature matrix saved to: {out_path}")

if __name__ == "__main__":
    build_features()
