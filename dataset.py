import nfl_data_py as nfl
import pandas as pd
import numpy as np
import os
import config

def build_dataset():
    print(f"Fetching schedules for years: {config.DATA_YEARS}...")
    
    # 1. Fetch Game Schedules
    schedules = nfl.import_schedules(config.DATA_YEARS)
    schedules = schedules[schedules['game_type'].isin(['REG', 'POST'])].copy()
    schedules[config.TARGET_COL] = schedules['home_score'] + schedules['away_score']
    
    sched_cols = [
        'game_id', 'season', 'week', 'game_type', 
        'home_team', 'away_team', 'home_score', 'away_score', 
        'roof', 'wind', 'total_line', 'spread_line', config.TARGET_COL
    ]
    existing_cols = [c for c in sched_cols if c in schedules.columns]
    schedules = schedules[existing_cols]

    print("Fetching play-by-play data year by year...")
    pbp_list = []
    for year in config.DATA_YEARS:
        print(f" -> Downloading PBP for {year}...")
        try:
            year_pbp = nfl.import_pbp_data([year])
            pbp_list.append(year_pbp)
        except Exception as e:
            print(f" -> WARNING: Skipping {year} due to download error: {e}")
            
    if not pbp_list:
        raise ValueError("CRITICAL: Failed to download play-by-play data for ALL years.")
        
    pbp = pd.concat(pbp_list, ignore_index=True)

    # 3. Process Offensive Team Statistics
    off_mask = (pbp['play_type'].isin(['pass', 'run'])) & (pbp['posteam'].notnull())
    pbp_off = pbp[off_mask].copy()
    
    pbp_off['is_early_down'] = pbp_off['down'].isin([1.0, 2.0])
    pbp_off['is_explosive'] = (pbp_off['yards_gained'] >= 20).astype(int)
    pbp_off['in_redzone'] = pbp_off['yardline_100'] <= 20

    print("Aggregating offensive team statistics...")
    game_stats = []
    grouped_off = pbp_off.groupby(['game_id', 'posteam'])
    
    for (game_id, team), group in grouped_off:
        snaps = len(group)
        epa_per_play = group['epa'].mean()
        explosive_rate = group['is_explosive'].mean()
        
        early_downs = group[group['is_early_down']]
        early_down_success_rate = early_downs['success'].mean() if len(early_downs) > 0 else 0.0
        
        rz_plays = group[group['in_redzone']]
        rz_td_rate = rz_plays['touchdown'].mean() if len(rz_plays) > 0 else 0.0
            
        game_stats.append({
            'game_id': game_id,
            'team': team,
            'off_epa_per_play': epa_per_play,
            'off_snaps': snaps,
            'off_early_down_success_rate': early_down_success_rate,
            'off_explosive_rate': explosive_rate,
            'off_redzone_td_rate': rz_td_rate
        })
    team_stats_df = pd.DataFrame(game_stats)

    # 4. Defensive EPA
    def_mask = (pbp['play_type'].isin(['pass', 'run'])) & (pbp['defteam'].notnull())
    pbp_def = pbp[def_mask].copy()
    def_game_stats = []
    for (game_id, team), group in pbp_def.groupby(['game_id', 'defteam']):
        def_game_stats.append({
            'game_id': game_id,
            'team': team,
            'def_epa_per_play': group['epa'].mean()
        })
    def_stats_df = pd.DataFrame(def_game_stats)
    full_team_stats = pd.merge(team_stats_df, def_stats_df, on=['game_id', 'team'], how='inner')

    # 5. Extract Individual Starting Quarterbacks and QB EPA
    print("Identifying starting quarterbacks and individual QB efficiency...")
    pbp_pass = pbp[(pbp['play_type'] == 'pass') & (pbp['posteam'].notnull()) & (pbp['passer_player_name'].notnull())].copy()
    
    qb_records = []
    for (game_id, team), group in pbp_pass.groupby(['game_id', 'posteam']):
        # The starting QB is whoever took the most pass attempts for that team in that game
        top_qb = group['passer_player_name'].value_counts().index[0]
        qb_plays = group[group['passer_player_name'] == top_qb]
        qb_epa = qb_plays['epa'].mean()
        
        qb_records.append({
            'game_id': game_id,
            'team': team,
            'starter_qb': top_qb,
            'starter_epa': qb_epa
        })
    qb_stats_df = pd.DataFrame(qb_records)

    # 6. Save Base Datasets
    full_team_stats.to_csv(os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv'), index=False)
    schedules.to_csv(os.path.join(config.DATA_DIR, 'schedules.csv'), index=False)
    qb_stats_df.to_csv(os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv'), index=False)
    
    print(f"Data saved successfully to {config.DATA_DIR}/ including Starting QB tracking!")

if __name__ == "__main__":
    build_dataset()
