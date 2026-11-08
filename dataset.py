import nfl_data_py as nfl
import pandas as pd
import numpy as np
import os
import config

def build_dataset():
    print(f"Fetching schedules for years: {config.DATA_YEARS}...")
    
    # 1. Fetch Game Schedules
    schedules = nfl.import_schedules(config.DATA_YEARS)
    
    # Filter to Regular Season and Postseason
    schedules = schedules[schedules['game_type'].isin(['REG', 'POST'])].copy()
    
    # Calculate Target Variable
    schedules[config.TARGET_COL] = schedules['home_score'] + schedules['away_score']
    
    # Retain schedule columns including Stadium/Weather & Market Benchmark
    sched_cols = [
        'game_id', 'season', 'week', 'game_type', 
        'home_team', 'away_team', 'home_score', 'away_score', 
        'roof', 'wind', 'total_line', config.TARGET_COL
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

    # 3. Process Offensive Statistics
    off_mask = (pbp['play_type'].isin(['pass', 'run'])) & (pbp['posteam'].notnull())
    pbp_off = pbp[off_mask].copy()
    
    pbp_off['is_early_down'] = pbp_off['down'].isin([1.0, 2.0])
    pbp_off['is_explosive'] = (pbp_off['yards_gained'] >= 20).astype(int)
    pbp_off['in_redzone'] = pbp_off['yardline_100'] <= 20

    print("Aggregating advanced metrics (EPA, Explosive Plays, Red Zone TD Rate)...")
    
    game_stats = []
    grouped_off = pbp_off.groupby(['game_id', 'posteam'])
    
    for (game_id, team), group in grouped_off:
        snaps = len(group)
        epa_per_play = group['epa'].mean()
        explosive_rate = group['is_explosive'].mean()
        
        # Early down success rate
        early_downs = group[group['is_early_down']]
        early_down_success_rate = early_downs['success'].mean() if len(early_downs) > 0 else 0.0
        
        # Red zone TD rate (touchdowns scored on redzone plays)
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
    grouped_def = pbp_def.groupby(['game_id', 'defteam'])
    
    for (game_id, team), group in grouped_def:
        def_game_stats.append({
            'game_id': game_id,
            'team': team,
            'def_epa_per_play': group['epa'].mean()
        })
        
    def_stats_df = pd.DataFrame(def_game_stats)

    # 5. Merge Offense and Defense
    full_team_stats = pd.merge(team_stats_df, def_stats_df, on=['game_id', 'team'], how='inner')

    # 6. Save Base Datasets
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    
    full_team_stats.to_csv(stats_path, index=False)
    schedules.to_csv(sched_path, index=False)
    
    print(f"Data saved successfully to {config.DATA_DIR}/")

if __name__ == "__main__":
    build_dataset()
