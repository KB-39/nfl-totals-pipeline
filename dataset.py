import nfl_data_py as nfl
import pandas as pd
import os
import config

def build_dataset():
    print(f"Fetching schedules for years: {config.DATA_YEARS}...")
    
    # 1. Fetch Game Schedules
    schedules = nfl.import_schedules(config.DATA_YEARS)
    
    # Filter to Regular Season and Postseason
    schedules = schedules[schedules['game_type'].isin(['REG', 'POST'])].copy()
    
    # Calculate the Target Variable
    schedules[config.TARGET_COL] = schedules['home_score'] + schedules['away_score']
    
    # Keep only relevant schedule columns
    sched_cols = [
        'game_id', 'season', 'week', 'game_type', 
        'home_team', 'away_team', 'home_score', 'away_score', 
        config.TARGET_COL
    ]
    schedules = schedules[sched_cols]

    print(f"Fetching play-by-play data. Downloading year by year to prevent library crashes...")
    
    # 2. Fetch Play-by-Play (Safely per year to avoid nfl_data_py NameError bug)
    pbp_list = []
    for year in config.DATA_YEARS:
        print(f" -> Downloading PBP for {year}...")
        try:
            # We catch ANY error from the library here so it doesn't break the pipeline
            year_pbp = nfl.import_pbp_data([year])
            pbp_list.append(year_pbp)
        except Exception as e:
            print(f" -> WARNING: nfl_data_py failed on {year} data. Skipping this year. (Error: {e})")
            
    if not pbp_list:
        raise ValueError("CRITICAL: Failed to download play-by-play data for ALL years.")
        
    # Combine all successfully downloaded years
    pbp = pd.concat(pbp_list, ignore_index=True)

    # 3. Process Offensive Statistics
    # Filter to valid offensive plays (run and pass)
    off_mask = (pbp['play_type'].isin(['pass', 'run'])) & (pbp['posteam'].notnull())
    pbp_off = pbp[off_mask].copy()
    
    # Create a mask for early downs (1st and 2nd down)
    pbp_off['is_early_down'] = pbp_off['down'].isin([1.0, 2.0])

    print("Aggregating offensive and defensive statistics per game...")
    
    game_stats = []
    grouped_off = pbp_off.groupby(['game_id', 'posteam'])
    
    for (game_id, team), group in grouped_off:
        snaps = len(group)
        epa_per_play = group['epa'].mean()
        
        # Calculate early down success rate
        early_downs = group[group['is_early_down']]
        if len(early_downs) > 0:
            early_down_success_rate = early_downs['success'].mean()
        else:
            early_down_success_rate = 0.0
            
        game_stats.append({
            'game_id': game_id,
            'team': team,
            'off_epa_per_play': epa_per_play,
            'off_snaps': snaps,
            'off_early_down_success_rate': early_down_success_rate
        })
        
    team_stats_df = pd.DataFrame(game_stats)

    # 4. Process Defensive Statistics
    def_mask = (pbp['play_type'].isin(['pass', 'run'])) & (pbp['defteam'].notnull())
    pbp_def = pbp[def_mask].copy()
    
    def_game_stats = []
    grouped_def = pbp_def.groupby(['game_id', 'defteam'])
    
    for (game_id, team), group in grouped_def:
        def_epa_per_play = group['epa'].mean()
        
        def_game_stats.append({
            'game_id': game_id,
            'team': team,
            'def_epa_per_play': def_epa_per_play
        })
        
    def_stats_df = pd.DataFrame(def_game_stats)

    # 5. Merge Offense and Defense
    full_team_stats = pd.merge(team_stats_df, def_stats_df, on=['game_id', 'team'], how='inner')

    # 6. Save Base Datasets
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    
    full_team_stats.to_csv(stats_path, index=False)
    schedules.to_csv(sched_path, index=False)
    
    print(f"Data successfully saved to {config.DATA_DIR}/:")
    print(f" - {stats_path}")
    print(f" - {sched_path}")

if __name__ == "__main__":
    build_dataset()
