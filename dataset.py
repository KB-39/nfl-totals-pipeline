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

    # Pre-compute play flags
    valid_plays = pbp[pbp['play_type'].isin(['pass', 'run'])].copy()
    valid_plays['is_early_down'] = valid_plays['down'].isin([1.0, 2.0])
    valid_plays['is_explosive'] = (valid_plays['yards_gained'] >= 20).astype(int)
    valid_plays['in_redzone'] = valid_plays['yardline_100'] <= 20
    valid_plays['wp_clean'] = valid_plays['wp'].fillna(0.5)
    valid_plays['is_competitive'] = (valid_plays['wp_clean'] >= 0.05) & (valid_plays['wp_clean'] <= 0.95)

    # 3. Process Offensive Statistics (Competitive Plays for Efficiency, All Plays for Pace)
    print("Aggregating Garbage-Time Filtered Offensive Metrics...")
    pbp_off = valid_plays[valid_plays['posteam'].notnull()]
    off_stats = []
    
    for (game_id, team), group in pbp_off.groupby(['game_id', 'posteam']):
        snaps = len(group)  # Full game snaps for Pace
        
        # Filter to competitive snaps (5% - 95% Win Probability)
        comp = group[group['is_competitive']]
        if len(comp) < 10:
            comp = group  # Fallback if game was a blowout from Q1
            
        epa_per_play = comp['epa'].mean()
        explosive_rate = comp['is_explosive'].mean()
        
        early_downs = comp[comp['is_early_down']]
        early_down_success_rate = early_downs['success'].mean() if len(early_downs) > 0 else 0.0
        
        rz_plays = comp[comp['in_redzone']]
        rz_td_rate = rz_plays['touchdown'].mean() if len(rz_plays) > 0 else 0.0
            
        off_stats.append({
            'game_id': game_id,
            'team': team,
            'off_epa_per_play': epa_per_play,
            'off_snaps': snaps,
            'off_early_down_success_rate': early_down_success_rate,
            'off_explosive_rate': explosive_rate,
            'off_redzone_td_rate': rz_td_rate
        })
    team_stats_df = pd.DataFrame(off_stats)

    # 4. Process Symmetrical Defensive Statistics (Competitive Plays Only)
    print("Aggregating Symmetrical Defensive Metrics (EPA, Explosives Allowed, Red Zone Allowed)...")
    pbp_def = valid_plays[valid_plays['defteam'].notnull()]
    def_stats = []
    
    for (game_id, team), group in pbp_def.groupby(['game_id', 'defteam']):
        comp = group[group['is_competitive']]
        if len(comp) < 10:
            comp = group
            
        def_epa = comp['epa'].mean()
        def_explosive = comp['is_explosive'].mean()
        
        rz_def = comp[comp['in_redzone']]
        def_rz_td = rz_def['touchdown'].mean() if len(rz_def) > 0 else 0.0
        
        def_stats.append({
            'game_id': game_id,
            'team': team,
            'def_epa_per_play': def_epa,
            'def_explosive_rate': def_explosive,
            'def_redzone_td_rate': def_rz_td
        })
    def_stats_df = pd.DataFrame(def_stats)
    full_team_stats = pd.merge(team_stats_df, def_stats_df, on=['game_id', 'team'], how='inner')

    # 5. Extract Individual QB Stats
    print("Extracting competitive quarterback efficiency...")
    pbp_pass = valid_plays[(valid_plays['play_type'] == 'pass') & (valid_plays['posteam'].notnull()) & (valid_plays['passer_player_name'].notnull())]
    
    qb_game_stats = []
    for (game_id, team), group in pbp_pass.groupby(['game_id', 'posteam']):
        top_qb = group['passer_player_name'].value_counts().index[0]
        qb_plays = group[group['passer_player_name'] == top_qb]
        
        comp_qb = qb_plays[qb_plays['is_competitive']]
        if len(comp_qb) < 5:
            comp_qb = qb_plays
            
        qb_game_stats.append({
            'game_id': game_id,
            'team': team,
            'starter_qb': top_qb,
            'starter_epa': comp_qb['epa'].mean(),
            'starter_dropbacks': len(qb_plays)
        })
    qb_stats_df = pd.DataFrame(qb_game_stats)

    # 6. Save Base Datasets
    full_team_stats.to_csv(os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv'), index=False)
    schedules.to_csv(os.path.join(config.DATA_DIR, 'schedules.csv'), index=False)
    qb_stats_df.to_csv(os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv'), index=False)
    print(f"Enhanced datasets saved to {config.DATA_DIR}/")

if __name__ == "__main__":
    build_dataset()
