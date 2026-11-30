import nfl_data_py as nfl
import pandas as pd
import numpy as np
import os
import config

def load_canonical_schedules():
    """Loads schedules directly from NFLVerse repository releases, bypassing defunct habitatring.com URL."""
    sources = [
        "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv",
        "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
    ]
    for url in sources:
        try:
            print(f" -> Downloading official schedule from {url}...")
            df = pd.read_csv(url, low_memory=False)
            if len(df) > 0 and 'game_id' in df.columns:
                return df
        except Exception as e:
            print(f" -> Warning: Source failed ({e}). Trying next mirror...")
    raise RuntimeError("CRITICAL: All NFLVerse schedule sources failed to load.")

def build_dataset():
    print(f"Fetching schedules for years: {config.DATA_YEARS}...")
    
    raw_scheds = load_canonical_schedules()
    schedules = raw_scheds[raw_scheds['season'].isin(config.DATA_YEARS)].copy()
    schedules = schedules[schedules['game_type'] == 'REG'].copy()
    schedules[config.TARGET_COL] = schedules['home_score'] + schedules['away_score']
    
    sched_cols = [
        'game_id', 'season', 'week', 'game_type', 
        'gameday', 'weekday', 'gametime', 'location',
        'home_team', 'away_team', 'home_score', 'away_score', 
        'home_rest', 'away_rest',
        'home_qb_name', 'away_qb_name',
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

    valid_plays = pbp[pbp['play_type'].isin(['pass', 'run'])].copy()
    valid_plays['is_early_down'] = valid_plays['down'].isin([1.0, 2.0])
    valid_plays['is_explosive'] = (valid_plays['yards_gained'] >= 20).astype(int)
    valid_plays['in_redzone'] = valid_plays['yardline_100'] <= 20
    valid_plays['wp_clean'] = valid_plays['wp'].fillna(0.5)
    valid_plays['is_competitive'] = (valid_plays['wp_clean'] >= 0.05) & (valid_plays['wp_clean'] <= 0.95)

    # Offensive Statistics
    print("Aggregating Garbage-Time Filtered Offensive Metrics...")
    pbp_off = valid_plays[valid_plays['posteam'].notnull()]
    off_stats = []
    
    for (game_id, team), group in pbp_off.groupby(['game_id', 'posteam']):
        snaps = len(group)
        comp = group[group['is_competitive']]
        if len(comp) < 10:
            comp = group
        early_downs = comp[comp['is_early_down']]
        rz_plays = comp[comp['in_redzone']]
            
        off_stats.append({
            'game_id': game_id,
            'team': team,
            'off_epa_per_play': comp['epa'].mean(),
            'off_snaps': snaps,
            'off_early_down_success_rate': early_downs['success'].mean() if len(early_downs) > 0 else 0.0,
            'off_explosive_rate': comp['is_explosive'].mean(),
            'off_redzone_td_rate': rz_plays['touchdown'].mean() if len(rz_plays) > 0 else 0.0
        })
    team_stats_df = pd.DataFrame(off_stats)

    # Symmetrical Defensive Statistics
    print("Aggregating Symmetrical Defensive Metrics...")
    pbp_def = valid_plays[valid_plays['defteam'].notnull()]
    def_stats = []
    
    for (game_id, team), group in pbp_def.groupby(['game_id', 'defteam']):
        comp = group[group['is_competitive']]
        if len(comp) < 10:
            comp = group
        rz_def = comp[comp['in_redzone']]
        
        def_stats.append({
            'game_id': game_id,
            'team': team,
            'def_epa_per_play': comp['epa'].mean(),
            'def_explosive_rate': comp['is_explosive'].mean(),
            'def_redzone_td_rate': rz_def['touchdown'].mean() if len(rz_def) > 0 else 0.0
        })
    def_stats_df = pd.DataFrame(def_stats)
    full_team_stats = pd.merge(team_stats_df, def_stats_df, on=['game_id', 'team'], how='inner')

    # Individual QB Stats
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
            'qb_key': config.normalize_qb(top_qb),
            'starter_epa': comp_qb['epa'].mean(),
            'starter_dropbacks': len(qb_plays)
        })
    qb_stats_df = pd.DataFrame(qb_game_stats)

    full_team_stats.to_csv(os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv'), index=False)
    schedules.to_csv(os.path.join(config.DATA_DIR, 'schedules.csv'), index=False)
    qb_stats_df.to_csv(os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv'), index=False)
    print(f"Datasets successfully saved to {config.DATA_DIR}/ without defunct habitatring dependency.")

if __name__ == "__main__":
    build_dataset()
