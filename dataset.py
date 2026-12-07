import nfl_data_py as nfl
import pandas as pd
import numpy as np
import os
import config

TEAM_FIX = {'LAR': 'LA', 'WSH': 'WAS', 'JAC': 'JAX', 'OAK': 'LV', 'SD': 'LAC'}

def load_canonical_schedules():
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

def download_snap_counts(years):
    """Downloads official NFLVerse snap counts (2022-2026) to learn real non-QB injury impacts."""
    snap_list = []
    for y in years:
        if y < 2021:
            continue
        url = f"https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{y}.csv"
        try:
            print(f" -> Downloading snap counts for {y}...")
            sc = pd.read_csv(url, low_memory=False)
            keep = [c for c in ['game_id', 'season', 'week', 'team', 'player', 'position', 'offense_pct', 'defense_pct'] if c in sc.columns]
            sc = sc[keep].copy()
            sc['team'] = sc['team'].replace(TEAM_FIX)
            sc['player_key'] = sc['player'].apply(config.normalize_qb)
            snap_list.append(sc)
        except Exception as e:
            print(f" -> Warning: Snap counts unavailable for {y} ({e})")
    if snap_list:
        return pd.concat(snap_list, ignore_index=True)
    return pd.DataFrame(columns=['game_id', 'season', 'week', 'team', 'player', 'player_key', 'position', 'offense_pct', 'defense_pct'])

def build_dataset():
    print(f"Fetching schedules for years: {config.DATA_YEARS}...")
    raw_scheds = load_canonical_schedules()
    schedules = raw_scheds[raw_scheds['season'].isin(config.DATA_YEARS)].copy()
    schedules = schedules[schedules['game_type'] == 'REG'].copy()
    schedules[config.TARGET_COL] = schedules['home_score'] + schedules['away_score']
    
    sched_cols = [
        'game_id', 'season', 'week', 'game_type', 
        'gameday', 'weekday', 'gametime', 'location', 'div_game',
        'home_team', 'away_team', 'home_score', 'away_score', 
        'home_rest', 'away_rest',
        'home_qb_name', 'away_qb_name',
        'roof', 'temp', 'wind', 'total_line', 'spread_line', config.TARGET_COL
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
    if 'play_id' in pbp.columns:
        pbp = pbp.sort_values(by=['game_id', 'play_id'])

    valid_plays = pbp[pbp['play_type'].isin(['pass', 'run'])].copy()
    valid_plays['is_explosive'] = (valid_plays['yards_gained'] >= 20).astype(int)
    valid_plays['in_redzone'] = valid_plays['yardline_100'] <= 20
    valid_plays['wp_clean'] = valid_plays['wp'].fillna(0.5)
    valid_plays['is_competitive'] = (valid_plays['wp_clean'] >= 0.05) & (valid_plays['wp_clean'] <= 0.95)
    valid_plays['is_neutral'] = (valid_plays['wp_clean'] >= 0.15) & (valid_plays['wp_clean'] <= 0.85)
    valid_plays['stable_epa'] = valid_plays['epa'].clip(-2.5, 2.5)

    # Calculate true elapsed seconds per play within drives
    if 'drive' in valid_plays.columns and 'game_seconds_remaining' in valid_plays.columns:
        valid_plays['elapsed_sec'] = -valid_plays.groupby(['game_id', 'posteam', 'drive'])['game_seconds_remaining'].diff()
    else:
        valid_plays['elapsed_sec'] = np.nan

    # 1. Special Teams EPA per Game
    print("Aggregating Special Teams EPA...")
    st_plays = pbp[(pbp['play_type'].isin(['field_goal', 'extra_point', 'punt', 'kickoff'])) & (pbp['posteam'].notnull())]
    st_df = st_plays.groupby(['game_id', 'posteam'])['epa'].sum().reset_index().rename(columns={'posteam': 'team', 'epa': 'st_epa'})

    # 2. Offensive Metrics (Pass/Rush, Stable EPA, PROE, Situation-Neutral Sec/Play)
    print("Aggregating v4.1 Offensive Metrics...")
    pbp_off = valid_plays[valid_plays['posteam'].notnull()]
    off_stats = []
    
    for (game_id, team), group in pbp_off.groupby(['game_id', 'posteam']):
        snaps = len(group)
        comp = group[group['is_competitive']]
        if len(comp) < 10:
            comp = group
        
        pass_plays = comp[comp['play_type'] == 'pass']
        rush_plays = comp[comp['play_type'] == 'run']
        rz_plays = comp[comp['in_redzone']]

        # Neutral Pace & PROE
        neutral = group[group['is_neutral']]
        if len(neutral) < 8:
            neutral = comp
        sec_vals = neutral['elapsed_sec'][(neutral['elapsed_sec'] > 0) & (neutral['elapsed_sec'] <= 45)]
        sec_per_play = float(sec_vals.mean()) if len(sec_vals) > 0 else 28.5
        pass_oe = float(neutral['pass_oe'].dropna().mean()) if ('pass_oe' in neutral.columns and neutral['pass_oe'].notna().any()) else 0.0
        pass_rate = float(len(pass_plays) / len(comp)) if len(comp) > 0 else 0.58

        off_stats.append({
            'game_id': game_id,
            'team': team,
            'off_pass_epa': pass_plays['epa'].mean() if len(pass_plays) > 0 else 0.0,
            'off_rush_epa': rush_plays['epa'].mean() if len(rush_plays) > 0 else 0.0,
            'off_stable_epa': comp['stable_epa'].mean(),
            'off_snaps': snaps,
            'off_sec_per_play': sec_per_play,
            'off_pass_oe': pass_oe,
            'off_pass_rate': pass_rate,
            'off_explosive_rate': comp['is_explosive'].mean(),
            'off_redzone_td_rate': rz_plays['touchdown'].mean() if len(rz_plays) > 0 else 0.0
        })
    team_stats_df = pd.DataFrame(off_stats)
    team_stats_df = pd.merge(team_stats_df, st_df, on=['game_id', 'team'], how='left')
    team_stats_df['st_epa'] = team_stats_df['st_epa'].fillna(0.0)

    # 3. Defensive Metrics
    print("Aggregating v4.1 Defensive Metrics...")
    pbp_def = valid_plays[valid_plays['defteam'].notnull()]
    def_stats = []
    
    for (game_id, team), group in pbp_def.groupby(['game_id', 'defteam']):
        comp = group[group['is_competitive']]
        if len(comp) < 10:
            comp = group
        pass_def = comp[comp['play_type'] == 'pass']
        rush_def = comp[comp['play_type'] == 'run']
        rz_def = comp[comp['in_redzone']]
        
        def_stats.append({
            'game_id': game_id,
            'team': team,
            'def_pass_epa': pass_def['epa'].mean() if len(pass_def) > 0 else 0.0,
            'def_rush_epa': rush_def['epa'].mean() if len(rush_def) > 0 else 0.0,
            'def_stable_epa': comp['stable_epa'].mean(),
            'def_explosive_rate': comp['is_explosive'].mean(),
            'def_redzone_td_rate': rz_def['touchdown'].mean() if len(rz_def) > 0 else 0.0
        })
    def_stats_df = pd.DataFrame(def_stats)
    full_team_stats = pd.merge(team_stats_df, def_stats_df, on=['game_id', 'team'], how='inner')

    # 4. QB Stats
    print("Extracting competitive quarterback passing efficiency...")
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

    # 5. Snap Counts for Historical & Live Non-QB Starter Injury Modeling
    print("Fetching NFLVerse snap counts for non-QB injury modeling...")
    snap_counts_df = download_snap_counts(config.DATA_YEARS)

    full_team_stats.to_csv(os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv'), index=False)
    schedules.to_csv(os.path.join(config.DATA_DIR, 'schedules.csv'), index=False)
    qb_stats_df.to_csv(os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv'), index=False)
    snap_counts_df.to_csv(os.path.join(config.DATA_DIR, 'raw_snap_counts.csv'), index=False)
    print(f"v4.1 datasets saved cleanly to {config.DATA_DIR}/")

if __name__ == "__main__":
    build_dataset()
