import pandas as pd
import numpy as np
import os
import pickle
import config

def compute_season_damped_ewm(team_df, cols, span, anchors, decay=0.35):
    """Computes strictly pre-game EWMA, regressing 65% to historical NFL average between seasons."""
    alpha = 2.0 / (span + 1.0)
    state = {c: np.nan for c in cols}
    prev_season = None
    out = {f"rolling_{c}": [] for c in cols}
    
    for _, row in team_df.iterrows():
        curr_season = row['season']
        if prev_season is not None and curr_season != prev_season:
            for c in cols:
                if pd.notnull(state[c]):
                    state[c] = decay * state[c] + (1.0 - decay) * anchors[c]
                    
        for c in cols:
            out[f"rolling_{c}"].append(state[c])
            
        for c in cols:
            val = row[c]
            if pd.notnull(val):
                state[c] = val if pd.isna(state[c]) else (alpha * val + (1.0 - alpha) * state[c])
        prev_season = curr_season
        
    for k, v in out.items():
        team_df[k] = v
    return team_df

def build_features():
    print("Building v2.0 Features (Season-Damped EWMA, Rest Days, Empirical QB Baseline)...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    
    schedules = pd.read_csv(sched_path)
    stats = pd.read_csv(stats_path)
    qb_stats = pd.read_csv(qb_path)
        
    # Stadium & Weather
    if 'roof' in schedules.columns:
        schedules['is_dome'] = schedules['roof'].fillna('').str.lower().isin(['dome', 'closed']).astype(int)
    else:
        schedules['is_dome'] = 0

    if 'wind' in schedules.columns:
        schedules['wind'] = pd.to_numeric(schedules['wind'], errors='coerce')
        schedules.loc[schedules['is_dome'] == 1, 'wind'] = 0.0
        train_wind_med = schedules[schedules['season'].isin(config.TRAIN_YEARS)]['wind'].median()
        schedules['wind'] = schedules['wind'].fillna(train_wind_med if pd.notnull(train_wind_med) else 5.0)
    else:
        schedules['wind'] = 0.0

    # Rest Days
    for col in ['home_rest', 'away_rest']:
        if col in schedules.columns:
            schedules[col] = pd.to_numeric(schedules[col], errors='coerce').fillna(7.0).clip(3.0, 14.0)
        else:
            schedules[col] = 7.0
    schedules['rest_diff'] = schedules['home_rest'] - schedules['away_rest']

    # Chronological Sort
    game_info = schedules[['game_id', 'season', 'week']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='left').sort_values(by=['season', 'week'])
    qb_stats = pd.merge(qb_stats, game_info, on='game_id', how='left').sort_values(by=['season', 'week'])

    feature_cols = [
        'off_epa_per_play', 'off_snaps', 'off_early_down_success_rate',
        'off_explosive_rate', 'off_redzone_td_rate',
        'def_epa_per_play', 'def_explosive_rate', 'def_redzone_td_rate'
    ]
    
    # Empirical Offseason Anchors from Training Years Only (Zero Look-Ahead)
    train_stats = stats[stats['season'].isin(config.TRAIN_YEARS)]
    anchors = {c: float(train_stats[c].mean()) for c in feature_cols}

    rolling_stats = []
    for _, team_data in stats.groupby('team'):
        td = team_data.sort_values(by=['season', 'week']).copy()
        td = compute_damped_ewm(td, feature_cols, config.ROLLING_WINDOW, anchors, decay=0.35)
        rolling_stats.append(td)
        
    all_rolling_stats = pd.concat(rolling_stats)
    rolling_cols = [f'rolling_{c}' for c in feature_cols]
    final_team_stats = all_rolling_stats[['game_id', 'team'] + rolling_cols].copy()

    # Empirical QB Backup / Rookie Baseline (20th percentile of Training Years)
    train_qbs = qb_stats[qb_stats['season'].isin(config.TRAIN_YEARS)]
    backup_qb_baseline = float(train_qbs['starter_epa'].quantile(0.20))
    with open(os.path.join(config.MODEL_DIR, 'qb_baseline.pkl'), 'wb') as f:
        pickle.dump(backup_qb_baseline, f)
    print(f"Empirical 20th-percentile QB Debut/Backup Baseline learned: {backup_qb_baseline:+.4f} EPA/play")

    # Strictly Pre-Game QB EWMA & Cumulative Career Dropbacks
    if 'qb_key' not in qb_stats.columns:
        qb_stats['qb_key'] = qb_stats['starter_qb'].apply(config.normalize_qb)

    rolling_qb_list = []
    alpha_qb = 2.0 / (10.0 + 1.0)
    for _, qb_data in qb_stats.groupby('qb_key'):
        qd = qb_data.sort_values(by=['season', 'week']).copy()
        prior_epas, prior_snaps = [], []
        ewm_val, cum_snaps = np.nan, 0
        for _, r in qd.iterrows():
            # If < 30 prior dropbacks, strictly assign empirical backup baseline
            prior_epas.append(ewm_val if (cum_snaps >= 30 and pd.notnull(ewm_val)) else backup_qb_baseline)
            prior_snaps.append(cum_snaps)
            ewm_val = r['starter_epa'] if pd.isna(ewm_val) else (alpha_qb * r['starter_epa'] + (1.0 - alpha_qb) * ewm_val)
            cum_snaps += int(r.get('starter_dropbacks', 30))
        qd['rolling_qb_epa'] = prior_epas
        rolling_qb_list.append(qd)

    all_rolling_qb = pd.concat(rolling_qb_list)
    final_qb_stats = all_rolling_qb[['game_id', 'team', 'rolling_qb_epa']].copy()

    full_game_team = pd.merge(final_team_stats, final_qb_stats, on=['game_id', 'team'], how='left')
    full_game_team['rolling_qb_epa'] = full_game_team['rolling_qb_epa'].fillna(backup_qb_baseline)

    all_features = rolling_cols + ['rolling_qb_epa']

    # Merge Home & Away
    model_data = pd.merge(
        schedules, full_game_team,
        left_on=['game_id', 'home_team'], right_on=['game_id', 'team'], how='inner'
    ).drop(columns=['team'])
    model_data = model_data.rename(columns={col: f"home_{col}" for col in all_features})

    model_data = pd.merge(
        model_data, full_game_team,
        left_on=['game_id', 'away_team'], right_on=['game_id', 'team'], how='inner'
    ).drop(columns=['team'])
    model_data = model_data.rename(columns={col: f"away_{col}" for col in all_features})

    check_cols = [f"home_{col}" for col in rolling_cols] + [f"away_{col}" for col in rolling_cols]
    model_data = model_data.dropna(subset=check_cols)

    out_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    model_data.to_csv(out_path, index=False)
    print(f"Success! v2.0 modeling features saved to: {out_path} ({len(model_data)} games)")

if __name__ == "__main__":
    build_features()
