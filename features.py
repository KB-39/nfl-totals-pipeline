import pandas as pd
import numpy as np
import os
import pickle
import config

def compute_causal_damped_ewm(team_df, cols, span, anchors_by_season, decay=0.35):
    """Strictly pre-game EWMA using only prior-seasons' averages at season boundaries."""
    alpha = 2.0 / (span + 1.0)
    state = {c: np.nan for c in cols}
    prev_season = None
    out = {f"rolling_{c}": [] for c in cols}
    
    for _, row in team_df.iterrows():
        curr_season = int(row['season'])
        if prev_season is not None and curr_season != prev_season:
            anc = anchors_by_season.get(curr_season, anchors_by_season[max(anchors_by_season.keys())])
            for c in cols:
                if pd.notnull(state[c]):
                    state[c] = decay * state[c] + (1.0 - decay) * anc[c]
                    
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
    print("Building v3.2 Causal Features (Per-Season QB Baseline, Zero Leakage)...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    
    schedules = pd.read_csv(sched_path)
    stats = pd.read_csv(stats_path)
    qb_stats = pd.read_csv(qb_path)

    live_cache = os.path.join(config.DATA_DIR, 'live_starters.json')
    if os.path.exists(live_cache):
        os.remove(live_cache)

    # Stadium & Weather
    if 'roof' in schedules.columns:
        schedules['is_dome'] = schedules['roof'].fillna('').str.lower().isin(['dome', 'closed']).astype(int)
    else:
        schedules['is_dome'] = 0

    train_wind_med = 5.0
    if 'wind' in schedules.columns:
        schedules['wind'] = pd.to_numeric(schedules['wind'], errors='coerce')
        schedules.loc[schedules['is_dome'] == 1, 'wind'] = 0.0
        med = schedules[schedules['season'].isin(config.TRAIN_YEARS)]['wind'].median()
        if pd.notnull(med):
            train_wind_med = float(med)
        schedules['wind'] = schedules['wind'].fillna(train_wind_med)
    else:
        schedules['wind'] = 0.0

    with open(os.path.join(config.MODEL_DIR, 'wind_med.pkl'), 'wb') as f:
        pickle.dump(train_wind_med, f)

    for col in ['home_rest', 'away_rest']:
        if col in schedules.columns:
            schedules[col] = pd.to_numeric(schedules[col], errors='coerce').fillna(7.0).clip(3.0, 14.0)
        else:
            schedules[col] = 7.0
    schedules['rest_diff'] = schedules['home_rest'] - schedules['away_rest']

    game_info = schedules[['game_id', 'season', 'week', 'home_team', 'away_team']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='inner').sort_values(by=['season', 'week'])
    stats['opponent'] = np.where(stats['team'] == stats['home_team'], stats['away_team'], stats['home_team'])
    qb_stats = pd.merge(qb_stats, game_info[['game_id', 'season', 'week']], on='game_id', how='inner').sort_values(by=['season', 'week'])

    raw_cols = [
        'off_epa_per_play', 'off_snaps', 'off_early_down_success_rate',
        'off_explosive_rate', 'off_redzone_td_rate',
        'def_epa_per_play', 'def_explosive_rate', 'def_redzone_td_rate'
    ]
    
    # Causal Offseason Anchors per Season (Only using seasons < Y)
    all_seasons = sorted(stats['season'].unique())
    anchors_by_season = {}
    for y in all_seasons:
        prior = stats[(stats['season'] < y) & (stats['season'].isin(config.DATA_YEARS))]
        if len(prior) == 0:
            prior = stats[stats['season'] == y]
        anchors_by_season[int(y)] = {c: float(prior[c].mean()) for c in raw_cols}

    # Pass 1: Causal Raw EWMA
    pass1_list = []
    for _, team_data in stats.groupby('team'):
        td = team_data.sort_values(by=['season', 'week']).copy()
        td = compute_causal_damped_ewm(td, raw_cols, config.ROLLING_WINDOW, anchors_by_season, decay=0.35)
        pass1_list.append(td)
    stats_p1 = pd.concat(pass1_list).sort_values(by=['season', 'week'])

    # Pass 2: Causal Opponent-Adjusted EPA
    opp_lookup = stats_p1[['game_id', 'team', 'rolling_off_epa_per_play', 'rolling_def_epa_per_play']].rename(columns={
        'team': 'opponent',
        'rolling_off_epa_per_play': 'opp_pre_off_epa',
        'rolling_def_epa_per_play': 'opp_pre_def_epa'
    })
    stats_adj = pd.merge(stats_p1, opp_lookup, on=['game_id', 'opponent'], how='left')
    stats_adj['season_off_anc'] = stats_adj['season'].map(lambda y: anchors_by_season[int(y)]['off_epa_per_play'])
    stats_adj['season_def_anc'] = stats_adj['season'].map(lambda y: anchors_by_season[int(y)]['def_epa_per_play'])
    stats_adj['opp_pre_off_epa'] = stats_adj['opp_pre_off_epa'].fillna(stats_adj['season_off_anc'])
    stats_adj['opp_pre_def_epa'] = stats_adj['opp_pre_def_epa'].fillna(stats_adj['season_def_anc'])

    stats_adj['adj_off_epa'] = stats_adj['off_epa_per_play'] - (stats_adj['opp_pre_def_epa'] - stats_adj['season_def_anc'])
    stats_adj['adj_def_epa'] = stats_adj['def_epa_per_play'] - (stats_adj['opp_pre_off_epa'] - stats_adj['season_off_anc'])

    adj_anchors = {
        int(y): {'adj_off_epa': anchors_by_season[int(y)]['off_epa_per_play'], 'adj_def_epa': anchors_by_season[int(y)]['def_epa_per_play']}
        for y in all_seasons
    }
    pass2_list = []
    for _, team_data in stats_adj.groupby('team'):
        td = team_data.sort_values(by=['season', 'week']).copy()
        td = compute_causal_damped_ewm(td, ['adj_off_epa', 'adj_def_epa'], config.ROLLING_WINDOW, adj_anchors, decay=0.35)
        pass2_list.append(td)
    stats_final = pd.concat(pass2_list)

    all_team_cols = raw_cols + ['adj_off_epa', 'adj_def_epa']
    rolling_cols = [f'rolling_{c}' for c in all_team_cols]
    final_team_stats = stats_final[['game_id', 'team'] + rolling_cols].copy()

    # Save Current Live Team Ratings for Projections
    completed_ids = set(schedules[schedules['home_score'].notnull()]['game_id'])
    upcoming = schedules[schedules['home_score'].isna()]
    target_season = int(upcoming['season'].max()) if len(upcoming) > 0 else int(schedules['season'].max())

    all_anchors = {int(y): {**anchors_by_season[int(y)], **adj_anchors[int(y)]} for y in all_seasons}
    all_anchors[target_season] = all_anchors.get(target_season, all_anchors[max(all_anchors.keys())])

    live_rows = []
    for team, td in stats_final[stats_final['game_id'].isin(completed_ids)].groupby('team'):
        td = td.sort_values(by=['season', 'week']).copy()
        dummy = pd.DataFrame([{'team': team, 'season': target_season, 'week': 99, **{c: np.nan for c in all_team_cols}}])
        td_full = pd.concat([td[['team', 'season', 'week'] + all_team_cols], dummy], ignore_index=True)
        td_full = compute_causal_damped_ewm(td_full, all_team_cols, config.ROLLING_WINDOW, all_anchors, decay=0.35)
        last = td_full.iloc[-1]
        live_rows.append({'team': team, **{f'rolling_{c}': last[f'rolling_{c}'] for c in all_team_cols}})
    pd.DataFrame(live_rows).to_csv(os.path.join(config.DATA_DIR, 'current_team_ratings.csv'), index=False)

    # Strictly Causal Backup QB Baseline Per Season (Fixes 2022 Boundary Leak)
    if 'qb_key' not in qb_stats.columns:
        qb_stats['qb_key'] = qb_stats['starter_qb'].apply(config.normalize_qb)

    baseline_by_season = {}
    for y in all_seasons:
        prior_qbs = qb_stats[(qb_stats['season'] < y) & (qb_stats['season'].isin(config.DATA_YEARS))]
        if len(prior_qbs) > 0 and len(prior_qbs['starter_epa'].dropna()) > 0:
            baseline_by_season[int(y)] = float(prior_qbs['starter_epa'].quantile(0.20))
        else:
            baseline_by_season[int(y)] = float(qb_stats[qb_stats['season'] == y]['starter_epa'].quantile(0.20))

    latest_qb_baseline = baseline_by_season[max(baseline_by_season.keys())]
    with open(os.path.join(config.MODEL_DIR, 'qb_baseline.pkl'), 'wb') as f:
        pickle.dump(latest_qb_baseline, f)

    # Strictly Causal QB EWMA
    rolling_qb_list, live_qb_rows = [], []
    alpha_qb = 2.0 / (10.0 + 1.0)
    for qk, qb_data in qb_stats.groupby('qb_key'):
        qd = qb_data.sort_values(by=['season', 'week']).copy()
        prior_epas, ewm_val, cum_snaps = [], np.nan, 0
        for _, r in qd.iterrows():
            current_fallback = baseline_by_season.get(int(r['season']), latest_qb_baseline)
            prior_epas.append(ewm_val if (cum_snaps >= 30 and pd.notnull(ewm_val)) else current_fallback)
            if r['game_id'] in completed_ids:
                ewm_val = r['starter_epa'] if pd.isna(ewm_val) else (alpha_qb * r['starter_epa'] + (1.0 - alpha_qb) * ewm_val)
                cum_snaps += int(r.get('starter_dropbacks', 30))
        qd['rolling_qb_epa'] = prior_epas
        rolling_qb_list.append(qd)

        live_epa = ewm_val if (cum_snaps >= 30 and pd.notnull(ewm_val)) else latest_qb_baseline
        live_qb_rows.append({'qb_key': qk, 'rolling_qb_epa': live_epa, 'career_snaps': cum_snaps})

    pd.DataFrame(live_qb_rows).to_csv(os.path.join(config.DATA_DIR, 'current_qb_ratings.csv'), index=False)

    final_qb_stats = pd.concat(rolling_qb_list)[['game_id', 'team', 'rolling_qb_epa']].copy()
    full_game_team = pd.merge(final_team_stats, final_qb_stats, on=['game_id', 'team'], how='left')
    full_game_team['rolling_qb_epa'] = full_game_team['rolling_qb_epa'].fillna(latest_qb_baseline)

    all_features = rolling_cols + ['rolling_qb_epa']
    model_data = pd.merge(
        schedules, full_game_team, left_on=['game_id', 'home_team'], right_on=['game_id', 'team'], how='inner'
    ).drop(columns=['team']).rename(columns={col: f"home_{col}" for col in all_features})

    model_data = pd.merge(
        model_data, full_game_team, left_on=['game_id', 'away_team'], right_on=['game_id', 'team'], how='inner'
    ).drop(columns=['team']).rename(columns={col: f"away_{col}" for col in all_features})

    model_data = model_data.dropna(subset=[f"home_{c}" for c in rolling_cols] + [f"away_{c}" for c in rolling_cols])
    out_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    model_data.to_csv(out_path, index=False)
    print(f"Success! v3.2 Causal features saved: {out_path} ({len(model_data)} games)")

if __name__ == "__main__":
    build_features()
