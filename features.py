import pandas as pd
import numpy as np
import os
import pickle
import config

def compute_causal_damped_ewm(team_df, cols, span, anchors_by_season, decay=0.35):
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

def build_causal_missing_snaps(schedules, snap_counts):
    """
    Computes strictly pre-game missing non-QB core starter snap shares per game,
    and exports current active core starters (for live Sunday ESPN/Sleeper injury matching).
    """
    if len(snap_counts) == 0:
        return pd.DataFrame(columns=['game_id', 'team', 'missing_off_snaps', 'missing_def_snaps']), pd.DataFrame(columns=['team', 'player', 'player_key', 'position', 'avg_off_pct', 'avg_def_pct'])

    snap_counts = snap_counts[snap_counts['position'].astype(str).str.upper() != 'QB'].copy()
    snap_counts['offense_pct'] = pd.to_numeric(snap_counts['offense_pct'], errors='coerce').fillna(0.0)
    snap_counts['defense_pct'] = pd.to_numeric(snap_counts['defense_pct'], errors='coerce').fillna(0.0)

    # Index snaps by (game_id, team)
    game_team_snaps = {}
    for (gid, team), grp in snap_counts.groupby(['game_id', 'team']):
        game_team_snaps[(gid, team)] = {
            r['player_key']: (float(r['offense_pct']), float(r['defense_pct']), str(r['player']), str(r['position']))
            for _, r in grp.iterrows() if pd.notnull(r['player_key']) and r['player_key'] != ''
        }

    completed = schedules[schedules['home_score'].notnull()].sort_values(by=['season', 'week'])
    all_teams = sorted(set(completed['home_team']).union(set(completed['away_team'])))

    missing_records = []
    current_core_rows = []
    max_season = int(completed['season'].max())

    for team in all_teams:
        team_games = completed[(completed['home_team'] == team) | (completed['away_team'] == team)].sort_values(by=['season', 'week'])
        recent_4 = []  # list of game dicts within current season
        prev_season = None

        for _, g in team_games.iterrows():
            gid, ssn = g['game_id'], int(g['season'])
            if prev_season is not None and ssn != prev_season:
                recent_4 = []  # Reset across offseasons so free agency doesn't count as injuries

            g_snaps = game_team_snaps.get((gid, team))
            miss_off, miss_def = 0.0, 0.0

            if g_snaps is not None and len(recent_4) >= 2:
                # Aggregate prior 4-game usage for non-QB players
                p_hist = {}
                for past_dict in recent_4:
                    for pk, (opct, dpct, pname, ppos) in past_dict.items():
                        p_hist.setdefault(pk, []).append((opct, dpct))

                for pk, vals in p_hist.items():
                    if len(vals) >= 2:
                        avg_o = float(np.mean([v[0] for v in vals]))
                        avg_d = float(np.mean([v[1] for v in vals]))
                        curr_o, curr_d = g_snaps.get(pk, (0.0, 0.0, '', ''))[:2]
                        if avg_o >= 0.55 and curr_o == 0.0:
                            miss_off += avg_o
                        if avg_d >= 0.55 and curr_d == 0.0:
                            miss_def += avg_d

            missing_records.append({'game_id': gid, 'team': team, 'missing_off_snaps': miss_off, 'missing_def_snaps': miss_def})
            if g_snaps is not None:
                recent_4.append(g_snaps)
                if len(recent_4) > 4:
                    recent_4.pop(0)
            prev_season = ssn

        # Export current core starters from team's latest 4 completed games
        if prev_season == max_season and len(recent_4) >= 2:
            p_curr = {}
            for past_dict in recent_4:
                for pk, (opct, dpct, pname, ppos) in past_dict.items():
                    p_curr.setdefault(pk, {'o': [], 'd': [], 'name': pname, 'pos': ppos})
                    p_curr[pk]['o'].append(opct)
                    p_curr[pk]['d'].append(dpct)
            for pk, info in p_curr.items():
                if len(info['o']) >= 2:
                    avg_o, avg_d = float(np.mean(info['o'])), float(np.mean(info['d']))
                    if avg_o >= 0.55 or avg_d >= 0.55:
                        current_core_rows.append({
                            'team': team, 'player': info['name'], 'player_key': pk,
                            'position': info['pos'], 'avg_off_pct': round(avg_o, 3), 'avg_def_pct': round(avg_d, 3)
                        })

    return pd.DataFrame(missing_records), pd.DataFrame(current_core_rows)

def build_features():
    print("Building v4.1 Features (Non-QB Injuries, Tempo, PROE, ST EPA, Wind x Pass)...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    snap_path = os.path.join(config.DATA_DIR, 'raw_snap_counts.csv')
    
    schedules = pd.read_csv(sched_path)
    stats = pd.read_csv(stats_path)
    qb_stats = pd.read_csv(qb_path)
    snap_counts = pd.read_csv(snap_path) if os.path.exists(snap_path) else pd.DataFrame()

    for cache_file in ['live_starters.json', 'live_weather.json', 'live_injuries_cache.json']:
        cp = os.path.join(config.DATA_DIR, cache_file)
        if os.path.exists(cp):
            os.remove(cp)

    # Stadium, Dome, Temp & Wind
    if 'roof' in schedules.columns:
        schedules['is_dome'] = schedules['roof'].fillna('').str.lower().isin(['dome', 'closed']).astype(int)
    else:
        schedules['is_dome'] = 0

    train_wind_med, train_temp_med = 6.0, 58.0
    if 'wind' in schedules.columns:
        schedules['wind'] = pd.to_numeric(schedules['wind'], errors='coerce')
        schedules.loc[schedules['is_dome'] == 1, 'wind'] = 0.0
        w_med = schedules[(schedules['season'].isin(config.TRAIN_YEARS)) & (schedules['is_dome'] == 0)]['wind'].median()
        if pd.notnull(w_med): train_wind_med = float(w_med)
        schedules['wind'] = schedules['wind'].fillna(train_wind_med)
    else:
        schedules['wind'] = 0.0

    if 'temp' in schedules.columns:
        schedules['temp'] = pd.to_numeric(schedules['temp'], errors='coerce')
        schedules.loc[schedules['is_dome'] == 1, 'temp'] = 70.0
        t_med = schedules[(schedules['season'].isin(config.TRAIN_YEARS)) & (schedules['is_dome'] == 0)]['temp'].median()
        if pd.notnull(t_med): train_temp_med = float(t_med)
        schedules['temp'] = schedules['temp'].fillna(train_temp_med)
    else:
        schedules['temp'] = 65.0

    with open(os.path.join(config.MODEL_DIR, 'wind_med.pkl'), 'wb') as f: pickle.dump(train_wind_med, f)
    with open(os.path.join(config.MODEL_DIR, 'temp_med.pkl'), 'wb') as f: pickle.dump(train_temp_med, f)

    schedules['div_game'] = pd.to_numeric(schedules.get('div_game', 0), errors='coerce').fillna(0).astype(int)
    for col in ['home_rest', 'away_rest']:
        schedules[col] = pd.to_numeric(schedules.get(col, 7.0), errors='coerce').fillna(7.0).clip(3.0, 14.0)
    schedules['rest_diff'] = schedules['home_rest'] - schedules['away_rest']

    game_info = schedules[['game_id', 'season', 'week', 'home_team', 'away_team']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='inner').sort_values(by=['season', 'week'])
    stats['opponent'] = np.where(stats['team'] == stats['home_team'], stats['away_team'], stats['home_team'])
    qb_stats = pd.merge(qb_stats, game_info[['game_id', 'season', 'week']], on='game_id', how='inner').sort_values(by=['season', 'week'])

    raw_cols = [
        'off_pass_epa', 'off_rush_epa', 'off_stable_epa',
        'off_snaps', 'off_sec_per_play', 'off_pass_oe', 'off_pass_rate',
        'off_explosive_rate', 'off_redzone_td_rate', 'st_epa',
        'def_pass_epa', 'def_rush_epa', 'def_stable_epa',
        'def_explosive_rate', 'def_redzone_td_rate'
    ]
    
    all_seasons = sorted(stats['season'].unique())
    anchors_by_season = {}
    for y in all_seasons:
        prior = stats[(stats['season'] < y) & (stats['season'].isin(config.DATA_YEARS))]
        if len(prior) == 0: prior = stats[stats['season'] == y]
        anchors_by_season[int(y)] = {c: float(prior[c].mean()) for c in raw_cols}

    pass1_list = []
    for _, team_data in stats.groupby('team'):
        td = team_data.sort_values(by=['season', 'week']).copy()
        td = compute_causal_damped_ewm(td, raw_cols, config.ROLLING_WINDOW, anchors_by_season, decay=0.35)
        pass1_list.append(td)
    stats_p1 = pd.concat(pass1_list).sort_values(by=['season', 'week'])

    # Pass 2: Causal Opponent Adjustments (Pass, Rush, and Turnover-Capped Stable EPA)
    opp_lookup = stats_p1[[
        'game_id', 'team', 'rolling_off_pass_epa', 'rolling_off_rush_epa', 'rolling_off_stable_epa',
        'rolling_def_pass_epa', 'rolling_def_rush_epa', 'rolling_def_stable_epa'
    ]].rename(columns={
        'team': 'opponent',
        'rolling_off_pass_epa': 'opp_pre_pass_off', 'rolling_off_rush_epa': 'opp_pre_rush_off', 'rolling_off_stable_epa': 'opp_pre_stab_off',
        'rolling_def_pass_epa': 'opp_pre_pass_def', 'rolling_def_rush_epa': 'opp_pre_rush_def', 'rolling_def_stable_epa': 'opp_pre_stab_def'
    })
    stats_adj = pd.merge(stats_p1, opp_lookup, on=['game_id', 'opponent'], how='left')
    for c, col_anc in [('opp_pre_pass_off', 'off_pass_epa'), ('opp_pre_rush_off', 'off_rush_epa'), ('opp_pre_stab_off', 'off_stable_epa'),
                       ('opp_pre_pass_def', 'def_pass_epa'), ('opp_pre_rush_def', 'def_rush_epa'), ('opp_pre_stab_def', 'def_stable_epa')]:
        stats_adj[c] = stats_adj[c].fillna(stats_adj['season'].map(lambda y: anchors_by_season[int(y)][col_anc]))

    stats_adj['adj_pass_off_epa'] = stats_adj['off_pass_epa'] - (stats_adj['opp_pre_pass_def'] - stats_adj['season'].map(lambda y: anchors_by_season[int(y)]['def_pass_epa']))
    stats_adj['adj_rush_off_epa'] = stats_adj['off_rush_epa'] - (stats_adj['opp_pre_rush_def'] - stats_adj['season'].map(lambda y: anchors_by_season[int(y)]['def_rush_epa']))
    stats_adj['adj_stable_off_epa'] = stats_adj['off_stable_epa'] - (stats_adj['opp_pre_stab_def'] - stats_adj['season'].map(lambda y: anchors_by_season[int(y)]['def_stable_epa']))

    stats_adj['adj_pass_def_epa'] = stats_adj['def_pass_epa'] - (stats_adj['opp_pre_pass_off'] - stats_adj['season'].map(lambda y: anchors_by_season[int(y)]['off_pass_epa']))
    stats_adj['adj_rush_def_epa'] = stats_adj['def_rush_epa'] - (stats_adj['opp_pre_rush_off'] - stats_adj['season'].map(lambda y: anchors_by_season[int(y)]['off_rush_epa']))
    stats_adj['adj_stable_def_epa'] = stats_adj['def_stable_epa'] - (stats_adj['opp_pre_stab_off'] - stats_adj['season'].map(lambda y: anchors_by_season[int(y)]['off_stable_epa']))

    adj_cols = ['adj_pass_off_epa', 'adj_rush_off_epa', 'adj_stable_off_epa', 'adj_pass_def_epa', 'adj_rush_def_epa', 'adj_stable_def_epa']
    adj_anchors = {
        int(y): {
            'adj_pass_off_epa': anchors_by_season[int(y)]['off_pass_epa'],
            'adj_rush_off_epa': anchors_by_season[int(y)]['off_rush_epa'],
            'adj_stable_off_epa': anchors_by_season[int(y)]['off_stable_epa'],
            'adj_pass_def_epa': anchors_by_season[int(y)]['def_pass_epa'],
            'adj_rush_def_epa': anchors_by_season[int(y)]['def_rush_epa'],
            'adj_stable_def_epa': anchors_by_season[int(y)]['def_stable_epa'],
        } for y in all_seasons
    }
    pass2_list = []
    for _, team_data in stats_adj.groupby('team'):
        td = team_data.sort_values(by=['season', 'week']).copy()
        td = compute_causal_damped_ewm(td, adj_cols, config.ROLLING_WINDOW, adj_anchors, decay=0.35)
        pass2_list.append(td)
    stats_final = pd.concat(pass2_list)

    model_team_cols = adj_cols + [
        'off_sec_per_play', 'off_pass_oe', 'off_pass_rate',
        'off_explosive_rate', 'off_redzone_td_rate', 'def_explosive_rate', 'def_redzone_td_rate', 'st_epa'
    ]
    rolling_cols = [f'rolling_{c}' for c in model_team_cols]
    final_team_stats = stats_final[['game_id', 'team'] + rolling_cols].copy()

    # Non-QB Missing Starter Snap Shares
    print("Calculating causal missing non-QB core starter snap shares...")
    missing_snaps_df, core_starters_df = build_causal_missing_snaps(schedules, snap_counts)
    core_starters_df.to_csv(os.path.join(config.DATA_DIR, 'current_core_starters.csv'), index=False)

    # QB Baseline & Causal QB EWMA + QB Delta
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

    completed_ids = set(schedules[schedules['home_score'].notnull()]['game_id'])
    rolling_qb_list, live_qb_rows = [], []
    alpha_qb = 2.0 / (10.0 + 1.0)
    for qk, qb_data in qb_stats.groupby('qb_key'):
        qd = qb_data.sort_values(by=['season', 'week']).copy()
        prior_epas, ewm_val, cum_snaps = [], np.nan, 0
        for _, r in qd.iterrows():
            fb = baseline_by_season.get(int(r['season']), latest_qb_baseline)
            prior_epas.append(ewm_val if (cum_snaps >= 30 and pd.notnull(ewm_val)) else fb)
            if r['game_id'] in completed_ids:
                ewm_val = r['starter_epa'] if pd.isna(ewm_val) else (alpha_qb * r['starter_epa'] + (1.0 - alpha_qb) * ewm_val)
                cum_snaps += int(r.get('starter_dropbacks', 30))
        qd['rolling_qb_epa'] = prior_epas
        rolling_qb_list.append(qd)
        live_qb_rows.append({'qb_key': qk, 'rolling_qb_epa': ewm_val if (cum_snaps >= 30 and pd.notnull(ewm_val)) else latest_qb_baseline, 'career_snaps': cum_snaps})
    pd.DataFrame(live_qb_rows).to_csv(os.path.join(config.DATA_DIR, 'current_qb_ratings.csv'), index=False)

    qb_all = pd.concat(rolling_qb_list).sort_values(by=['season', 'week'])
    team_qb_anc = {int(y): {'starter_epa': anchors_by_season[int(y)]['off_pass_epa']} for y in all_seasons}
    tqb_list = []
    for _, tqd in qb_all.groupby('team'):
        tqd = tqd.sort_values(by=['season', 'week']).copy()
        tqd = compute_causal_damped_ewm(tqd, ['starter_epa'], config.ROLLING_WINDOW, team_qb_anc, decay=0.35)
        tqd = tqd.rename(columns={'rolling_starter_epa': 'rolling_team_qb_epa'})
        tqb_list.append(tqd)
    qb_merged = pd.concat(tqb_list)
    qb_merged['rolling_team_qb_epa'] = qb_merged['rolling_team_qb_epa'].fillna(qb_merged['rolling_qb_epa'])
    qb_merged['rolling_qb_delta'] = qb_merged['rolling_qb_epa'] - qb_merged['rolling_team_qb_epa']

    final_qb_stats = qb_merged[['game_id', 'team', 'rolling_qb_epa', 'rolling_qb_delta']].copy()
    full_game_team = pd.merge(final_team_stats, final_qb_stats, on=['game_id', 'team'], how='left')
    full_game_team = pd.merge(full_game_team, missing_snaps_df, on=['game_id', 'team'], how='left')
    full_game_team['rolling_qb_epa'] = full_game_team['rolling_qb_epa'].fillna(latest_qb_baseline)
    full_game_team['rolling_qb_delta'] = full_game_team['rolling_qb_delta'].fillna(0.0)
    full_game_team['missing_off_snaps'] = full_game_team['missing_off_snaps'].fillna(0.0)
    full_game_team['missing_def_snaps'] = full_game_team['missing_def_snaps'].fillna(0.0)

    # Export Live Team Ratings (including off_snaps & summary EPA for Power Rankings)
    upcoming = schedules[schedules['home_score'].isna()]
    target_season = int(upcoming['season'].max()) if len(upcoming) > 0 else int(schedules['season'].max())
    live_cols = model_team_cols + ['off_snaps']
    all_anchors = {int(y): {**anchors_by_season[int(y)], **adj_anchors[int(y)], 'starter_epa': anchors_by_season[int(y)]['off_pass_epa']} for y in all_seasons}
    all_anchors[target_season] = all_anchors.get(target_season, all_anchors[max(all_anchors.keys())])

    live_tqb = {}
    for team, tqd in qb_all[qb_all['game_id'].isin(completed_ids)].groupby('team'):
        tqd = tqd.sort_values(by=['season', 'week']).copy()
        dummy = pd.DataFrame([{'team': team, 'season': target_season, 'week': 99, 'starter_epa': np.nan}])
        tqd_full = pd.concat([tqd[['team', 'season', 'week', 'starter_epa']], dummy], ignore_index=True)
        tqd_full = compute_causal_damped_ewm(tqd_full, ['starter_epa'], config.ROLLING_WINDOW, all_anchors, decay=0.35)
        live_tqb[team] = float(tqd_full.iloc[-1]['rolling_starter_epa'])

    live_rows = []
    for team, td in stats_final[stats_final['game_id'].isin(completed_ids)].groupby('team'):
        td = td.sort_values(by=['season', 'week']).copy()
        dummy = pd.DataFrame([{'team': team, 'season': target_season, 'week': 99, **{c: np.nan for c in live_cols}}])
        td_full = pd.concat([td[['team', 'season', 'week'] + live_cols], dummy], ignore_index=True)
        td_full = compute_causal_damped_ewm(td_full, live_cols, config.ROLLING_WINDOW, all_anchors, decay=0.35)
        last = td_full.iloc[-1]
        row_d = {'team': team, **{f'rolling_{c}': last[f'rolling_{c}'] for c in live_cols}}
        row_d['rolling_team_qb_epa'] = live_tqb.get(team, latest_qb_baseline)
        row_d['rolling_adj_off_epa'] = 0.65 * row_d['rolling_adj_pass_off_epa'] + 0.35 * row_d['rolling_adj_rush_off_epa']
        row_d['rolling_adj_def_epa'] = 0.65 * row_d['rolling_adj_pass_def_epa'] + 0.35 * row_d['rolling_adj_rush_def_epa']
        live_rows.append(row_d)
    pd.DataFrame(live_rows).to_csv(os.path.join(config.DATA_DIR, 'current_team_ratings.csv'), index=False)

    all_features = rolling_cols + ['rolling_qb_epa', 'rolling_qb_delta', 'missing_off_snaps', 'missing_def_snaps']
    model_data = pd.merge(
        schedules, full_game_team, left_on=['game_id', 'home_team'], right_on=['game_id', 'team'], how='inner'
    ).drop(columns=['team']).rename(columns={col: f"home_{col}" for col in all_features})

    model_data = pd.merge(
        model_data, full_game_team, left_on=['game_id', 'away_team'], right_on=['game_id', 'team'], how='inner'
    ).drop(columns=['team']).rename(columns={col: f"away_{col}" for col in all_features})

    # Physics interaction: Wind x Combined Pass Rate
    model_data['wind_x_pass'] = model_data['wind'] * (model_data['home_rolling_off_pass_rate'] + model_data['away_rolling_off_pass_rate'])

    model_data = model_data.dropna(subset=[f"home_{c}" for c in rolling_cols] + [f"away_{c}" for c in rolling_cols])
    out_path = os.path.join(config.DATA_DIR, 'modeling_features.csv')
    model_data.to_csv(out_path, index=False)
    print(f"Success! v4.1 features saved: {out_path} ({len(model_data)} games)")

if __name__ == "__main__":
    build_features()
