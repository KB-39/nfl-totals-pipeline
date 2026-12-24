import pandas as pd
import numpy as np
import os
import pickle
import config
from live_rosters import get_live_starters, get_live_unavailable_players
from weather_api import fetch_live_weather
from espn_lines import fetch_espn_lines

def compute_live_missing_snaps(core_df, unavail_set):
    miss_off, miss_def, labels = {}, {}, {}
    if len(core_df) == 0:
        return miss_off, miss_def, labels
    for team, grp in core_df.groupby('team'):
        mo, md, out_names = 0.0, 0.0, []
        for _, r in grp.iterrows():
            pk = str(r['player_key'])
            if f"{team}|{pk}" in unavail_set:
                ao, ad = float(r['avg_off_pct']), float(r['avg_def_pct'])
                if ao >= 0.55: mo += ao
                if ad >= 0.55: md += ad
                out_names.append(f"{r['player']}({r['position']})")
        miss_off[team] = mo
        miss_def[team] = md
        if out_names:
            labels[team] = ", ".join(out_names[:4])
    return miss_off, miss_def, labels

def generate_projections():
    print("Generating v5.0 Empirically Calibrated Totals with ESPN Live Odds...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    ratings_path = os.path.join(config.DATA_DIR, 'current_team_ratings.csv')
    qb_ratings_path = os.path.join(config.DATA_DIR, 'current_qb_ratings.csv')
    core_path = os.path.join(config.DATA_DIR, 'current_core_starters.csv')
    model_path = os.path.join(config.MODEL_DIR, 'ridge_model.pkl')
    mkt_reg_path = os.path.join(config.MODEL_DIR, 'tot_mkt_reg.pkl')
    cal_path = os.path.join(config.MODEL_DIR, 'tot_prob_cal.pkl')
    base_path = os.path.join(config.MODEL_DIR, 'qb_baseline.pkl')
    wind_path = os.path.join(config.MODEL_DIR, 'wind_med.pkl')
    temp_path = os.path.join(config.MODEL_DIR, 'temp_med.pkl')

    if not os.path.exists(model_path) or not os.path.exists(mkt_reg_path) or not os.path.exists(cal_path):
        import model as totals_model
        totals_model.train_and_evaluate()

    schedules = pd.read_csv(sched_path)
    current_df = pd.read_csv(ratings_path)
    qb_ratings_df = pd.read_csv(qb_ratings_path)
    core_df = pd.read_csv(core_path) if os.path.exists(core_path) else pd.DataFrame()
    with open(model_path, 'rb') as f: model = pickle.load(f)
    with open(mkt_reg_path, 'rb') as f: tot_mkt_reg = pickle.load(f)
    with open(cal_path, 'rb') as f: tot_prob_cal = pickle.load(f)
    with open(base_path, 'rb') as f: backup_qb_baseline = float(pickle.load(f))
    with open(wind_path, 'rb') as f: train_wind_med = float(pickle.load(f))
    with open(temp_path, 'rb') as f: train_temp_med = float(pickle.load(f))

    output_cols = [
        'game_id', 'season', 'week', 'away_team', 'home_team', 
        'away_qb_display', 'home_qb_display', 'away_qb_snaps', 'home_qb_snaps',
        'total_line', 'projected_fair_total', 'market_diff',
        'prob_over_market', 'prob_under_market'
    ]

    upcoming_games = schedules[schedules['home_score'].isna()].copy()
    if len(upcoming_games) == 0:
        print("No unplayed games remaining. Saving empty projections CSV.")
        pd.DataFrame(columns=output_cols).to_csv(os.path.join(config.DATA_DIR, 'latest_projections.csv'), index=False)
        return

    espn_odds = fetch_espn_lines()
    if len(espn_odds) > 0 and 'espn_total' in espn_odds.columns:
        upcoming_games = pd.merge(upcoming_games, espn_odds[['home_team', 'away_team', 'espn_total']], on=['home_team', 'away_team'], how='left')
        upcoming_games['total_line'] = upcoming_games['espn_total'].fillna(upcoming_games['total_line'])
        upcoming_games = upcoming_games.drop(columns=['espn_total'])

    w_map = fetch_live_weather(upcoming_games, default_temp=train_temp_med, default_wind=train_wind_med)
    upcoming_games['is_dome'] = [int(w_map[g]['is_dome']) for g in upcoming_games['game_id']]
    upcoming_games['wind'] = [float(w_map[g]['wind']) for g in upcoming_games['game_id']]
    upcoming_games['temp'] = [float(w_map[g]['temp']) for g in upcoming_games['game_id']]
    upcoming_games['precip'] = [float(w_map[g]['precip']) for g in upcoming_games['game_id']]
    upcoming_games['div_game'] = pd.to_numeric(upcoming_games.get('div_game', 0), errors='coerce').fillna(0).astype(int)
    for col in ['home_rest', 'away_rest']:
        upcoming_games[col] = pd.to_numeric(upcoming_games.get(col, 7.0), errors='coerce').fillna(7.0).clip(3.0, 14.0)

    live_starters = get_live_starters(schedules)
    unavail_set = get_live_unavailable_players()
    miss_off_map, miss_def_map, _ = compute_live_missing_snaps(core_df, unavail_set)

    qb_epa_map = dict(zip(qb_ratings_df['qb_key'], qb_ratings_df['rolling_qb_epa']))
    qb_snaps_map = dict(zip(qb_ratings_df['qb_key'], qb_ratings_df['career_snaps']))

    current_df['starter_qb'] = current_df['team'].map(live_starters).fillna('Unknown')
    qb_ratings, qb_deltas, qb_labels, qb_snaps = [], [], [], []
    for _, row in current_df.iterrows():
        disp_name = row['starter_qb']
        qkey = config.normalize_qb(disp_name)
        snaps = int(qb_snaps_map.get(qkey, 0))
        epa = float(qb_epa_map.get(qkey, backup_qb_baseline))
        team_qb_base = float(row.get('rolling_team_qb_epa', epa))
        if pd.isna(team_qb_base): team_qb_base = epa
        qb_ratings.append(epa)
        qb_deltas.append(epa - team_qb_base)
        qb_snaps.append(snaps)
        qb_labels.append(f"{disp_name} (Low Snaps)" if snaps < 30 else disp_name)

    current_df['rolling_qb_epa'] = qb_ratings
    current_df['rolling_qb_delta'] = qb_deltas
    current_df['qb_display'] = qb_labels
    current_df['qb_snaps'] = qb_snaps
    current_df['missing_off_snaps'] = current_df['team'].map(miss_off_map).fillna(0.0)
    current_df['missing_def_snaps'] = current_df['team'].map(miss_def_map).fillna(0.0)

    helper_cols = [c for c in ['rolling_off_snaps', 'rolling_team_qb_epa', 'rolling_adj_off_epa', 'rolling_adj_def_epa'] if c in current_df.columns]
    if helper_cols:
        current_df = current_df.drop(columns=helper_cols)

    team_feat_cols = [c for c in current_df.columns if c.startswith('rolling_') or c.startswith('missing_')]

    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"home_{col}" for col in team_feat_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'home_qb_display', 'qb_snaps': 'home_qb_snaps'})

    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"away_{col}" for col in team_feat_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'away_qb_display', 'qb_snaps': 'away_qb_snaps'})

    proj_data['wind_x_pass'] = proj_data['wind'] * (proj_data['home_rolling_off_pass_rate'] + proj_data['away_rolling_off_pass_rate'])

    model_features = list(model.feature_names_in_)
    missing = set(model_features) - set(proj_data.columns)
    assert not missing, f"Missing model features in project.py: {missing}"
    assert proj_data[model_features].isna().sum().sum() == 0, "NaN in inference features (project.py)"
    for c in model_features:
        assert proj_data[c].dtype.kind in "fi", f"Non-numeric feature {c}: {proj_data[c].dtype}"

    proj_data['projected_fair_total'] = model.predict(proj_data[model_features])

    if 'total_line' in proj_data.columns:
        valid_mask = proj_data['total_line'].notnull()
        proj_data['market_diff'] = np.nan
        proj_data['prob_over_market'] = np.nan
        proj_data['prob_under_market'] = np.nan
        if valid_mask.any():
            tl_vals = proj_data.loc[valid_mask, 'total_line'].values
            ft_vals = proj_data.loc[valid_mask, 'projected_fair_total'].values
            ortho_eb = ft_vals - tot_mkt_reg.predict(tl_vals.reshape(-1, 1))
            slope_c1 = max(float(tot_mkt_reg.coef_[0]), 0.70)
            equiv_diff = ortho_eb / slope_c1
            proj_data.loc[valid_mask, 'market_diff'] = equiv_diff

            cal_slope = float(tot_prob_cal.coef_[0][0])
            if cal_slope > 0.0:
                p_over = tot_prob_cal.predict_proba(ortho_eb.reshape(-1, 1))[:, 1]
            else:
                p_over = np.full(len(ortho_eb), 0.50)

            proj_data.loc[valid_mask, 'prob_over_market'] = p_over
            proj_data.loc[valid_mask, 'prob_under_market'] = 1.0 - p_over
    else:
        proj_data['total_line'] = np.nan
        proj_data['market_diff'] = np.nan
        proj_data['prob_over_market'] = np.nan
        proj_data['prob_under_market'] = np.nan

    final_projections = proj_data[output_cols].round(4)
    out_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    final_projections.to_csv(out_path, index=False)
    print(f"Success! v5.0 Calibrated Totals saved to {out_path}")

if __name__ == "__main__":
    generate_projections()
