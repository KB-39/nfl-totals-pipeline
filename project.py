import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm
import config
from live_rosters import get_live_starters
from weather_api import fetch_live_weather

def generate_projections():
    print("Generating v4.0 Totals (Live Weather + Pass/Rush Splits + QB Delta)...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    ratings_path = os.path.join(config.DATA_DIR, 'current_team_ratings.csv')
    qb_ratings_path = os.path.join(config.DATA_DIR, 'current_qb_ratings.csv')
    model_path = os.path.join(config.MODEL_DIR, 'ridge_model.pkl')
    std_path = os.path.join(config.MODEL_DIR, 'total_std.pkl')
    base_path = os.path.join(config.MODEL_DIR, 'qb_baseline.pkl')
    wind_path = os.path.join(config.MODEL_DIR, 'wind_med.pkl')
    temp_path = os.path.join(config.MODEL_DIR, 'temp_med.pkl')

    if not os.path.exists(model_path) or not os.path.exists(std_path):
        import model as totals_model
        totals_model.train_and_evaluate()

    schedules = pd.read_csv(sched_path)
    current_df = pd.read_csv(ratings_path)
    qb_ratings_df = pd.read_csv(qb_ratings_path)
    with open(model_path, 'rb') as f: model = pickle.load(f)
    with open(std_path, 'rb') as f: total_std = float(pickle.load(f))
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

    # 1. Fetch Live Kickoff Weather Forecasts via Open-Meteo
    w_map = fetch_live_weather(upcoming_games, default_temp=train_temp_med, default_wind=train_wind_med)
    upcoming_games['is_dome'] = [int(w_map[g]['is_dome']) for g in upcoming_games['game_id']]
    upcoming_games['wind'] = [float(w_map[g]['wind']) for g in upcoming_games['game_id']]
    upcoming_games['temp'] = [float(w_map[g]['temp']) for g in upcoming_games['game_id']]
    upcoming_games['precip'] = [float(w_map[g]['precip']) for g in upcoming_games['game_id']]

    if 'div_game' in upcoming_games.columns:
        upcoming_games['div_game'] = pd.to_numeric(upcoming_games['div_game'], errors='coerce').fillna(0).astype(int)
    else:
        upcoming_games['div_game'] = 0

    for col in ['home_rest', 'away_rest']:
        if col in upcoming_games.columns:
            upcoming_games[col] = pd.to_numeric(upcoming_games[col], errors='coerce').fillna(7.0).clip(3.0, 14.0)
        else:
            upcoming_games[col] = 7.0

    # 2. Live 3-Layer Consensus QB Lookup + QB Delta Calculation
    live_starters = get_live_starters(schedules)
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

    # Drop helper columns before Home/Away merge
    helper_cols = [c for c in ['rolling_team_qb_epa', 'rolling_adj_off_epa', 'rolling_adj_def_epa'] if c in current_df.columns]
    if helper_cols:
        current_df = current_df.drop(columns=helper_cols)

    rolling_cols = [c for c in current_df.columns if c.startswith('rolling_')]

    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"home_{col}" for col in rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'home_qb_display', 'qb_snaps': 'home_qb_snaps'})

    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"away_{col}" for col in rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'away_qb_display', 'qb_snaps': 'away_qb_snaps'})

    model_features = list(model.feature_names_in_)
    missing = set(model_features) - set(proj_data.columns)
    assert not missing, f"Missing model features in project.py: {missing}"
    assert proj_data[model_features].isna().sum().sum() == 0, "NaN in inference features (project.py)"
    for c in model_features:
        assert proj_data[c].dtype.kind in "fi", f"Non-numeric feature {c}: {proj_data[c].dtype}"

    proj_data['projected_fair_total'] = model.predict(proj_data[model_features])

    if 'total_line' in proj_data.columns:
        proj_data['market_diff'] = proj_data['projected_fair_total'] - proj_data['total_line']
        valid_mask = proj_data['total_line'].notnull()
        proj_data['prob_over_market'] = np.nan
        proj_data['prob_under_market'] = np.nan
        if valid_mask.any():
            diffs = proj_data.loc[valid_mask, 'market_diff'].values
            p_over = norm.cdf(diffs / total_std)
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
    print(f"Success! v4.0 Totals saved to {out_path} (std={total_std:.2f})")

if __name__ == "__main__":
    generate_projections()
