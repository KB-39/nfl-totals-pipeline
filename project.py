import pandas as pd
import numpy as np
import os
import pickle
from scipy.stats import norm
import config
from live_rosters import get_live_starters

def generate_projections():
    print("Generating v3.0 Ensemble Totals (Live Synced QBs + Opponent-Adjusted EPA)...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    ratings_path = os.path.join(config.DATA_DIR, 'current_team_ratings.csv')
    qb_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    model_path = os.path.join(config.MODEL_DIR, 'ridge_model.pkl')
    std_path = os.path.join(config.MODEL_DIR, 'total_std.pkl')
    base_path = os.path.join(config.MODEL_DIR, 'qb_baseline.pkl')

    if not os.path.exists(model_path) or not os.path.exists(std_path):
        import model as totals_model
        totals_model.train_and_evaluate()

    schedules = pd.read_csv(sched_path)
    current_df = pd.read_csv(ratings_path)
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(std_path, 'rb') as f:
        total_std = float(pickle.load(f))
    with open(base_path, 'rb') as f:
        backup_qb_baseline = pickle.load(f)

    upcoming_games = schedules[schedules['home_score'].isna()].copy()
    if len(upcoming_games) == 0:
        upcoming_games = schedules.tail(16).copy()

    # Environment & Rest
    if 'roof' in upcoming_games.columns:
        upcoming_games['is_dome'] = upcoming_games['roof'].fillna('').str.lower().isin(['dome', 'closed']).astype(int)
    else:
        upcoming_games['is_dome'] = 0

    if 'wind' in upcoming_games.columns:
        upcoming_games['wind'] = pd.to_numeric(upcoming_games['wind'], errors='coerce')
        upcoming_games.loc[upcoming_games['is_dome'] == 1, 'wind'] = 0.0
        upcoming_games['wind'] = upcoming_games['wind'].fillna(5.0)
    else:
        upcoming_games['wind'] = 0.0

    for col in ['home_rest', 'away_rest']:
        if col in upcoming_games.columns:
            upcoming_games[col] = pd.to_numeric(upcoming_games[col], errors='coerce').fillna(7.0).clip(3.0, 14.0)
        else:
            upcoming_games[col] = 7.0

    # Live Auto-Synced QB Lookup
    live_starters = get_live_starters(schedules)
    completed_ids = set(schedules[schedules['home_score'].notnull()]['game_id'])
    game_info = schedules[['game_id', 'season', 'week']].copy()

    qb_stats = pd.read_csv(qb_path)
    qb_stats = pd.merge(qb_stats[qb_stats['game_id'].isin(completed_ids)], game_info, on='game_id', how='left').sort_values(by=['season', 'week'])
    if 'qb_key' not in qb_stats.columns:
        qb_stats['qb_key'] = qb_stats['starter_qb'].apply(config.normalize_qb)

    qb_career_snaps = qb_stats.groupby('qb_key')['starter_dropbacks'].sum().to_dict()
    qb_ewm_epa = {
        qk: qd.sort_values(by=['season', 'week'])['starter_epa'].ewm(span=10, min_periods=1).mean().iloc[-1]
        for qk, qd in qb_stats.groupby('qb_key')
    }

    current_df['starter_qb'] = current_df['team'].map(live_starters).fillna('Unknown')
    qb_ratings, qb_labels = [], []
    for _, row in current_df.iterrows():
        disp_name = row['starter_qb']
        qkey = config.normalize_qb(disp_name)
        if qb_career_snaps.get(qkey, 0) < 30 or qkey not in qb_ewm_epa:
            qb_ratings.append(backup_qb_baseline)
            qb_labels.append(f"{disp_name} (DEBUT)")
        else:
            qb_ratings.append(qb_ewm_epa[qkey])
            qb_labels.append(disp_name)

    current_df['rolling_qb_epa'] = qb_ratings
    current_df['qb_display'] = qb_labels

    rolling_cols = [c for c in current_df.columns if c.startswith('rolling_')]

    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"home_{col}" for col in rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'home_qb_display'})

    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"away_{col}" for col in rolling_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'away_qb_display'})

    default_features = [f"home_{c}" for c in rolling_cols] + [f"away_{c}" for c in rolling_cols] + ['is_dome', 'wind', 'home_rest', 'away_rest']
    model_features = list(getattr(model, 'feature_names_in_', default_features))
    proj_data['projected_fair_total'] = model.predict(proj_data[model_features])

    if 'total_line' in proj_data.columns:
        proj_data['market_diff'] = proj_data['projected_fair_total'] - proj_data['total_line']
        valid_mask = proj_data['total_line'].notnull()
        proj_data['prob_over_market'] = np.nan
        proj_data['prob_under_market'] = np.nan
        if valid_mask.any():
            diffs = proj_data.loc[valid_mask, 'market_diff'].values
            p_over = norm.cdf(diffs / (2.0 * total_std))
            proj_data.loc[valid_mask, 'prob_over_market'] = p_over
            proj_data.loc[valid_mask, 'prob_under_market'] = 1.0 - p_over
    else:
        proj_data['total_line'] = np.nan
        proj_data['market_diff'] = np.nan
        proj_data['prob_over_market'] = np.nan
        proj_data['prob_under_market'] = np.nan

    output_cols = [
        'game_id', 'season', 'week', 'away_team', 'home_team', 
        'away_qb_display', 'home_qb_display',
        'total_line', 'projected_fair_total', 'market_diff',
        'prob_over_market', 'prob_under_market'
    ]
    final_projections = proj_data[output_cols].round(4)
    out_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    final_projections.to_csv(out_path, index=False)
    print(f"Success! v3.0 Ensemble Totals saved to {out_path}")

if __name__ == "__main__":
    generate_projections()
