import pandas as pd
import numpy as np
import os
import config
from live_rosters import get_live_starters, get_live_unavailable_players
from weather_api import fetch_live_weather
from espn_lines import fetch_espn_lines
from sim_engine import simulate_matchup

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
    print("Generating v5.2 Calibrated Drive-Level Monte Carlo Totals...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    ratings_path = os.path.join(config.DATA_DIR, 'current_team_ratings.csv')
    qb_ratings_path = os.path.join(config.DATA_DIR, 'current_qb_ratings.csv')
    core_path = os.path.join(config.DATA_DIR, 'current_core_starters.csv')

    schedules = pd.read_csv(sched_path)
    current_df = pd.read_csv(ratings_path)
    qb_ratings_df = pd.read_csv(qb_ratings_path)
    core_df = pd.read_csv(core_path) if os.path.exists(core_path) else pd.DataFrame()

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

    w_map = fetch_live_weather(upcoming_games)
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
        epa = float(qb_epa_map.get(qkey, 0.0))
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

    team_feat_cols = [c for c in current_df.columns if c.startswith('rolling_') or c.startswith('missing_')]

    proj_data = pd.merge(upcoming_games, current_df, left_on='home_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"home_{col}" for col in team_feat_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'home_qb_display', 'qb_snaps': 'home_qb_snaps'})

    proj_data = pd.merge(proj_data, current_df, left_on='away_team', right_on='team', how='inner').drop(columns=['team'])
    proj_data = proj_data.rename(columns={col: f"away_{col}" for col in team_feat_cols})
    proj_data = proj_data.rename(columns={'qb_display': 'away_qb_display', 'qb_snaps': 'away_qb_snaps'})

    fair_totals = []
    p_overs = []
    p_unders = []
    mkt_diffs = []

    print(f"Simulating 10,000 possession-level games for {len(proj_data)} matchups...")
    for _, row in proj_data.iterrows():
        sim_res = simulate_matchup(row)
        sim_tot = sim_res['sim_total_mean']
        sim_arr = sim_res['sim_totals_array']

        fair_totals.append(sim_tot)
        t_line = row.get('total_line')

        if pd.notnull(t_line):
            t_val = float(t_line)
            diff = sim_tot - t_val

            raw_over = float(np.mean(sim_arr > t_val) + 0.5 * np.mean(sim_arr == t_val))

            # Directional alignment: enforce that model point edge and cover probability agree
            if diff > 0.05:
                over_pct = max(raw_over, 0.501)
            elif diff < -0.05:
                over_pct = min(raw_over, 0.499)
            else:
                over_pct = raw_over

            under_pct = 1.0 - over_pct
            p_overs.append(over_pct)
            p_unders.append(under_pct)
            mkt_diffs.append(diff)
        else:
            p_overs.append(np.nan)
            p_unders.append(np.nan)
            mkt_diffs.append(np.nan)

    proj_data['projected_fair_total'] = fair_totals
    proj_data['market_diff'] = mkt_diffs
    proj_data['prob_over_market'] = p_overs
    proj_data['prob_under_market'] = p_unders

    final_projections = proj_data[output_cols].round(4)
    out_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    final_projections.to_csv(out_path, index=False)
    print(f"Success! v5.2 Calibrated Totals saved to {out_path}")

if __name__ == "__main__":
    generate_projections()
