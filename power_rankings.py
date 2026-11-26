import pandas as pd
import os
import config
from live_rosters import get_live_starters

def generate_power_rankings():
    print("Generating v3.0 Opponent-Adjusted 2026 Power Rankings...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')

    schedules = pd.read_csv(sched_path)
    stats = pd.read_csv(stats_path)
    live_starters = get_live_starters(schedules)

    game_info = schedules[['game_id', 'season', 'week', 'home_team', 'away_team']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='left')

    current_season = int(stats['season'].max())
    stats_curr = stats[stats['season'] == current_season].sort_values(by=['week']).copy()
    stats_curr['opponent'] = np.where(stats_curr['team'] == stats_curr['home_team'], stats_curr['away_team'], stats_curr['home_team']) if 'np' in globals() else [
        r['away_team'] if r['team'] == r['home_team'] else r['home_team'] for _, r in stats_curr.iterrows()
    ]

    # Compute 2026 team baselines for opponent adjustment
    team_off_avg = stats_curr.groupby('team')['off_epa_per_play'].mean().to_dict()
    team_def_avg = stats_curr.groupby('team')['def_epa_per_play'].mean().to_dict()
    lg_off = stats_curr['off_epa_per_play'].mean()
    lg_def = stats_curr['def_epa_per_play'].mean()

    stats_curr['adj_off'] = stats_curr['off_epa_per_play'] - (stats_curr['opponent'].map(team_def_avg).fillna(lg_def) - lg_def)
    stats_curr['adj_def'] = stats_curr['def_epa_per_play'] - (stats_curr['opponent'].map(team_off_avg).fillna(lg_off) - lg_off)

    rankings = []
    for team, td in stats_curr.groupby('team'):
        td = td.sort_values(by='week')
        adj_off = td['adj_off'].ewm(span=config.ROLLING_WINDOW, min_periods=1).mean().iloc[-1]
        adj_def = td['adj_def'].ewm(span=config.ROLLING_WINDOW, min_periods=1).mean().iloc[-1]
        pace = td['off_snaps'].ewm(span=config.ROLLING_WINDOW, min_periods=1).mean().iloc[-1]
        exp_rate = td['off_explosive_rate'].ewm(span=config.ROLLING_WINDOW, min_periods=1).mean().iloc[-1]

        rankings.append({
            'team': team,
            'qb': live_starters.get(team, ''),
            'net_epa': adj_off - adj_def,
            'off_epa': adj_off,
            'def_epa': adj_def,
            'pace': pace,
            'explosive_pct': exp_rate * 100
        })

    rank_df = pd.DataFrame(rankings).sort_values(by='net_epa', ascending=False).reset_index(drop=True)
    rank_df['rank'] = rank_df.index + 1

    rank_df.to_csv(os.path.join(config.DATA_DIR, 'latest_power_rankings.csv'), index=False)

    report_path = os.path.join(config.REPORTS_DIR, 'power_rankings.md')
    report = f"# 📊 {current_season} Opponent-Adjusted NFL Power Rankings (v3.0)\n\n"
    report += "*Ranked by 2026 Garbage-Time Cleansed, Opponent-Adjusted, EWMA Net Efficiency (`Adj Off EPA - Adj Def EPA`).*\n\n"
    report += "| Rank | Team (Live QB) | Adj Net EPA | Adj Off | Adj Def | Pace | Explosive % |\n"
    report += "|:----:|----------------|:-----------:|:-------:|:-------:|:----:|:-----------:|\n"

    for _, r in rank_df.iterrows():
        team_str = f"**{r['team']}** ({r['qb']})" if r['qb'] else f"**{r['team']}**"
        report += f"| {r['rank']} | {team_str} | {r['net_epa']:+.3f} | {r['off_epa']:+.3f} | {r['def_epa']:+.3f} | {r['pace']:.1f} | {r['explosive_pct']:.1f}% |\n"

    with open(report_path, 'w') as f:
        f.write(report)
    print(f"v3.0 Opponent-Adjusted Power Rankings saved to {report_path}")

if __name__ == "__main__":
    generate_power_rankings()
