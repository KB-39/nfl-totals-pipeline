import pandas as pd
import os
import config

def generate_power_rankings():
    print("Generating 2026-Only Model Power Rankings (EWMA)...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    stats_path = os.path.join(config.DATA_DIR, 'raw_team_game_stats.csv')

    schedules = pd.read_csv(sched_path)
    stats = pd.read_csv(stats_path)

    game_info = schedules[['game_id', 'season', 'week']].copy()
    stats = pd.merge(stats, game_info, on='game_id', how='left')

    # FILTER STRICTLY TO THE CURRENT SEASON (No Multi-Year Inertia Bleed)
    current_season = int(stats['season'].max())
    stats = stats[stats['season'] == current_season].sort_values(by=['week']).copy()
    print(f"Calculating Power Rankings strictly for the {current_season} NFL Season...")

    rankings = []
    for team, team_data in stats.groupby('team'):
        team_data = team_data.sort_values(by='week')
        off_epa = team_data['off_epa_per_play'].ewm(span=config.ROLLING_WINDOW, min_periods=1).mean().iloc[-1]
        def_epa = team_data['def_epa_per_play'].ewm(span=config.ROLLING_WINDOW, min_periods=1).mean().iloc[-1]
        pace = team_data['off_snaps'].ewm(span=config.ROLLING_WINDOW, min_periods=1).mean().iloc[-1]
        exp_rate = team_data['off_explosive_rate'].ewm(span=config.ROLLING_WINDOW, min_periods=1).mean().iloc[-1]
        rz_rate = team_data['off_redzone_td_rate'].ewm(span=config.ROLLING_WINDOW, min_periods=1).mean().iloc[-1]

        # Net EPA = Offensive Efficiency minus Defensive Efficiency Allowed
        net_epa = off_epa - def_epa
        rankings.append({
            'team': team,
            'qb': config.OFFICIAL_STARTERS.get(team, ''),
            'net_epa': net_epa,
            'off_epa': off_epa,
            'def_epa': def_epa,
            'pace': pace,
            'explosive_pct': exp_rate * 100,
            'rz_td_pct': rz_rate * 100
        })

    rank_df = pd.DataFrame(rankings).sort_values(by='net_epa', ascending=False).reset_index(drop=True)
    rank_df['rank'] = rank_df.index + 1

    csv_path = os.path.join(config.DATA_DIR, 'latest_power_rankings.csv')
    rank_df.to_csv(csv_path, index=False)

    report_path = os.path.join(config.REPORTS_DIR, 'power_rankings.md')
    report = f"# 📊 {current_season} NFL Model Power Rankings\n\n"
    report += f"*Ranked strictly by {current_season} Garbage-Time Cleansed, EWMA Recency-Weighted Net Efficiency (`Offense EPA - Defense EPA`).*\n\n"
    report += "| Rank | Team (QB) | Net EPA | Off EPA | Def EPA | Pace (Snaps) | Explosive % |\n"
    report += "|:----:|-----------|:-------:|:-------:|:-------:|:------------:|:-----------:|\n"

    for _, r in rank_df.iterrows():
        team_str = f"**{r['team']}** ({r['qb']})" if r['qb'] else f"**{r['team']}**"
        report += (
            f"| {r['rank']} | {team_str} | {r['net_epa']:+.3f} | {r['off_epa']:+.3f} | "
            f"{r['def_epa']:+.3f} | {r['pace']:.1f} | {r['explosive_pct']:.1f}% |\n"
        )

    with open(report_path, 'w') as f:
        f.write(report)

    print(f"2026 Power Rankings saved to {report_path}")

if __name__ == "__main__":
    generate_power_rankings()
