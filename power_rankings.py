import pandas as pd
import os
import config
from live_rosters import get_live_starters

def generate_power_rankings():
    print("Generating Causal v3.1 Opponent-Adjusted Power Rankings...")
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    ratings_path = os.path.join(config.DATA_DIR, 'current_team_ratings.csv')

    schedules = pd.read_csv(sched_path)
    ratings_df = pd.read_csv(ratings_path)
    live_starters = get_live_starters(schedules)

    current_season = int(schedules['season'].max())
    rank_df = pd.DataFrame({
        'team': ratings_df['team'],
        'qb': ratings_df['team'].map(live_starters).fillna(''),
        'net_epa': ratings_df['rolling_adj_off_epa'] - ratings_df['rolling_adj_def_epa'],
        'off_epa': ratings_df['rolling_adj_off_epa'],
        'def_epa': ratings_df['rolling_adj_def_epa'],
        'pace': ratings_df['rolling_off_snaps'],
        'explosive_pct': ratings_df['rolling_off_explosive_rate'] * 100.0
    }).sort_values(by='net_epa', ascending=False).reset_index(drop=True)
    rank_df['rank'] = rank_df.index + 1

    rank_df.to_csv(os.path.join(config.DATA_DIR, 'latest_power_rankings.csv'), index=False)

    report_path = os.path.join(config.REPORTS_DIR, 'power_rankings.md')
    report = f"# 📊 {current_season} Causal Opponent-Adjusted Power Rankings (v3.1)\n\n"
    report += "*Ranked strictly by pre-game causal EWMA Opponent-Adjusted Net Efficiency (`Adj Off EPA - Adj Def EPA`).*\n\n"
    report += "| Rank | Team (Live QB) | Adj Net EPA | Adj Off | Adj Def | Pace | Explosive % |\n"
    report += "|:----:|----------------|:-----------:|:-------:|:-------:|:----:|:-----------:|\n"

    for _, r in rank_df.iterrows():
        team_str = f"**{r['team']}** ({r['qb']})" if r['qb'] else f"**{r['team']}**"
        report += f"| {r['rank']} | {team_str} | {r['net_epa']:+.3f} | {r['off_epa']:+.3f} | {r['def_epa']:+.3f} | {r['pace']:.1f} | {r['explosive_pct']:.1f}% |\n"

    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Causal v3.1 Power Rankings saved to {report_path}")

if __name__ == "__main__":
    generate_power_rankings()
