import pandas as pd
import numpy as np
import os
from datetime import datetime, timezone, timedelta
import config

def generate_master_signals():
    print("Generating Mobile-Optimized Master Dashboard & Updating README.md...")
    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    
    totals_df = pd.read_csv(totals_path)
    spreads_df = pd.read_csv(spreads_path)

    # Target the Current Active Week
    current_week = int(spreads_df['week'].min())
    spreads_df = spreads_df[spreads_df['week'] == current_week].copy()
    totals_df = totals_df[totals_df['week'] == current_week].copy()

    # Merge safely
    cols_to_pull = [
        'game_id', 'total_line', 'projected_fair_total', 
        'market_diff', 'prob_over_market', 'prob_under_market'
    ]
    existing_pull = [c for c in cols_to_pull if c in totals_df.columns]
    overlap = [c for c in existing_pull if c in spreads_df.columns and c != 'game_id']
    spreads_clean = spreads_df.drop(columns=overlap)
    
    master_df = pd.merge(spreads_clean, totals_df[existing_pull], on='game_id', how='inner')
    master_df = master_df.sort_values(by=['win_probability'], ascending=False)

    # Timestamp (US Central Standard Time / Eastern Standard Time)
    cst_now = datetime.now(timezone(timedelta(hours=-6)))
    timestamp_str = cst_now.strftime("%a, %b %d, %Y • %I:%M %p CST")

    SPREAD_STRONG = 4.0
    SPREAD_LEAN = 2.0
    TOTAL_STRONG = 0.62
    TOTAL_LEAN = 0.53

    strong_actions = []
    lean_actions = []
    table_rows = []

    for _, row in master_df.iterrows():
        away = row['away_team']
        home = row['home_team']
        away_qb = row.get('away_qb_display', config.OFFICIAL_STARTERS.get(away, ''))
        home_qb = row.get('home_qb_display', config.OFFICIAL_STARTERS.get(home, ''))

        # Environment Badge
        if row.get('is_dome') == 1:
            env_badge = "🏟️ Dome"
        elif pd.notnull(row.get('wind')) and row.get('wind') >= 12:
            env_badge = f"💨 {int(round(row['wind']))}mph"
        else:
            env_badge = "🌤️"

        matchup = f"{away} ({away_qb}) @ {home} ({home_qb}) {env_badge}"
        score = f"{away} {row['proj_away_score']:.1f} - {row['proj_home_score']:.1f} {home}"
        winner = f"**{row['projected_winner']}** ({row['win_probability'] * 100:.0f}%)"

        # 1. SPREAD DECISION WITH CONFIDENCE TIERS
        spread_call = "⚪ PASS"
        spread_tier = None
        spread_note = None

        if pd.notnull(row.get('spread_line')) and pd.notnull(row.get('spread_diff')):
            diff = row['spread_diff']
            mkt_margin = row['spread_line']
            
            if mkt_margin > 0:
                mkt_home = f"{home} -{abs(mkt_margin):.1f}"
                mkt_away = f"{away} +{abs(mkt_margin):.1f}"
            elif mkt_margin < 0:
                mkt_home = f"{home} +{abs(mkt_margin):.1f}"
                mkt_away = f"{away} -{abs(mkt_margin):.1f}"
            else:
                mkt_home = f"{home} PK"
                mkt_away = f"{away} PK"

            abs_diff = abs(diff)
            if abs_diff >= SPREAD_LEAN:
                pick_str = mkt_home if diff >= SPREAD_LEAN else mkt_away
                icon = "🔥" if abs_diff >= SPREAD_STRONG else "👉"
                spread_tier = "STRONG" if abs_diff >= SPREAD_STRONG else "LEAN"
                spread_call = f"{icon} **{pick_str}** (+{abs_diff:.1f} edge)"
                spread_note = f"{icon} Spread: **{pick_str}** (+{abs_diff:.1f})"
            else:
                spread_call = f"⚪ PASS ({mkt_home})"
        else:
            spread_call = "⚪ PASS (No Line)"

        # 2. TOTAL DECISION WITH CONFIDENCE TIERS
        total_call = "⚪ PASS"
        total_tier = None
        total_note = None

        if pd.notnull(row.get('total_line')) and pd.notnull(row.get('prob_over_market')):
            t_line = row['total_line']
            p_over = row['prob_over_market']
            p_under = row['prob_under_market']

            if p_over >= TOTAL_LEAN or p_under >= TOTAL_LEAN:
                is_over = p_over >= p_under
                prob = p_over if is_over else p_under
                direction = "OVER" if is_over else "UNDER"
                icon = "🔥" if prob >= TOTAL_STRONG else "👉"
                total_tier = "STRONG" if prob >= TOTAL_STRONG else "LEAN"
                total_call = f"{icon} **{direction} {t_line:.1f}** ({prob * 100:.1f}%)"
                total_note = f"{icon} Total: **{direction} {t_line:.1f}** ({prob * 100:.1f}%)"
            else:
                total_call = f"⚪ PASS ({t_line:.1f})"
        else:
            total_call = "⚪ PASS (No Line)"

        # Sort into Strong vs Lean bullets
        if spread_note or total_note:
            notes = [n for n in [spread_note, total_note] if n]
            bullet = f"- **{away} @ {home}** ({env_badge}): {' | '.join(notes)}"
            if spread_tier == "STRONG" or total_tier == "STRONG":
                strong_actions.append(bullet)
            else:
                lean_actions.append(bullet)

        table_rows.append({
            'Matchup': matchup,
            'Projected Score': score,
            'Projected Winner': winner,
            'Spread Decision': spread_call,
            'Total Decision': total_call
        })

    # Build Master Dashboard Content
    dashboard = f"# 🏈 NFL Master Dashboard — Week {current_week}\n\n"
    dashboard += f"**Last Updated:** `{timestamp_str}`  \n"
    dashboard += "*20-Feature Syndicate Ridge Engine • Garbage-Time Cleansed • EWMA Recency-Weighted*\n\n"
    
    dashboard += "## 🔥 Strong Model Signals\n"
    if strong_actions:
        dashboard += "\n".join(strong_actions) + "\n\n"
    else:
        dashboard += "*No extreme outlier edges detected.*\n\n"

    dashboard += "## 👉 Moderate Leans\n"
    if lean_actions:
        dashboard += "\n".join(lean_actions) + "\n\n"
    else:
        dashboard += "*No moderate leans detected.*\n\n"

    dashboard += f"## 📊 Week {current_week} Full Slate\n\n"
    dashboard += "| Matchup (QBs & Weather) | Projected Score | Winner | Spread Decision | Total Decision |\n"
    dashboard += "|-------------------------|:---------------:|:------:|:---------------:|:--------------:|\n"
    for r in table_rows:
        dashboard += f"| {r['Matchup']} | {r['Projected Score']} | {r['Projected Winner']} | {r['Spread Decision']} | {r['Total Decision']} |\n"

    # 1. Save to reports/master_signals.md
    report_path = os.path.join(config.REPORTS_DIR, 'master_signals.md')
    with open(report_path, 'w') as f:
        f.write(dashboard)
    print(f"Master Dashboard written: {report_path}")

    # 2. Mirror Live Dashboard + Scorecard directly onto README.md (Zero-Tap iPhone Home Screen!)
    readme_content = dashboard + "\n---\n\n"
    scoring_path = os.path.join(config.REPORTS_DIR, 'forward_scoring.md')
    if os.path.exists(scoring_path):
        with open(scoring_path, 'r') as f:
            readme_content += f.read() + "\n---\n\n"

    readme_content += (
        "### ⚙️ Pipeline Rules & Architecture\n"
        "- **Pure Mathematics:** Zero sportsbook scraping, zero betting advice. All features strictly trailing (`shift(1)`) with zero look-ahead bias.\n"
        "- **Automation:** Runs daily at 5:00 AM EST & Sundays at 11:30 AM EST via GitHub Actions.\n"
    )

    with open("README.md", 'w') as f:
        f.write(readme_content)
    print("Front-page README.md updated successfully!")

if __name__ == "__main__":
    generate_master_signals()
