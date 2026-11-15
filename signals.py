import pandas as pd
import numpy as np
import os
import config

def generate_master_signals():
    print("Generating Unified Master Dashboard (Spreads + Totals)...")
    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    
    try:
        totals_df = pd.read_csv(totals_path)
        spreads_df = pd.read_csv(spreads_path)
    except FileNotFoundError:
        print("Projection files not found. Ensure models have run first.")
        return

    # Merge Totals and Spreads on game_id
    merge_cols = [
        'game_id', 'total_line', 'projected_fair_total', 
        'market_diff', 'prob_over_market', 'prob_under_market'
    ]
    # Keep only columns that exist
    merge_cols = [c for c in merge_cols if c in totals_df.columns]
    
    master_df = pd.merge(
        spreads_df, 
        totals_df[merge_cols], 
        on='game_id', 
        how='inner'
    )

    # Sort chronologically by week, then by win probability
    master_df = master_df.sort_values(by=['week', 'win_probability'], ascending=[True, False])

    # Thresholds for clear mathematical calls
    SPREAD_EDGE_THRESHOLD = 2.0  # Must beat market spread by >= 2.0 points
    TOTAL_PROB_THRESHOLD = 0.53  # Must have >= 53% probability on Total

    action_list = []
    table_rows = []

    for _, row in master_df.iterrows():
        week_val = int(row['week']) if pd.notnull(row['week']) else 0
        away = row['away_team']
        home = row['home_team']
        matchup = f"{away} @ {home}"
        
        # Projected Score & Winner
        score = f"{away} {row['proj_away_score']:.1f} - {row['proj_home_score']:.1f} {home}"
        winner = f"**{row['projected_winner']}** ({row['win_probability'] * 100:.0f}%)"

        # -------------------------------------------------------------
        # 1. SPREAD DECISION (Clear Plain English)
        # -------------------------------------------------------------
        spread_call = "⚪ PASS"
        spread_action_note = None

        if pd.notnull(row.get('spread_line')) and pd.notnull(row.get('spread_diff')):
            diff = row['spread_diff']
            mkt_margin = row['spread_line']
            
            # Format the actual spread line for display
            if mkt_margin > 0:
                mkt_str = f"{home} -{abs(mkt_margin):.1f}"
                away_str = f"{away} +{abs(mkt_margin):.1f}"
            elif mkt_margin < 0:
                mkt_str = f"{away} -{abs(mkt_margin):.1f}"
                away_str = f"{home} +{abs(mkt_margin):.1f}"
            else:
                mkt_str = "PK"
                away_str = "PK"

            if diff >= SPREAD_EDGE_THRESHOLD:
                # Model likes Home team
                pick_team = home if mkt_margin > 0 else away_str
                spread_call = f"👉 **{home}** (+{diff:.1f} edge)"
                spread_action_note = f"**{home}** (Spread Line: {mkt_str})"
            elif diff <= -SPREAD_EDGE_THRESHOLD:
                # Model likes Away team
                spread_call = f"👉 **{away}** (+{-diff:.1f} edge)"
                spread_action_note = f"**{away}** (Spread Line: {away_str})"
            else:
                spread_call = f"⚪ PASS ({mkt_str})"
        else:
            spread_call = "⚪ PASS (No Line)"

        # -------------------------------------------------------------
        # 2. TOTAL DECISION (Clear Plain English)
        # -------------------------------------------------------------
        total_call = "⚪ PASS"
        total_action_note = None

        if pd.notnull(row.get('total_line')) and pd.notnull(row.get('prob_over_market')):
            t_line = row['total_line']
            p_over = row['prob_over_market']
            p_under = row['prob_under_market']

            if p_over >= TOTAL_PROB_THRESHOLD:
                total_call = f"👉 **OVER {t_line:.1f}** ({p_over * 100:.1f}%)"
                total_action_note = f"**OVER {t_line:.1f}** ({p_over * 100:.1f}%)"
            elif p_under >= TOTAL_PROB_THRESHOLD:
                total_call = f"👉 **UNDER {t_line:.1f}** ({p_under * 100:.1f}%)"
                total_action_note = f"**UNDER {t_line:.1f}** ({p_under * 100:.1f}%)"
            else:
                total_call = f"⚪ PASS ({t_line:.1f})"
        else:
            total_call = "⚪ PASS (No Line)"

        # Collect Action Items
        if spread_action_note or total_action_note:
            actions = []
            if spread_action_note:
                actions.append(f"Spread: {spread_action_note}")
            if total_action_note:
                actions.append(f"Total: {total_action_note}")
            action_list.append(f"- **{matchup}:** {' | '.join(actions)}")

        table_rows.append({
            'Week': f"Wk {week_val}",
            'Matchup': matchup,
            'Projected Score': score,
            'Projected Winner': winner,
            'Spread Decision': spread_call,
            'Total Decision': total_call
        })

    # Generate Markdown Report
    report_path = os.path.join(config.REPORTS_DIR, 'master_signals.md')
    
    report_content = "# NFL Mathematical Master Dashboard\n\n"
    report_content += "Combined model decisions for Spreads, Totals, and Projected Scores.\n\n"
    
    # 1. Quick Action Dashboard
    report_content += "## 🎯 Active Model Calls (Edges Detected)\n"
    if len(action_list) == 0:
        report_content += "*No major edges detected this week. Market lines are priced efficiently.*\n\n"
    else:
        for action in action_list:
            report_content += f"{action}\n"
        report_content += "\n"

    # 2. Master Table
    report_content += "## 📊 Full Schedule Master View\n\n"
    report_content += "| Week | Matchup | Projected Score | Projected Winner | Spread Decision | Total Decision |\n"
    report_content += "|:---:|---------|:---------------------:|:----------------:|:---------------:|:--------------:|\n"
    
    for r in table_rows:
        report_content += f"| {r['Week']} | {r['Matchup']} | {r['Projected Score']} | {r['Projected Winner']} | {r['Spread Decision']} | {r['Total Decision']} |\n"

    with open(report_path, 'w') as f:
        f.write(report_content)

    print(f"Master Dashboard generated successfully: {report_path}")

if __name__ == "__main__":
    generate_master_signals()
