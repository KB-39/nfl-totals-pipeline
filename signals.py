import pandas as pd
import numpy as np
import os
import config

def generate_master_signals():
    print("Generating Clean Unified Master Dashboard (Current Week Only)...")
    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    
    try:
        totals_df = pd.read_csv(totals_path)
        spreads_df = pd.read_csv(spreads_path)
    except FileNotFoundError:
        print("Projection files not found. Ensure models have run first.")
        return

    # 1. Filter strictly to the CURRENT ACTIVE WEEK (e.g. Week 10)
    current_week = spreads_df['week'].min()
    print(f"Targeting active slate: Week {current_week}")
    
    spreads_df = spreads_df[spreads_df['week'] == current_week].copy()
    totals_df = totals_df[totals_df['week'] == current_week].copy()

    # 2. Prevent column collision (_x / _y bug)
    cols_to_pull = [
        'game_id', 'total_line', 'projected_fair_total', 
        'market_diff', 'prob_over_market', 'prob_under_market'
    ]
    existing_pull = [c for c in cols_to_pull if c in totals_df.columns]
    
    # Drop any overlapping columns from spreads_df before merging
    overlap = [c for c in existing_pull if c in spreads_df.columns and c != 'game_id']
    spreads_clean = spreads_df.drop(columns=overlap)
    
    master_df = pd.merge(
        spreads_clean, 
        totals_df[existing_pull], 
        on='game_id', 
        how='inner'
    )

    # Sort by highest win probability
    master_df = master_df.sort_values(by=['win_probability'], ascending=False)

    SPREAD_EDGE_THRESHOLD = 2.0  # Discrepancy >= 2.0 points
    TOTAL_PROB_THRESHOLD = 0.53  # Probability >= 53%

    action_list = []
    table_rows = []

    for _, row in master_df.iterrows():
        away = row['away_team']
        home = row['home_team']
        matchup = f"{away} @ {home}"
        
        score = f"{away} {row['proj_away_score']:.1f} - {row['proj_home_score']:.1f} {home}"
        winner = f"**{row['projected_winner']}** ({row['win_probability'] * 100:.0f}%)"

        # -------------------------------------------------------------
        # 1. SPREAD DECISION
        # -------------------------------------------------------------
        spread_call = "⚪ PASS"
        spread_action_note = None

        if pd.notnull(row.get('spread_line')) and pd.notnull(row.get('spread_diff')):
            diff = row['spread_diff']
            mkt_margin = row['spread_line']
            
            # Format actual market spread lines for clarity
            if mkt_margin > 0:
                mkt_home = f"{home} -{abs(mkt_margin):.1f}"
                mkt_away = f"{away} +{abs(mkt_margin):.1f}"
            elif mkt_margin < 0:
                mkt_home = f"{home} +{abs(mkt_margin):.1f}"
                mkt_away = f"{away} -{abs(mkt_margin):.1f}"
            else:
                mkt_home = f"{home} PK"
                mkt_away = f"{away} PK"

            if diff >= SPREAD_EDGE_THRESHOLD:
                spread_call = f"👉 **{mkt_home}** (+{diff:.1f} edge)"
                spread_action_note = f"**{mkt_home}** (+{diff:.1f} edge)"
            elif diff <= -SPREAD_EDGE_THRESHOLD:
                spread_call = f"👉 **{mkt_away}** (+{-diff:.1f} edge)"
                spread_action_note = f"**{mkt_away}** (+{-diff:.1f} edge)"
            else:
                spread_call = f"⚪ PASS ({mkt_home})"
        else:
            spread_call = "⚪ PASS (No Line)"

        # -------------------------------------------------------------
        # 2. TOTAL DECISION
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

        # Compile Actions
        if spread_action_note or total_action_note:
            actions = []
            if spread_action_note:
                actions.append(f"Spread: {spread_action_note}")
            if total_action_note:
                actions.append(f"Total: {total_action_note}")
            action_list.append(f"- **{matchup}:** {' | '.join(actions)}")

        table_rows.append({
            'Matchup': matchup,
            'Projected Score': score,
            'Projected Winner': winner,
            'Spread Decision': spread_call,
            'Total Decision': total_call
        })

    # Generate Markdown Report
    report_path = os.path.join(config.REPORTS_DIR, 'master_signals.md')
    
    report_content = f"# NFL Master Dashboard — Week {current_week}\n\n"
    report_content += "Combined mathematical decisions for Spreads, Totals, and Projected Scores.\n\n"
    
    # 1. Quick Action Dashboard
    report_content += "## 🎯 Active Model Calls (Edges Detected)\n"
    if len(action_list) == 0:
        report_content += "*No major edges detected this week. Lines are priced efficiently.*\n\n"
    else:
        for action in action_list:
            report_content += f"{action}\n"
        report_content += "\n"

    # 2. Master Table (Current Week Only)
    report_content += f"## 📊 Week {current_week} Full Slate\n\n"
    report_content += "| Matchup | Projected Score | Projected Winner | Spread Decision | Total Decision |\n"
    report_content += "|---------|:---------------------:|:----------------:|:---------------:|:--------------:|\n"
    
    for r in table_rows:
        report_content += f"| {r['Matchup']} | {r['Projected Score']} | {r['Projected Winner']} | {r['Spread Decision']} | {r['Total Decision']} |\n"

    with open(report_path, 'w') as f:
        f.write(report_content)

    print(f"Master Dashboard written: {report_path}")

if __name__ == "__main__":
    generate_master_signals()
