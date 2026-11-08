import pandas as pd
import numpy as np
import os
import config

def generate_signals():
    print("Generating Market Comparison signals report...")
    proj_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    
    try:
        df = pd.read_csv(proj_path)
    except FileNotFoundError:
        print("latest_projections.csv not found.")
        return
        
    CONFIDENCE_THRESHOLD = 0.53  # Flag edges with >= 53% probability against the market line
    
    signals = []
    
    for index, row in df.iterrows():
        week_val = int(row['week']) if pd.notnull(row['week']) else 0
        matchup = f"{row['away_team']} @ {row['home_team']}"
        fair_total = row['projected_fair_total']
        market_line = row['total_line']
        diff = row['market_diff']
        prob_over = row['prob_over_market']
        prob_under = row['prob_under_market']
        
        # If market line exists, evaluate against the real market total!
        if pd.notnull(market_line) and pd.notnull(prob_over):
            if prob_over >= CONFIDENCE_THRESHOLD:
                signals.append({
                    'Week': week_val,
                    'Matchup': matchup,
                    'Market Line': f"{market_line:.1f}",
                    'Model Fair Total': f"{fair_total:.2f}",
                    'Differential': f"{diff:+.2f}",
                    'Edge': f"OVER {market_line:.1f}",
                    'Probability_num': prob_over,
                    'Probability': f"{prob_over * 100:.1f}%"
                })
            elif prob_under >= CONFIDENCE_THRESHOLD:
                signals.append({
                    'Week': week_val,
                    'Matchup': matchup,
                    'Market Line': f"{market_line:.1f}",
                    'Model Fair Total': f"{fair_total:.2f}",
                    'Differential': f"{diff:+.2f}",
                    'Edge': f"UNDER {market_line:.1f}",
                    'Probability_num': prob_under,
                    'Probability': f"{prob_under * 100:.1f}%"
                })
        else:
            # If no market line is published yet for future weeks, display unhedged model total
            signals.append({
                'Week': week_val,
                'Matchup': matchup,
                'Market Line': "N/A",
                'Model Fair Total': f"{fair_total:.2f}",
                'Differential': "N/A",
                'Edge': "No Market Line Yet",
                'Probability_num': 0.50,
                'Probability': "N/A"
            })
                
    # Sort signals: 1st by Week (ascending), 2nd by Probability (descending)
    signals.sort(key=lambda x: (x['Week'], -x['Probability_num']))
    
    report_path = os.path.join(config.REPORTS_DIR, 'high_confidence_signals.md')
    
    report_content = "# Market Consensus vs. Model Fair Total\n\n"
    report_content += "Comparing the Model's purely mathematical projections against the Market Consensus line.\n\n"
    
    if len(signals) == 0:
        report_content += "*No market discrepancies found.*\n"
    else:
        report_content += "| Week | Matchup | Market Line | Model Fair Total | Differential | Model Signal | Probability |\n"
        report_content += "|:---:|---------|:-----------:|:----------------:|:------------:|:------------:|:-----------:|\n"
        for s in signals:
            report_content += f"| Week {s['Week']} | {s['Matchup']} | {s['Market Line']} | {s['Model Fair Total']} | {s['Differential']} | **{s['Edge']}** | {s['Probability']} |\n"
            
    with open(report_path, 'w') as f:
        f.write(report_content)
        
    print(f"Signals report generated: {report_path}")

if __name__ == "__main__":
    generate_signals()
