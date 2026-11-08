import pandas as pd
import os
import config

def generate_signals():
    print("Scanning latest projections for high confidence mathematical signals...")
    proj_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    
    try:
        df = pd.read_csv(proj_path)
    except FileNotFoundError:
        print("latest_projections.csv not found.")
        return
        
    # Define high confidence mathematical threshold
    CONFIDENCE_THRESHOLD = 0.55
    
    signals = []
    thresholds = [41.5, 45.5, 49.5]
    
    # Sort DataFrame chronologically by week first
    if 'week' in df.columns:
        df = df.sort_values(by=['week', 'away_team'])
    
    for index, row in df.iterrows():
        week_val = int(row['week']) if pd.notnull(row['week']) else 0
        matchup = f"{row['away_team']} @ {row['home_team']}"
        fair_total = row['projected_fair_total']
        
        for t in thresholds:
            prob_over = row[f'prob_over_{t}']
            prob_under = row[f'prob_under_{t}']
            
            if prob_over >= CONFIDENCE_THRESHOLD:
                signals.append({
                    'Week': week_val,
                    'Matchup': matchup,
                    'Fair Total': f"{fair_total:.2f}",
                    'Threshold': f"Over {t}",
                    'Probability_num': prob_over,
                    'Probability': f"{prob_over * 100:.1f}%"
                })
                
            if prob_under >= CONFIDENCE_THRESHOLD:
                signals.append({
                    'Week': week_val,
                    'Matchup': matchup,
                    'Fair Total': f"{fair_total:.2f}",
                    'Threshold': f"Under {t}",
                    'Probability_num': prob_under,
                    'Probability': f"{prob_under * 100:.1f}%"
                })
                
    # Sort signals: 
    # 1st by Week (ascending)
    # 2nd by Probability (descending: highest mathematical edge at the top)
    signals.sort(key=lambda x: (x['Week'], -x['Probability_num']))
    
    report_path = os.path.join(config.REPORTS_DIR, 'high_confidence_signals.md')
    
    report_content = "# Mathematical Extreme Signals\n\n"
    report_content += f"Filtering purely mathematical projections with threshold probabilities >= {CONFIDENCE_THRESHOLD * 100}%\n\n"
    
    if len(signals) == 0:
        report_content += "*No high confidence extremes found in the latest dataset.*\n"
    else:
        report_content += "| Week | Matchup | Model Fair Total | Extreme Threshold | Mathematical Probability |\n"
        report_content += "|:---:|---------|:----------------:|:-----------------:|:------------------------:|\n"
        for s in signals:
            report_content += f"| Week {s['Week']} | {s['Matchup']} | {s['Fair Total']} | {s['Threshold']} | {s['Probability']} |\n"
            
    with open(report_path, 'w') as f:
        f.write(report_content)
        
    print(f"Signals report generated: {report_path}")

if __name__ == "__main__":
    generate_signals()
