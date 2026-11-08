import pandas as pd
import numpy as np
import os
from sklearn.metrics import brier_score_loss, mean_absolute_error
import config

def log_and_score():
    print("Loading projections and schedules...")
    latest_proj_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    hist_log_path = os.path.join(config.LOGS_DIR, 'historical_projections.csv')
    
    try:
        latest_proj = pd.read_csv(latest_proj_path)
        schedules = pd.read_csv(sched_path)
    except FileNotFoundError:
        print("Required files not found. Ensure Phase 3 is complete.")
        return
        
    # 1. Append New Projections to Historical Log
    if os.path.exists(hist_log_path):
        hist_log = pd.read_csv(hist_log_path)
        # Concat and drop duplicates keeping the FIRST occurrence (ensures pre-game lock)
        hist_log = pd.concat([hist_log, latest_proj]).drop_duplicates(subset=['game_id'], keep='first')
    else:
        hist_log = latest_proj.copy()
        
    hist_log.to_csv(hist_log_path, index=False)
    print(f"Historical projections appended to {hist_log_path}")
    
    # 2. Score Past Projections
    # Merge with actual schedules to get the final scores
    scoring_df = pd.merge(hist_log, schedules[['game_id', config.TARGET_COL]], on='game_id', how='left')
    
    # Filter strictly to games that have actually finished (score is not null)
    finished_games = scoring_df[scoring_df[config.TARGET_COL].notnull()].copy()
    
    if len(finished_games) == 0:
        print("No finished games in the log to score yet.")
        return
        
    print(f"Scoring {len(finished_games)} mathematically completed games...")
    
    # Calculate MAE (Mean Absolute Error)
    mae = mean_absolute_error(finished_games[config.TARGET_COL], finished_games['projected_fair_total'])
    
    report_content = f"# Forward Tracking & Scoring Report\n\n"
    report_content += f"**Total Games Scored:** {len(finished_games)}\n"
    report_content += f"**Mean Absolute Error (MAE):** {mae:.4f} points\n\n"
    report_content += "### Brier Scores (Threshold Probabilities)\n"
    report_content += "*Lower is better (0.00 is perfect mathematically, 0.25 is random guessing)*\n\n"
    report_content += "| Threshold | Over Brier Score | Under Brier Score |\n"
    report_content += "|-----------|------------------|-------------------|\n"
    
    thresholds = [41.5, 45.5, 49.5]
    for t in thresholds:
        # Define the binary mathematical outcome (1 if True, 0 if False)
        actual_over = (finished_games[config.TARGET_COL] > t).astype(int)
        actual_under = (finished_games[config.TARGET_COL] < t).astype(int)
        
        prob_over = finished_games[f'prob_over_{t}']
        prob_under = finished_games[f'prob_under_{t}']
        
        brier_over = brier_score_loss(actual_over, prob_over)
        brier_under = brier_score_loss(actual_under, prob_under)
        
        report_content += f"| {t} | {brier_over:.4f} | {brier_under:.4f} |\n"
        
    report_path = os.path.join(config.REPORTS_DIR, 'forward_scoring.md')
    with open(report_path, 'w') as f:
        f.write(report_content)
        
    print(f"Scoring report generated: {report_path}")

if __name__ == "__main__":
    log_and_score()
