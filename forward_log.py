import pandas as pd
import numpy as np
import os
from sklearn.metrics import brier_score_loss, mean_absolute_error, accuracy_score
import config

def log_and_score():
    print("Executing Unified Forward Tracking & Scoring (Spreads + Totals)...")
    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    
    hist_totals_path = os.path.join(config.LOGS_DIR, 'historical_totals_log.csv')
    hist_spreads_path = os.path.join(config.LOGS_DIR, 'historical_spreads_log.csv')
    
    try:
        latest_totals = pd.read_csv(totals_path)
        latest_spreads = pd.read_csv(spreads_path)
        schedules = pd.read_csv(sched_path)
    except FileNotFoundError:
        print("Required files not found. Ensure projections have run first.")
        return

    # ---------------------------------------------------------
    # 1. APPEND-ONLY PREGAME LOCK
    # ---------------------------------------------------------
    # Totals Log
    if os.path.exists(hist_totals_path):
        hist_totals = pd.read_csv(hist_totals_path)
        hist_totals = pd.concat([hist_totals, latest_totals]).drop_duplicates(subset=['game_id'], keep='first')
    else:
        hist_totals = latest_totals.copy()
    hist_totals.to_csv(hist_totals_path, index=False)

    # Spreads Log
    if os.path.exists(hist_spreads_path):
        hist_spreads = pd.read_csv(hist_spreads_path)
        hist_spreads = pd.concat([hist_spreads, latest_spreads]).drop_duplicates(subset=['game_id'], keep='first')
    else:
        hist_spreads = latest_spreads.copy()
    hist_spreads.to_csv(hist_spreads_path, index=False)

    print("Pregame predictions permanently locked into logs/ directory.")

    # ---------------------------------------------------------
    # 2. SCORE COMPLETED GAMES
    # ---------------------------------------------------------
    # Merge finished game scores from schedules
    sched_scores = schedules[['game_id', 'home_score', 'away_score', config.TARGET_COL]].dropna()
    
    scored_totals = pd.merge(hist_totals, sched_scores, on='game_id', how='inner')
    scored_spreads = pd.merge(hist_spreads, sched_scores, on='game_id', how='inner')

    if len(scored_totals) == 0:
        print("No completed games found in the log to grade yet.")
        return

    # A. Score Straight-Up Winners
    scored_spreads['actual_margin'] = scored_spreads['home_score'] - scored_spreads['away_score']
    scored_spreads['actual_winner'] = np.where(scored_spreads['actual_margin'] > 0, scored_spreads['home_team'], scored_spreads['away_team'])
    
    su_hits = (scored_spreads['projected_winner'] == scored_spreads['actual_winner']).sum()
    su_total = len(scored_spreads)
    su_pct = (su_hits / su_total) * 100 if su_total > 0 else 0.0

    margin_mae = mean_absolute_error(scored_spreads['actual_margin'], scored_spreads['proj_margin'])
    home_score_mae = mean_absolute_error(scored_spreads['home_score'], scored_spreads['proj_home_score'])
    away_score_mae = mean_absolute_error(scored_spreads['away_score'], scored_spreads['proj_away_score'])

    # B. Score Flagged Spread Edges (Discrepancy >= 2.0)
    spread_edge_games = scored_spreads[scored_spreads['spread_diff'].abs() >= 2.0].copy()
    spread_hits = 0
    if len(spread_edge_games) > 0:
        for _, row in spread_edge_games.iterrows():
            mkt_margin = row['spread_line']
            act_margin = row['actual_margin']
            diff = row['spread_diff']
            # If model liked Home team
            if diff >= 2.0 and act_margin > mkt_margin:
                spread_hits += 1
            # If model liked Away team
            elif diff <= -2.0 and act_margin < mkt_margin:
                spread_hits += 1

    spread_edge_pct = (spread_hits / len(spread_edge_games)) * 100 if len(spread_edge_games) > 0 else 0.0

    # C. Score Totals
    total_mae = mean_absolute_error(scored_totals[config.TARGET_COL], scored_totals['projected_fair_total'])
    
    # Active Total Calls (Confidence >= 53%)
    over_calls = scored_totals[scored_totals['prob_over_market'] >= 0.53]
    under_calls = scored_totals[scored_totals['prob_under_market'] >= 0.53]
    
    over_hits = (over_calls[config.TARGET_COL] > over_calls['total_line']).sum() if len(over_calls) > 0 else 0
    under_hits = (under_calls[config.TARGET_COL] < under_calls['total_line']).sum() if len(under_calls) > 0 else 0
    
    total_calls_count = len(over_calls) + len(under_calls)
    total_hits_count = over_hits + under_hits
    total_call_pct = (total_hits_count / total_calls_count) * 100 if total_calls_count > 0 else 0.0

    # ---------------------------------------------------------
    # 3. GENERATE UNIFIED TRACKING REPORT
    # ---------------------------------------------------------
    report_path = os.path.join(config.REPORTS_DIR, 'forward_scoring.md')
    report_content = f"""# Master Forward Performance & Accuracy Tracking

Official historical scorecard measuring model projections against completed NFL games.

## 🏆 Straight-Up Outright Winners
- **Total Games Graded:** {su_total}
- **Straight-Up Record:** **{su_hits} Wins – {su_total - su_hits} Losses**
- **Win Accuracy:** **{su_pct:.1f}%**

---

## 🎯 Against-The-Spread (ATS) Performance
*Scoring only games where the model detected a significant $\ge 2.0$ point market edge.*
- **Total Flagged Spread Games:** {len(spread_edge_games)}
- **Spread Record:** **{spread_hits} Wins – {len(spread_edge_games) - spread_hits} Losses**
- **Spread Cover Rate:** **{spread_edge_pct:.1f}%**
- **Average Point Differential Error (MAE):** {margin_mae:.2f} points

---

## 📊 Over / Under Totals Performance
*Scoring only high-conviction calls where probability $\ge 53\%$.*
- **Total Calls Made:** {total_calls_count}
- **Totals Record:** **{total_hits_count} Wins – {total_calls_count - total_hits_count} Losses**
- **Total Hit Rate:** **{total_call_pct:.1f}%**
- **Total Points Mean Absolute Error (MAE):** {total_mae:.2f} points

---

### Score Projection Accuracy
- **Home Team Score MAE:** {home_score_mae:.2f} points
- **Away Team Score MAE:** {away_score_mae:.2f} points
"""
    with open(report_path, 'w') as f:
        f.write(report_content)

    print(f"Master performance report written: {report_path}")

if __name__ == "__main__":
    log_and_score()
