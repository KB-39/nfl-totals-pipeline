import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_absolute_error
import config

def score_spread_edges(df):
    edges = df[df['spread_diff'].abs() >= 2.0]
    hits, total = 0, 0
    for _, row in edges.iterrows():
        mkt = row.get('spread_line')
        act = row.get('actual_margin')
        diff = row.get('spread_diff')
        if pd.notnull(mkt) and pd.notnull(act) and act != mkt:
            total += 1
            if (diff >= 2.0 and act > mkt) or (diff <= -2.0 and act < mkt):
                hits += 1
    return hits, total

def score_total_calls(df):
    hits, total = 0, 0
    for _, row in df.iterrows():
        tl = row.get('total_line')
        act = row.get(config.TARGET_COL)
        p_over = row.get('prob_over_market', 0)
        p_under = row.get('prob_under_market', 0)
        if pd.notnull(tl) and pd.notnull(act) and act != tl:
            if p_over >= 0.53:
                total += 1
                if act > tl:
                    hits += 1
            elif p_under >= 0.53:
                total += 1
                if act < tl:
                    hits += 1
    return hits, total

def log_and_score():
    print("Executing Unified Forward Tracking & Auto-Graded Game Log...")
    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    
    hist_totals_path = os.path.join(config.LOGS_DIR, 'historical_totals_log.csv')
    hist_spreads_path = os.path.join(config.LOGS_DIR, 'historical_spreads_log.csv')
    
    if not os.path.exists(totals_path) or not os.path.exists(spreads_path):
        print("Projection files not found yet. Skipping log.")
        return

    latest_totals = pd.read_csv(totals_path)
    latest_spreads = pd.read_csv(spreads_path)
    schedules = pd.read_csv(sched_path)

    # 1. Append-only pregame lock
    if os.path.exists(hist_totals_path):
        hist_totals = pd.read_csv(hist_totals_path)
        hist_totals = pd.concat([hist_totals, latest_totals]).drop_duplicates(subset=['game_id'], keep='first')
    else:
        hist_totals = latest_totals.copy()
    hist_totals.to_csv(hist_totals_path, index=False)

    if os.path.exists(hist_spreads_path):
        hist_spreads = pd.read_csv(hist_spreads_path)
        hist_spreads = pd.concat([hist_spreads, latest_spreads]).drop_duplicates(subset=['game_id'], keep='first')
    else:
        hist_spreads = latest_spreads.copy()
    hist_spreads.to_csv(hist_spreads_path, index=False)

    # 2. Score completed games
    sched_scores = schedules[['game_id', 'home_score', 'away_score', config.TARGET_COL]].dropna()
    
    for col in ['home_score', 'away_score', config.TARGET_COL]:
        if col in hist_totals.columns:
            hist_totals = hist_totals.drop(columns=[col])
        if col in hist_spreads.columns:
            hist_spreads = hist_spreads.drop(columns=[col])

    scored_totals = pd.merge(hist_totals, sched_scores, on='game_id', how='inner')
    scored_spreads = pd.merge(hist_spreads, sched_scores, on='game_id', how='inner')

    report_path = os.path.join(config.REPORTS_DIR, 'forward_scoring.md')

    if len(scored_spreads) == 0:
        with open(report_path, 'w') as f:
            f.write("## 🏆 Forward Tracking Scorecard\n\n*No completed games logged yet. Results will populate automatically after games finish.*\n")
        return

    scored_spreads['actual_margin'] = scored_spreads['home_score'] - scored_spreads['away_score']
    scored_spreads['actual_winner'] = np.where(scored_spreads['actual_margin'] > 0, scored_spreads['home_team'], scored_spreads['away_team'])
    scored_spreads['su_hit'] = scored_spreads['projected_winner'] == scored_spreads['actual_winner']

    su_hits = int(scored_spreads['su_hit'].sum())
    su_total = len(scored_spreads)
    su_pct = (su_hits / su_total) * 100

    spread_hits, spread_total = score_spread_edges(scored_spreads)
    spread_pct = (spread_hits / spread_total) * 100 if spread_total > 0 else 0.0

    total_hits, total_calls = score_total_calls(scored_totals)
    total_pct = (total_hits / total_calls) * 100 if total_calls > 0 else 0.0

    margin_mae = mean_absolute_error(scored_spreads['actual_margin'], scored_spreads['proj_margin'])
    total_mae = mean_absolute_error(scored_totals[config.TARGET_COL], scored_totals['projected_fair_total'])

    # 3. Season & Weekly Summary
    report = "## 🏆 Season Forward Tracking Scorecard\n\n"
    report += "| Category | Record | Accuracy | Avg Error (MAE) |\n"
    report += "|----------|:------:|:--------:|:---------------:|\n"
    report += f"| **Straight-Up Winners** | **{su_hits}–{su_total - su_hits}** | **{su_pct:.1f}%** | {margin_mae:.2f} pts (Margin) |\n"
    report += f"| **Spread Edges ($\ge 2.0$ pts)** | **{spread_hits}–{spread_total - spread_hits}** | **{spread_pct:.1f}%** | — |\n"
    report += f"| **Over/Under Totals ($\ge 53\%$)** | **{total_hits}–{total_calls - total_hits}** | **{total_pct:.1f}%** | {total_mae:.2f} pts (Total) |\n\n"

    report += "### 📅 Performance by Week\n\n"
    report += "| Week | Games | Straight-Up | Spread Edges | Totals Calls |\n"
    report += "|:----:|:-----:|:-----------:|:------------:|:------------:|\n"

    weeks = sorted(scored_spreads['week'].dropna().unique(), reverse=True)
    for wk in weeks:
        wk_sp = scored_spreads[scored_spreads['week'] == wk]
        wk_tot = scored_totals[scored_totals['week'] == wk]
        
        w_su_h = int(wk_sp['su_hit'].sum())
        w_su_t = len(wk_sp)
        w_sp_h, w_sp_t = score_spread_edges(wk_sp)
        w_tot_h, w_tot_t = score_total_calls(wk_tot)

        sp_str = f"{w_sp_h}–{w_sp_t - w_sp_h}" if w_sp_t > 0 else "—"
        tot_str = f"{w_tot_h}–{w_tot_t - w_tot_h}" if w_tot_t > 0 else "—"
        report += f"| Week {int(wk)} | {w_su_t} | **{w_su_h}–{w_su_t - w_su_h}** ({(w_su_h/w_su_t)*100:.0f}%) | {sp_str} | {tot_str} |\n"

    # 4. Auto-Graded Game-by-Game Results (Last 16 Finished Games)
    tot_cols = ['game_id', 'total_line', 'projected_fair_total', 'prob_over_market', 'prob_under_market']
    tot_pull = [c for c in tot_cols if c in scored_totals.columns]
    overlap = [c for c in tot_pull if c in scored_spreads.columns and c != 'game_id']
    
    graded_games = pd.merge(scored_spreads.drop(columns=overlap), scored_totals[tot_pull], on='game_id', how='left')
    graded_games = graded_games.sort_values(by=['season', 'week', 'game_id'], ascending=[False, False, True]).head(16)

    report += "\n### 📋 Recently Graded Games (Auto-Scored)\n\n"
    report += "| Wk | Matchup | Projected | Actual Final | Winner | Spread | Total |\n"
    report += "|:--:|---------|:---------:|:------------:|:------:|:------:|:-----:|\n"

    for _, r in graded_games.iterrows():
        wk_str = f"Wk {int(r['week'])}"
        away, home = r['away_team'], r['home_team']
        proj_str = f"{away} {r['proj_away_score']:.1f}-{r['proj_home_score']:.1f} {home}"
        act_str = f"**{away} {int(r['away_score'])}-{int(r['home_score'])} {home}**"
        su_str = f"✅ {r['projected_winner']}" if r['su_hit'] else f"❌ {r['projected_winner']}"

        # Spread Badge
        diff = r.get('spread_diff')
        mkt = r.get('spread_line')
        act_m = r['actual_margin']
        if pd.notnull(diff) and pd.notnull(mkt) and abs(diff) >= 2.0:
            if diff >= 2.0:
                pick = f"{home} -{abs(mkt):.1f}" if mkt > 0 else f"{home} +{abs(mkt):.1f}"
                hit = act_m > mkt
            else:
                pick = f"{away} +{abs(mkt):.1f}" if mkt > 0 else f"{away} -{abs(mkt):.1f}"
                hit = act_m < mkt
            sp_badge = f"➖ {pick}" if act_m == mkt else (f"✅ {pick}" if hit else f"❌ {pick}")
        else:
            sp_badge = "⚪ PASS"

        # Total Badge
        tl = r.get('total_line')
        act_t = r[config.TARGET_COL]
        p_over = r.get('prob_over_market', 0)
        p_under = r.get('prob_under_market', 0)
        if pd.notnull(tl) and (p_over >= 0.53 or p_under >= 0.53):
            if p_over >= 0.53:
                tot_badge = f"➖ O {tl:.1f}" if act_t == tl else (f"✅ O {tl:.1f}" if act_t > tl else f"❌ O {tl:.1f}")
            else:
                tot_badge = f"➖ U {tl:.1f}" if act_t == tl else (f"✅ U {tl:.1f}" if act_t < tl else f"❌ U {tl:.1f}")
        else:
            tot_badge = "⚪ PASS"

        report += f"| {wk_str} | {away} @ {home} | {proj_str} | {act_str} | {su_str} | {sp_badge} | {tot_badge} |\n"

    with open(report_path, 'w') as f:
        f.write(report)

    print(f"Master performance report written: {report_path}")

if __name__ == "__main__":
    log_and_score()
