import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_absolute_error
import config

def is_dog_pick(row):
    sl = row.get('spread_line')
    pw = row.get('projected_winner')
    if pd.isnull(sl) or sl == 0:
        return False
    mkt_fav = row['home_team'] if sl > 0 else row['away_team']
    return pw != mkt_fav

def score_spread_bucket(df, min_edge, max_edge=999.0):
    sub = df[(df['spread_diff'].abs() >= min_edge) & (df['spread_diff'].abs() < max_edge)]
    hits, total = 0, 0
    for _, row in sub.iterrows():
        mkt = row.get('spread_line')
        act = row.get('actual_margin')
        diff = row.get('spread_diff')
        if pd.notnull(mkt) and pd.notnull(act) and act != mkt:
            total += 1
            if (diff >= min_edge and act > mkt) or (diff <= -min_edge and act < mkt):
                hits += 1
    return hits, total

def score_total_bucket(df, min_prob, max_prob=1.01):
    hits, total = 0, 0
    for _, row in df.iterrows():
        tl = row.get('total_line')
        act = row.get(config.TARGET_COL)
        p_over = row.get('prob_over_market', 0)
        p_under = row.get('prob_under_market', 0)
        if pd.notnull(tl) and pd.notnull(act) and act != tl:
            if min_prob <= p_over < max_prob:
                total += 1
                if act > tl:
                    hits += 1
            elif min_prob <= p_under < max_prob:
                total += 1
                if act < tl:
                    hits += 1
    return hits, total

def fmt_rec(hits, total):
    if total == 0:
        return "0–0", "—"
    return f"**{hits}–{total - hits}**", f"{(hits / total) * 100:.1f}%"

def log_and_score():
    print("Executing Tiered Forward Tracking & Emoji Calibration...")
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
    scored_spreads['is_dog_pick'] = scored_spreads.apply(is_dog_pick, axis=1)

    # Winner Buckets
    su_all_h, su_all_t = int(scored_spreads['su_hit'].sum()), len(scored_spreads)
    dog_df = scored_spreads[scored_spreads['is_dog_pick']]
    dog_h, dog_t = int(dog_df['su_hit'].sum()), len(dog_df)
    
    fav_df = scored_spreads[~scored_spreads['is_dog_pick']]
    fav70_df = fav_df[fav_df['win_probability'] >= 0.70]
    fav62_df = fav_df[(fav_df['win_probability'] >= 0.62) & (fav_df['win_probability'] < 0.70)]
    fav50_df = fav_df[fav_df['win_probability'] < 0.62]

    # Spread Buckets
    sp_ext_h, sp_ext_t = score_spread_bucket(scored_spreads, 6.0)
    sp_str_h, sp_str_t = score_spread_bucket(scored_spreads, 4.0, 6.0)
    sp_mod_h, sp_mod_t = score_spread_bucket(scored_spreads, 2.0, 4.0)
    sp_all_h, sp_all_t = score_spread_bucket(scored_spreads, 2.0)

    # Total Buckets
    tot_ext_h, tot_ext_t = score_total_bucket(scored_totals, 0.70)
    tot_str_h, tot_str_t = score_total_bucket(scored_totals, 0.62, 0.70)
    tot_mod_h, tot_mod_t = score_total_bucket(scored_totals, 0.53, 0.62)
    tot_all_h, tot_all_t = score_total_bucket(scored_totals, 0.53)

    margin_mae = mean_absolute_error(scored_spreads['actual_margin'], scored_spreads['proj_margin'])
    total_mae = mean_absolute_error(scored_totals[config.TARGET_COL], scored_totals['projected_fair_total'])

    # 3. Build Tiered Calibration Scorecard
    report = "## 🏆 Season Scorecard by Signal Tier\n\n"
    report += "| Signal Tier | Record | Win % |\n"
    report += "|-------------|:------:|:-----:|\n"
    report += f"| **All Outright Winners** *(Margin MAE: {margin_mae:.2f})* | {fmt_rec(su_all_h, su_all_t)[0]} | {fmt_rec(su_all_h, su_all_t)[1]} |\n"
    report += f"| 💎 **Heavy Favs (70%+ Win Prob)** | {fmt_rec(int(fav70_df['su_hit'].sum()), len(fav70_df))[0]} | {fmt_rec(int(fav70_df['su_hit'].sum()), len(fav70_df))[1]} |\n"
    report += f"| 👑 **Solid Favs (62%–69% Win Prob)** | {fmt_rec(int(fav62_df['su_hit'].sum()), len(fav62_df))[0]} | {fmt_rec(int(fav62_df['su_hit'].sum()), len(fav62_df))[1]} |\n"
    report += f"| 👉 **Mild Favs (50%–61% Win Prob)** | {fmt_rec(int(fav50_df['su_hit'].sum()), len(fav50_df))[0]} | {fmt_rec(int(fav50_df['su_hit'].sum()), len(fav50_df))[1]} |\n"
    report += f"| 🐶 **Underdog Outright Flips** | {fmt_rec(dog_h, dog_t)[0]} | {fmt_rec(dog_h, dog_t)[1]} |\n"
    report += f"| **All Spread Edges ($\ge 2.0$ pts)** | {fmt_rec(sp_all_h, sp_all_t)[0]} | {fmt_rec(sp_all_h, sp_all_t)[1]} |\n"
    report += f"| 💎 **Extreme Spreads ($\ge 6.0$ pts)** | {fmt_rec(sp_ext_h, sp_ext_t)[0]} | {fmt_rec(sp_ext_h, sp_ext_t)[1]} |\n"
    report += f"| 🔥 **Strong Spreads (4.0–5.9 pts)** | {fmt_rec(sp_str_h, sp_str_t)[0]} | {fmt_rec(sp_str_h, sp_str_t)[1]} |\n"
    report += f"| 👉 **Moderate Spreads (2.0–3.9 pts)** | {fmt_rec(sp_mod_h, sp_mod_t)[0]} | {fmt_rec(sp_mod_h, sp_mod_t)[1]} |\n"
    report += f"| **All Totals ($\ge 53\%$)** *(Total MAE: {total_mae:.2f})* | {fmt_rec(tot_all_h, tot_all_t)[0]} | {fmt_rec(tot_all_h, tot_all_t)[1]} |\n"
    report += f"| 💎 **Extreme Totals ($\ge 70\%$)** | {fmt_rec(tot_ext_h, tot_ext_t)[0]} | {fmt_rec(tot_ext_h, tot_ext_t)[1]} |\n"
    report += f"| 🔥 **Strong Totals (62%–69%)** | {fmt_rec(tot_str_h, tot_str_t)[0]} | {fmt_rec(tot_str_h, tot_str_t)[1]} |\n"
    report += f"| 👉 **Moderate Totals (53%–61%)** | {fmt_rec(tot_mod_h, tot_mod_t)[0]} | {fmt_rec(tot_mod_h, tot_mod_t)[1]} |\n\n"

    # Weekly Summary
    report += "### 📅 Performance by Week\n\n"
    report += "| Week | Games | Outright Winners | Spread Edges | Totals Calls |\n"
    report += "|:----:|:-----:|:----------------:|:------------:|:------------:|\n"

    weeks = sorted(scored_spreads['week'].dropna().unique(), reverse=True)
    for wk in weeks:
        wk_sp = scored_spreads[scored_spreads['week'] == wk]
        wk_tot = scored_totals[scored_totals['week'] == wk]
        w_su_h, w_su_t = int(wk_sp['su_hit'].sum()), len(wk_sp)
        w_sp_h, w_sp_t = score_spread_bucket(wk_sp, 2.0)
        w_tot_h, w_tot_t = score_total_bucket(wk_tot, 0.53)
        sp_str = f"{w_sp_h}–{w_sp_t - w_sp_h}" if w_sp_t > 0 else "—"
        tot_str = f"{w_tot_h}–{w_tot_t - w_tot_h}" if w_tot_t > 0 else "—"
        report += f"| Week {int(wk)} | {w_su_t} | **{w_su_h}–{w_su_t - w_su_h}** ({(w_su_h/w_su_t)*100:.0f}%) | {sp_str} | {tot_str} |\n"

    # Auto-Graded Game-by-Game Results (Last 16 Finished Games)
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
        
        dog_tag = "🐶" if r['is_dog_pick'] else ""
        su_str = f"✅ {dog_tag}{r['projected_winner']}" if r['su_hit'] else f"❌ {dog_tag}{r['projected_winner']}"

        diff, mkt, act_m = r.get('spread_diff'), r.get('spread_line'), r['actual_margin']
        if pd.notnull(diff) and pd.notnull(mkt) and abs(diff) >= 2.0:
            tier = "💎" if abs(diff) >= 6.0 else ("🔥" if abs(diff) >= 4.0 else "👉")
            if diff >= 2.0:
                pick = f"{home} -{abs(mkt):.1f}" if mkt > 0 else f"{home} +{abs(mkt):.1f}"
                hit = act_m > mkt
            else:
                pick = f"{away} +{abs(mkt):.1f}" if mkt > 0 else f"{away} -{abs(mkt):.1f}"
                hit = act_m < mkt
            sp_badge = f"➖ {pick}" if act_m == mkt else (f"✅ {tier}{pick}" if hit else f"❌ {tier}{pick}")
        else:
            sp_badge = "⚪ PASS"

        tl, act_t = r.get('total_line'), r[config.TARGET_COL]
        p_over, p_under = r.get('prob_over_market', 0), r.get('prob_under_market', 0)
        if pd.notnull(tl) and (p_over >= 0.53 or p_under >= 0.53):
            prob = p_over if p_over >= p_under else p_under
            tier = "💎" if prob >= 0.70 else ("🔥" if prob >= 0.62 else "👉")
            if p_over >= 0.53:
                tot_badge = f"➖ O {tl:.1f}" if act_t == tl else (f"✅ {tier}O {tl:.1f}" if act_t > tl else f"❌ {tier}O {tl:.1f}")
            else:
                tot_badge = f"➖ U {tl:.1f}" if act_t == tl else (f"✅ {tier}U {tl:.1f}" if act_t < tl else f"❌ {tier}U {tl:.1f}")
        else:
            tot_badge = "⚪ PASS"

        report += f"| {wk_str} | {away} @ {home} | {proj_str} | {act_str} | {su_str} | {sp_badge} | {tot_badge} |\n"

    with open(report_path, 'w') as f:
        f.write(report)

    print(f"Tiered forward scoring report written: {report_path}")

if __name__ == "__main__":
    log_and_score()
