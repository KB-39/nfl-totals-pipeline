import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_absolute_error
import config

def is_dog_pick(row):
    sl, pw = row.get('spread_line'), row.get('projected_winner')
    if pd.isnull(sl) or sl == 0:
        return False
    return pw != (row['home_team'] if sl > 0 else row['away_team'])

def is_blowout_risk_row(row, qb_career_snaps):
    diff, mkt = row.get('spread_diff'), row.get('spread_line')
    if pd.isnull(diff) or pd.isnull(mkt) or abs(mkt) < 7.0:
        return False
    is_dog_pick = (diff < 0 and mkt > 0) or (diff > 0 and mkt < 0)
    if not is_dog_pick:
        return False
    dog_team = row['away_team'] if (diff < 0 and mkt > 0) else row['home_team']
    dog_qb = row.get('away_qb_display') if dog_team == row['away_team'] else row.get('home_qb_display')
    if "(DEBUT)" in str(dog_qb):
        return True
    snaps = qb_career_snaps.get(config.normalize_qb(str(dog_qb)), 0)
    return snaps < 150

def score_spread_bucket(df, min_edge, max_edge, qb_snaps):
    hits, total = 0, 0
    for _, row in df.iterrows():
        if is_blowout_risk_row(row, qb_snaps):
            continue
        mkt, act, diff = row.get('spread_line'), row.get('actual_margin'), row.get('spread_diff')
        if pd.notnull(mkt) and pd.notnull(act) and act != mkt:
            abs_diff = abs(diff)
            if min_edge <= abs_diff < max_edge:
                total += 1
                if (diff >= min_edge and act > mkt) or (diff <= -min_edge and act < mkt):
                    hits += 1
    return hits, total

def score_total_bucket(df, min_prob, max_prob=1.01):
    hits, total = 0, 0
    for _, row in df.iterrows():
        tl, act = row.get('total_line'), row.get(config.TARGET_COL)
        p_over, p_under = row.get('prob_over_market', 0), row.get('prob_under_market', 0)
        if pd.notnull(tl) and pd.notnull(act) and act != tl:
            if min_prob <= p_over < max_prob:
                total += 1
                if act > tl: hits += 1
            elif min_prob <= p_under < max_prob:
                total += 1
                if act < tl: hits += 1
    return hits, total

def fmt_rec(hits, total):
    if total == 0:
        return "0–0", "—"
    return f"**{hits}–{total - hits}**", f"{(hits / total) * 100:.1f}%"

def log_and_score():
    print("Executing Disciplined Forward Tracking...")
    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    qb_stats_path = os.path.join(config.DATA_DIR, 'raw_qb_game_stats.csv')
    
    hist_totals_path = os.path.join(config.LOGS_DIR, 'historical_totals_log.csv')
    hist_spreads_path = os.path.join(config.LOGS_DIR, 'historical_spreads_log.csv')
    open_lines_path = os.path.join(config.LOGS_DIR, 'opening_lines.csv')

    if not os.path.exists(totals_path) or not os.path.exists(spreads_path):
        return

    latest_totals = pd.read_csv(totals_path)
    latest_spreads = pd.read_csv(spreads_path)
    schedules = pd.read_csv(sched_path)

    qb_career_snaps = {}
    if os.path.exists(qb_stats_path):
        try:
            qbs = pd.read_csv(qb_stats_path)
            if 'qb_key' not in qbs.columns:
                qbs['qb_key'] = qbs['starter_qb'].apply(config.normalize_qb)
            qb_career_snaps = qbs.groupby('qb_key')['starter_dropbacks'].sum().to_dict()
        except Exception:
            pass

    # Opening Lines
    curr_open = pd.merge(latest_spreads[['game_id', 'spread_line']], latest_totals[['game_id', 'total_line']], on='game_id', how='outer')
    if os.path.exists(open_lines_path):
        old_open = pd.read_csv(open_lines_path)
        all_open = pd.concat([old_open, curr_open]).drop_duplicates(subset=['game_id'], keep='first')
    else:
        all_open = curr_open.copy()
    all_open.to_csv(open_lines_path, index=False)

    unplayed_ids = set(schedules[schedules['home_score'].isna()]['game_id'])
    fresh_totals = latest_totals[latest_totals['game_id'].isin(unplayed_ids)]
    fresh_spreads = latest_spreads[latest_spreads['game_id'].isin(unplayed_ids)]

    if os.path.exists(hist_totals_path):
        hist_totals = pd.read_csv(hist_totals_path)
        if len(fresh_totals) > 0:
            hist_totals = pd.concat([hist_totals, fresh_totals]).drop_duplicates(subset=['game_id'], keep='last')
    else:
        hist_totals = fresh_totals.copy()
    hist_totals.to_csv(hist_totals_path, index=False)

    if os.path.exists(hist_spreads_path):
        hist_spreads = pd.read_csv(hist_spreads_path)
        if len(fresh_spreads) > 0:
            hist_spreads = pd.concat([hist_spreads, fresh_spreads]).drop_duplicates(subset=['game_id'], keep='last')
    else:
        hist_spreads = fresh_spreads.copy()
    hist_spreads.to_csv(hist_spreads_path, index=False)

    sched_scores = schedules[['game_id', 'home_score', 'away_score', config.TARGET_COL]].dropna()
    for col in ['home_score', 'away_score', config.TARGET_COL]:
        if col in hist_totals.columns: hist_totals = hist_totals.drop(columns=[col])
        if col in hist_spreads.columns: hist_spreads = hist_spreads.drop(columns=[col])

    scored_totals = pd.merge(hist_totals, sched_scores, on='game_id', how='inner')
    scored_spreads = pd.merge(hist_spreads, sched_scores, on='game_id', how='inner')

    report_path = os.path.join(config.REPORTS_DIR, 'forward_scoring.md')
    if len(scored_spreads) == 0:
        with open(report_path, 'w') as f:
            f.write("## 🏆 Forward Tracking Scorecard\n\n*No completed games logged yet.*\n")
        return

    scored_spreads['actual_margin'] = scored_spreads['home_score'] - scored_spreads['away_score']
    scored_spreads['actual_winner'] = np.where(scored_spreads['actual_margin'] > 0, scored_spreads['home_team'], scored_spreads['away_team'])
    scored_spreads['su_hit'] = scored_spreads['projected_winner'] == scored_spreads['actual_winner']
    scored_spreads['is_dog_pick'] = scored_spreads.apply(is_dog_pick, axis=1)

    su_all_h, su_all_t = int(scored_spreads['su_hit'].sum()), len(scored_spreads)
    dog_df = scored_spreads[scored_spreads['is_dog_pick']]
    fav_df = scored_spreads[~scored_spreads['is_dog_pick']]
    fav70_df = fav_df[fav_df['win_probability'] >= 0.70]
    fav62_df = fav_df[(fav_df['win_probability'] >= 0.62) & (fav_df['win_probability'] < 0.70)]
    fav50_df = fav_df[fav_df['win_probability'] < 0.62]

    # Spread Buckets with Blowout Guardrails Applied
    sp_ext_h, sp_ext_t = score_spread_bucket(scored_spreads, 5.0, 999.0, qb_career_snaps)
    sp_str_h, sp_str_t = score_spread_bucket(scored_spreads, 3.5, 5.0, qb_career_snaps)
    sp_mod_h, sp_mod_t = score_spread_bucket(scored_spreads, 2.0, 3.5, qb_career_snaps)
    sp_all_h, sp_all_t = score_spread_bucket(scored_spreads, 2.0, 999.0, qb_career_snaps)

    tot_ext_h, tot_ext_t = score_total_bucket(scored_totals, 0.60)
    tot_str_h, tot_str_t = score_total_bucket(scored_totals, 0.56, 0.60)
    tot_mod_h, tot_mod_t = score_total_bucket(scored_totals, 0.53, 0.56)
    tot_all_h, tot_all_t = score_total_bucket(scored_totals, 0.53)

    margin_mae = mean_absolute_error(scored_spreads['actual_margin'], scored_spreads['proj_margin'])
    total_mae = mean_absolute_error(scored_totals[config.TARGET_COL], scored_totals['projected_fair_total'])

    report = "## 🏆 Season Scorecard by Signal Tier\n\n"
    report += "| Signal Tier | Record | Win % |\n"
    report += "|-------------|:------:|:-----:|\n"
    report += f"| **All Outright Winners** *(Margin MAE: {margin_mae:.2f})* | {fmt_rec(su_all_h, su_all_t)[0]} | {fmt_rec(su_all_h, su_all_t)[1]} |\n"
    report += f"| 💎 **Heavy Favs (70%+ Win Prob)** | {fmt_rec(int(fav70_df['su_hit'].sum()), len(fav70_df))[0]} | {fmt_rec(int(fav70_df['su_hit'].sum()), len(fav70_df))[1]} |\n"
    report += f"| 👑 **Solid Favs (62%–69% Win Prob)** | {fmt_rec(int(fav62_df['su_hit'].sum()), len(fav62_df))[0]} | {fmt_rec(int(fav62_df['su_hit'].sum()), len(fav62_df))[1]} |\n"
    report += f"| 👉 **Mild Favs (50%–61% Win Prob)** | {fmt_rec(int(fav50_df['su_hit'].sum()), len(fav50_df))[0]} | {fmt_rec(int(fav50_df['su_hit'].sum()), len(fav50_df))[1]} |\n"
    report += f"| 🐶 **Underdog Outright Flips** | {fmt_rec(int(dog_df['su_hit'].sum()), len(dog_df))[0]} | {fmt_rec(int(dog_df['su_hit'].sum()), len(dog_df))[1]} |\n"
    report += f"| **Disciplined Spread Edges ($\ge 2.0$ pts)** | {fmt_rec(sp_all_h, sp_all_t)[0]} | {fmt_rec(sp_all_h, sp_all_t)[1]} |\n"
    report += f"| 💎 **Extreme Spreads ($\ge 5.0$ pts)** | {fmt_rec(sp_ext_h, sp_ext_t)[0]} | {fmt_rec(sp_ext_h, sp_ext_t)[1]} |\n"
    report += f"| 🔥 **Strong Spreads (3.5–4.9 pts)** | {fmt_rec(sp_str_h, sp_str_t)[0]} | {fmt_rec(sp_str_h, sp_str_t)[1]} |\n"
    report += f"| 👉 **Moderate Spreads (2.0–3.4 pts)** | {fmt_rec(sp_mod_h, sp_mod_t)[0]} | {fmt_rec(sp_mod_h, sp_mod_t)[1]} |\n"
    report += f"| **All Totals ($\ge 53\%$)** *(Total MAE: {total_mae:.2f})* | {fmt_rec(tot_all_h, tot_all_t)[0]} | {fmt_rec(tot_all_h, tot_all_t)[1]} |\n"
    report += f"| 💎 **Extreme Totals ($\ge 60\%$)** | {fmt_rec(tot_ext_h, tot_ext_t)[0]} | {fmt_rec(tot_ext_h, tot_ext_t)[1]} |\n"
    report += f"| 🔥 **Strong Totals (56%–59%)** | {fmt_rec(tot_str_h, tot_str_t)[0]} | {fmt_rec(tot_str_h, tot_str_t)[1]} |\n"
    report += f"| 👉 **Moderate Totals (53%–55%)** | {fmt_rec(tot_mod_h, tot_mod_t)[0]} | {fmt_rec(tot_mod_h, tot_mod_t)[1]} |\n\n"

    report += "### 📅 Performance by Week\n\n"
    report += "| Week | Games | Outright Winners | Disciplined Spreads | Totals Calls |\n"
    report += "|:----:|:-----:|:----------------:|:-------------------:|:------------:|\n"
    for wk in sorted(scored_spreads['week'].dropna().unique(), reverse=True):
        wk_sp, wk_tot = scored_spreads[scored_spreads['week'] == wk], scored_totals[scored_totals['week'] == wk]
        w_su_h, w_su_t = int(wk_sp['su_hit'].sum()), len(wk_sp)
        w_sp_h, w_sp_t = score_spread_bucket(wk_sp, 2.0, 999.0, qb_career_snaps)
        w_tot_h, w_tot_t = score_total_bucket(wk_tot, 0.53)
        report += f"| Week {int(wk)} | {w_su_t} | **{w_su_h}–{w_su_t - w_su_h}** ({(w_su_h/w_su_t)*100:.0f}%) | {f'{w_sp_h}–{w_sp_t - w_sp_h}' if w_sp_t > 0 else '—'} | {f'{w_tot_h}–{w_tot_t - w_tot_h}' if w_tot_t > 0 else '—'} |\n"

    tot_pull = [c for c in ['game_id', 'total_line', 'projected_fair_total', 'prob_over_market', 'prob_under_market'] if c in scored_totals.columns]
    overlap = [c for c in tot_pull if c in scored_spreads.columns and c != 'game_id']
    graded_games = pd.merge(scored_spreads.drop(columns=overlap), scored_totals[tot_pull], on='game_id', how='left')
    graded_games = graded_games.sort_values(by=['season', 'week', 'game_id'], ascending=[False, False, True]).head(16)

    report += "\n### 📋 Recently Graded Games (Auto-Scored)\n\n"
    report += "| Wk | Matchup | Projected | Actual Final | Winner | Spread | Total |\n"
    report += "|:--:|---------|:---------:|:------------:|:------:|:------:|:-----:|\n"
    for _, r in graded_games.iterrows():
        away, home = r['away_team'], r['home_team']
        proj_str = f"{away} {r['proj_away_score']:.1f}-{r['proj_home_score']:.1f} {home}"
        act_str = f"**{away} {int(r['away_score'])}-{int(r['home_score'])} {home}**"
        su_str = f"{'✅' if r['su_hit'] else '❌'} {'🐶' if r['is_dog_pick'] else ''}{r['projected_winner']}"

        diff, mkt, act_m = r.get('spread_diff'), r.get('spread_line'), r['actual_margin']
        if pd.notnull(diff) and pd.notnull(mkt) and abs(diff) >= 2.0:
            if is_blowout_risk_row(r, qb_career_snaps):
                sp_badge = "⚠️ PASS (Blowout Risk)"
            else:
                tier = "💎" if abs(diff) >= 5.0 else ("🔥" if abs(diff) >= 3.5 else "👉")
                pick = (f"{home} -{abs(mkt):.1f}" if mkt > 0 else f"{home} +{abs(mkt):.1f}") if diff >= 2.0 else (f"{away} +{abs(mkt):.1f}" if mkt > 0 else f"{away} -{abs(mkt):.1f}")
                hit = (act_m > mkt) if diff >= 2.0 else (act_m < mkt)
                sp_badge = f"➖ {pick}" if act_m == mkt else (f"{'✅' if hit else '❌'} {tier}{pick}")
        else:
            sp_badge = "⚪ PASS"

        tl, act_t = r.get('total_line'), r[config.TARGET_COL]
        p_over, p_under = r.get('prob_over_market', 0), r.get('prob_under_market', 0)
        if pd.notnull(tl) and (p_over >= 0.53 or p_under >= 0.53):
            prob = max(p_over, p_under)
            tier = "💎" if prob >= 0.60 else ("🔥" if prob >= 0.56 else "👉")
            side = "O" if p_over >= 0.53 else "U"
            hit = (act_t > tl) if side == "O" else (act_t < tl)
            tot_badge = f"➖ {side} {tl:.1f}" if act_t == tl else (f"{'✅' if hit else '❌'} {tier}{side} {tl:.1f}")
        else:
            tot_badge = "⚪ PASS"

        report += f"| Wk {int(r['week'])} | {away} @ {home} | {proj_str} | {act_str} | {su_str} | {sp_badge} | {tot_badge} |\n"

    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Disciplined performance report written: {report_path}")

if __name__ == "__main__":
    log_and_score()
