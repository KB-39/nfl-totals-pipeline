import pandas as pd
import numpy as np
import os
from datetime import datetime
from zoneinfo import ZoneInfo
from sklearn.metrics import mean_absolute_error
import config

SPREAD_ACTION_MIN = 3.5

def get_unstarted_game_ids(schedules_df):
    ny_now = datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None)
    unstarted = set()
    for _, r in schedules_df.iterrows():
        if pd.notnull(r.get('home_score')):
            continue
        gd, gt = r.get('gameday'), r.get('gametime')
        if pd.notnull(gd) and pd.notnull(gt) and ':' in str(gt):
            try:
                ko = datetime.strptime(f"{str(gd).strip()} {str(gt).strip()[:5]}", "%Y-%m-%d %H:%M")
                if ny_now < ko:
                    unstarted.add(r['game_id'])
                continue
            except Exception:
                pass
        unstarted.add(r['game_id'])
    return unstarted

def update_opening_lines(open_lines_path, curr_open):
    if not os.path.exists(open_lines_path):
        curr_open.to_csv(open_lines_path, index=False)
        return
    old = pd.read_csv(open_lines_path).set_index('game_id')
    new = curr_open.drop_duplicates(subset=['game_id']).set_index('game_id')
    for gid, row in new.iterrows():
        if gid not in old.index:
            old.loc[gid] = row
        else:
            for col in ['spread_line', 'total_line']:
                if pd.isna(old.loc[gid, col]) and pd.notnull(row.get(col)):
                    old.loc[gid, col] = row[col]
    old.reset_index().to_csv(open_lines_path, index=False)

def lock_opening_picks(open_picks_path, unstarted_spreads, unstarted_totals):
    if len(unstarted_spreads) == 0 or len(unstarted_totals) == 0:
        return
    merged = pd.merge(
        unstarted_spreads[['game_id', 'season', 'week', 'away_team', 'home_team', 'proj_margin', 'spread_line', 'spread_diff', 'away_qb_display', 'home_qb_display', 'away_qb_snaps', 'home_qb_snaps']],
        unstarted_totals[['game_id', 'total_line', 'projected_fair_total', 'market_diff', 'prob_over_market', 'prob_under_market']],
        on='game_id', how='inner'
    )
    ready = merged[merged['spread_line'].notnull() & merged['total_line'].notnull()].copy()
    if len(ready) == 0:
        return

    if os.path.exists(open_picks_path):
        existing = pd.read_csv(open_picks_path)
        new_rows = ready[~ready['game_id'].isin(set(existing['game_id']))]
        if len(new_rows) > 0:
            pd.concat([existing, new_rows], ignore_index=True).to_csv(open_picks_path, index=False)
    else:
        ready.to_csv(open_picks_path, index=False)

def is_dog_pick(row):
    sl, pw = row.get('spread_line'), row.get('projected_winner')
    if pd.isnull(sl) or sl == 0:
        return False
    return pw != (row['home_team'] if sl > 0 else row['away_team'])

def is_blowout_risk_row(row, fallback_snaps):
    diff, mkt = row.get('spread_diff'), row.get('spread_line')
    if pd.isnull(diff) or pd.isnull(mkt) or abs(mkt) < 7.0:
        return False
    if not ((diff < 0 and mkt > 0) or (diff > 0 and mkt < 0)):
        return False
    dog_is_away = (diff < 0 and mkt > 0)
    dog_qb = row.get('away_qb_display') if dog_is_away else row.get('home_qb_display')
    if "(DEBUT)" in str(dog_qb) or "(Low Snaps)" in str(dog_qb):
        return True
    stored_snaps = row.get('away_qb_snaps') if dog_is_away else row.get('home_qb_snaps')
    snaps = int(stored_snaps) if pd.notnull(stored_snaps) else fallback_snaps.get(config.normalize_qb(str(dog_qb)), 0)
    return snaps < 150

def score_spread_bucket(df, min_edge, max_edge, fallback_snaps):
    hits, total = 0, 0
    for _, row in df.iterrows():
        if is_blowout_risk_row(row, fallback_snaps):
            continue
        mkt, act, diff = row.get('spread_line'), row.get('actual_margin'), row.get('spread_diff')
        if pd.notnull(mkt) and pd.notnull(act) and act != mkt:
            if min_edge <= abs(diff) < max_edge:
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

def compute_opening_clv_summary(open_picks_path, schedules, fallback_snaps):
    if not os.path.exists(open_picks_path):
        return ""
    op = pd.read_csv(open_picks_path)
    sched_fin = schedules[['game_id', 'home_score', 'away_score', 'spread_line', 'total_line', config.TARGET_COL]].dropna(subset=['home_score', 'away_score'])
    sched_fin = sched_fin.rename(columns={'spread_line': 'close_spread', 'total_line': 'close_total'})
    merged = pd.merge(op, sched_fin, on='game_id', how='inner')
    if len(merged) == 0:
        return "\n### 📈 Opening Line & CLV Tracker *(Locked from Week 14+)*\n*Tuesday opening picks are locked and awaiting Sunday/Monday final scores for CLV grading.*\n\n"

    merged['actual_margin'] = merged['home_score'] - merged['away_score']
    sp_hits, sp_tot = score_spread_bucket(merged, SPREAD_ACTION_MIN, 999.0, fallback_snaps)
    tot_hits, tot_tot = score_total_bucket(merged, 0.53)

    clv_vals = []
    for _, r in merged.iterrows():
        if pd.notnull(r.get('spread_diff')) and abs(r['spread_diff']) >= SPREAD_ACTION_MIN and not is_blowout_risk_row(r, fallback_snaps):
            if pd.notnull(r.get('close_spread')) and pd.notnull(r.get('spread_line')):
                clv_vals.append((r['close_spread'] - r['spread_line']) if r['spread_diff'] >= SPREAD_ACTION_MIN else (r['spread_line'] - r['close_spread']))
        if pd.notnull(r.get('close_total')) and pd.notnull(r.get('total_line')):
            if r.get('prob_over_market', 0) >= 0.53:
                clv_vals.append(r['close_total'] - r['total_line'])
            elif r.get('prob_under_market', 0) >= 0.53:
                clv_vals.append(r['total_line'] - r['close_total'])

    avg_clv = f"{np.mean(clv_vals):+.2f} pts" if clv_vals else "—"
    beat_clv = f"{sum(1 for v in clv_vals if v > 0)}/{len(clv_vals)}" if clv_vals else "—"

    txt = "\n### 📈 Opening Line & CLV Tracker *(Tuesday Openers vs. Sunday Close)*\n"
    txt += f"- **Opening Spreads ($\\ge {SPREAD_ACTION_MIN}$ pts):** {fmt_rec(sp_hits, sp_tot)[0]} ({fmt_rec(sp_hits, sp_tot)[1]})\n"
    txt += f"- **Opening Totals ($\\ge 53\\%$):** {fmt_rec(tot_hits, tot_tot)[0]} ({fmt_rec(tot_hits, tot_tot)[1]})\n"
    txt += f"- **Closing Line Value (CLV):** `{avg_clv}` avg line move ({beat_clv} beat closing line)\n\n"
    return txt

def log_and_score():
    print("Executing v5.0 Forward Tracking & CLV Grading...")
    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    qb_ratings_path = os.path.join(config.DATA_DIR, 'current_qb_ratings.csv')
    
    hist_totals_path = os.path.join(config.LOGS_DIR, 'historical_totals_log.csv')
    hist_spreads_path = os.path.join(config.LOGS_DIR, 'historical_spreads_log.csv')
    open_lines_path = os.path.join(config.LOGS_DIR, 'opening_lines.csv')
    open_picks_path = os.path.join(config.LOGS_DIR, 'opening_picks_log.csv')

    if not os.path.exists(totals_path) or not os.path.exists(spreads_path):
        return

    latest_totals = pd.read_csv(totals_path)
    latest_spreads = pd.read_csv(spreads_path)
    schedules = pd.read_csv(sched_path)

    fallback_snaps = {}
    if os.path.exists(qb_ratings_path):
        try:
            qbr = pd.read_csv(qb_ratings_path)
            fallback_snaps = dict(zip(qbr['qb_key'], qbr['career_snaps']))
        except Exception:
            pass

    if len(latest_totals) > 0 and len(latest_spreads) > 0:
        curr_open = pd.merge(latest_spreads[['game_id', 'spread_line']], latest_totals[['game_id', 'total_line']], on='game_id', how='outer')
        update_opening_lines(open_lines_path, curr_open)

    unstarted_ids = get_unstarted_game_ids(schedules)
    fresh_totals = latest_totals[latest_totals['game_id'].isin(unstarted_ids)]
    fresh_spreads = latest_spreads[latest_spreads['game_id'].isin(unstarted_ids)]

    lock_opening_picks(open_picks_path, fresh_spreads, fresh_totals)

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
    scored_spreads['actual_winner'] = np.where(
        scored_spreads['actual_margin'] > 0, scored_spreads['home_team'],
        np.where(scored_spreads['actual_margin'] < 0, scored_spreads['away_team'], 'TIE')
    )
    non_ties = scored_spreads[scored_spreads['actual_winner'] != 'TIE'].copy()
    non_ties['su_hit'] = non_ties['projected_winner'] == non_ties['actual_winner']
    non_ties['is_dog_pick'] = non_ties.apply(is_dog_pick, axis=1)

    su_all_h, su_all_t = int(non_ties['su_hit'].sum()), len(non_ties)
    dog_df = non_ties[non_ties['is_dog_pick']]
    fav_df = non_ties[~non_ties['is_dog_pick']]
    fav70_df = fav_df[fav_df['win_probability'] >= 0.70]
    fav62_df = fav_df[(fav_df['win_probability'] >= 0.62) & (fav_df['win_probability'] < 0.70)]
    fav50_df = fav_df[fav_df['win_probability'] < 0.62]

    sp_ext_h, sp_ext_t = score_spread_bucket(scored_spreads, 5.0, 999.0, fallback_snaps)
    sp_str_h, sp_str_t = score_spread_bucket(scored_spreads, 3.5, 5.0, fallback_snaps)
    sp_mod_h, sp_mod_t = score_spread_bucket(scored_spreads, 2.0, 3.5, fallback_snaps)
    sp_all_h, sp_all_t = score_spread_bucket(scored_spreads, SPREAD_ACTION_MIN, 999.0, fallback_snaps)

    tot_ext_h, tot_ext_t = score_total_bucket(scored_totals, 0.58)
    tot_str_h, tot_str_t = score_total_bucket(scored_totals, 0.55, 0.58)
    tot_mod_h, tot_mod_t = score_total_bucket(scored_totals, 0.53, 0.55)
    tot_all_h, tot_all_t = score_total_bucket(scored_totals, 0.53)

    margin_mae = mean_absolute_error(scored_spreads['actual_margin'], scored_spreads['proj_margin'])
    total_mae = mean_absolute_error(scored_totals[config.TARGET_COL], scored_totals['projected_fair_total'])

    report = "## 🏆 Season Scorecard by Signal Tier\n\n"
    report += "| Signal Tier | Record | Win % |\n|-------------|:------:|:-----:|\n"
    report += f"| **All Outright Winners** *(Margin MAE: {margin_mae:.2f})* | {fmt_rec(su_all_h, su_all_t)[0]} | {fmt_rec(su_all_h, su_all_t)[1]} |\n"
    report += f"| 💎 **Heavy Favs (70%+ Win Prob)** | {fmt_rec(int(fav70_df['su_hit'].sum()), len(fav70_df))[0]} | {fmt_rec(int(fav70_df['su_hit'].sum()), len(fav70_df))[1]} |\n"
    report += f"| 👑 **Solid Favs (62%–69% Win Prob)** | {fmt_rec(int(fav62_df['su_hit'].sum()), len(fav62_df))[0]} | {fmt_rec(int(fav62_df['su_hit'].sum()), len(fav62_df))[1]} |\n"
    report += f"| 👉 **Mild Favs (50%–61% Win Prob)** | {fmt_rec(int(fav50_df['su_hit'].sum()), len(fav50_df))[0]} | {fmt_rec(int(fav50_df['su_hit'].sum()), len(fav50_df))[1]} |\n"
    report += f"| 🐶 **Underdog Outright Flips** | {fmt_rec(int(dog_df['su_hit'].sum()), len(dog_df))[0]} | {fmt_rec(int(dog_df['su_hit'].sum()), len(dog_df))[1]} |\n"
    report += f"| **Actionable Spreads ($\\ge {SPREAD_ACTION_MIN}$ pts)** | {fmt_rec(sp_all_h, sp_all_t)[0]} | {fmt_rec(sp_all_h, sp_all_t)[1]} |\n"
    report += f"| 💎 **Extreme Spreads ($\\ge 5.0$ pts)** | {fmt_rec(sp_ext_h, sp_ext_t)[0]} | {fmt_rec(sp_ext_h, sp_ext_t)[1]} |\n"
    report += f"| 🔥 **Strong Spreads (3.5–4.9 pts)** | {fmt_rec(sp_str_h, sp_str_t)[0]} | {fmt_rec(sp_str_h, sp_str_t)[1]} |\n"
    report += f"| ⚪ **Moderate Spreads (2.0–3.4 pts) [Filtered]** | {fmt_rec(sp_mod_h, sp_mod_t)[0]} | {fmt_rec(sp_mod_h, sp_mod_t)[1]} |\n"
    report += f"| **All Totals ($\\ge 53\\%$)** *(Total MAE: {total_mae:.2f})* | {fmt_rec(tot_all_h, tot_all_t)[0]} | {fmt_rec(tot_all_h, tot_all_t)[1]} |\n"
    report += f"| 💎 **High-Conviction Totals ($\\ge 58\\%$)** | {fmt_rec(tot_ext_h, tot_ext_t)[0]} | {fmt_rec(tot_ext_h, tot_ext_t)[1]} |\n"
    report += f"| 🔥 **Solid Totals (55%–57%)** | {fmt_rec(tot_str_h, tot_str_t)[0]} | {fmt_rec(tot_str_h, tot_str_t)[1]} |\n"
    report += f"| 👉 **Moderate Totals (53%–54%)** | {fmt_rec(tot_mod_h, tot_mod_t)[0]} | {fmt_rec(tot_mod_h, tot_mod_t)[1]} |\n\n"

    report += compute_opening_clv_summary(open_picks_path, schedules, fallback_snaps)

    report += "### 📅 Performance by Week\n\n"
    report += "| Week | Games | Outright Winners | Actionable Spreads (>=3.5) | Totals Calls |\n|:----:|:-----:|:----------------:|:---------------------------:|:------------:|\n"
    for wk in sorted(scored_spreads['week'].dropna().unique(), reverse=True):
        wk_nt = non_ties[non_ties['week'] == wk]
        wk_sp, wk_tot = scored_spreads[scored_spreads['week'] == wk], scored_totals[scored_totals['week'] == wk]
        w_su_h, w_su_t = int(wk_nt['su_hit'].sum()), len(wk_nt)
        w_sp_h, w_sp_t = score_spread_bucket(wk_sp, SPREAD_ACTION_MIN, 999.0, fallback_snaps)
        w_tot_h, w_tot_t = score_total_bucket(wk_tot, 0.53)
        pct_str = f"({(w_su_h/w_su_t)*100:.0f}%)" if w_su_t > 0 else "—"
        report += f"| Week {int(wk)} | {len(wk_sp)} | **{w_su_h}–{w_su_t - w_su_h}** {pct_str} | {f'{w_sp_h}–{w_sp_t - w_sp_h}' if w_sp_t > 0 else '—'} | {f'{w_tot_h}–{w_tot_t - w_tot_h}' if w_tot_t > 0 else '—'} |\n"

    tot_pull = [c for c in ['game_id', 'total_line', 'projected_fair_total', 'prob_over_market', 'prob_under_market'] if c in scored_totals.columns]
    overlap = [c for c in tot_pull if c in scored_spreads.columns and c != 'game_id']
    graded_games = pd.merge(scored_spreads.drop(columns=overlap), scored_totals[tot_pull], on='game_id', how='left')
    graded_games = graded_games.sort_values(by=['season', 'week', 'game_id'], ascending=[False, False, True]).head(16)

    report += "\n### 📋 Recently Graded Games (Auto-Scored)\n\n"
    report += "| Wk | Matchup | Projected | Actual Final | Winner | Spread | Total |\n|:--:|---------|:---------:|:------------:|:------:|:------:|:-----:|\n"
    for _, r in graded_games.iterrows():
        away, home = r['away_team'], r['home_team']
        proj_str = f"{away} {r['proj_away_score']:.1f}-{r['proj_home_score']:.1f} {home}"
        act_str = f"**{away} {int(r['away_score'])}-{int(r['home_score'])} {home}**"
        if r['actual_winner'] == 'TIE':
            su_str = "➖ TIE"
        else:
            hit_su = r['projected_winner'] == r['actual_winner']
            su_str = f"{'✅' if hit_su else '❌'} {'🐶' if is_dog_pick(r) else ''}{r['projected_winner']}"

        diff, mkt, act_m = r.get('spread_diff'), r.get('spread_line'), r['actual_margin']
        if pd.notnull(diff) and pd.notnull(mkt) and abs(diff) >= SPREAD_ACTION_MIN:
            if is_blowout_risk_row(r, fallback_snaps):
                sp_badge = "⚠️ PASS (Blowout Risk)"
            else:
                tier = "💎" if abs(diff) >= 5.0 else "🔥"
                pick = (f"{home} -{abs(mkt):.1f}" if mkt > 0 else f"{home} +{abs(mkt):.1f}") if diff >= SPREAD_ACTION_MIN else (f"{away} +{abs(mkt):.1f}" if mkt > 0 else f"{away} -{abs(mkt):.1f}")
                hit = (act_m > mkt) if diff >= SPREAD_ACTION_MIN else (act_m < mkt)
                sp_badge = f"➖ {pick}" if act_m == mkt else (f"{'✅' if hit else '❌'} {tier}{pick}")
        else:
            sp_badge = "⚪ PASS"

        tl, act_t = r.get('total_line'), r[config.TARGET_COL]
        p_over, p_under = r.get('prob_over_market', 0), r.get('prob_under_market', 0)
        if pd.notnull(tl) and (p_over >= 0.53 or p_under >= 0.53):
            prob = max(p_over, p_under)
            tier = "💎" if prob >= 0.58 else ("🔥" if prob >= 0.55 else "👉")
            side = "O" if p_over >= 0.53 else "U"
            hit = (act_t > tl) if side == "O" else (act_t < tl)
            tot_badge = f"➖ {side} {tl:.1f}" if act_t == tl else (f"{'✅' if hit else '❌'} {tier}{side} {tl:.1f}")
        else:
            tot_badge = "⚪ PASS"

        report += f"| Wk {int(r['week'])} | {away} @ {home} | {proj_str} | {act_str} | {su_str} | {sp_badge} | {tot_badge} |\n"

    with open(report_path, 'w') as f:
        f.write(report)
    print(f"v5.0 CLV & performance scorecard written: {report_path}")

if __name__ == "__main__":
    log_and_score()
