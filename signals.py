import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timezone, timedelta
import config
from live_rosters import get_live_starters
from prediction_markets import fetch_prediction_markets

SPREAD_ACTION_MIN = 3.5
PM_EV_MIN = 0.03
TOTAL_PROB_MIN = 0.53

def clean_str(val):
    if pd.isna(val): return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s

def format_spread_team(team, home, spread_line):
    if pd.isna(spread_line): return "No Line"
    if spread_line == 0: return f"{team} PK"
    return f"{team} {-spread_line:+.1f}" if team == home else f"{team} {spread_line:+.1f}"

def format_kickoff_cst(weekday, gametime):
    day_map = {'sunday': 'Sun', 'monday': 'Mon', 'tuesday': 'Tue', 'wednesday': 'Wed', 'thursday': 'Thu', 'friday': 'Fri', 'saturday': 'Sat'}
    day_str = day_map.get(str(weekday).strip().lower(), '') if pd.notnull(weekday) else ''
    if pd.isna(gametime) or ':' not in str(gametime): return day_str
    try:
        hh, mm = map(int, str(gametime).strip().split(':')[:2])
        cst_hh = (hh - 1) % 24
        ampm = 'a' if cst_hh < 12 else 'p'
        disp_hh = 12 if (cst_hh % 12 == 0) else (cst_hh % 12)
        return f"{day_str} {disp_hh}:{mm:02d}{ampm}".strip()
    except Exception:
        return day_str

def format_weather_badge(row):
    if row.get('is_dome') == 1:
        return "🏟️"
    temp, wind, precip = row.get('temp'), row.get('wind'), row.get('precip', 0.0)
    if pd.notnull(precip) and precip >= 0.03:
        sky = "❄️" if (pd.notnull(temp) and temp <= 33) else "🌧️"
    elif pd.notnull(temp) and temp <= 36:
        sky = "🥶"
    else:
        sky = "🌤️"
    parts = [f"{sky}{int(round(temp))}°"] if pd.notnull(temp) else [sky]
    if pd.notnull(wind) and wind >= 12:
        parts.append(f"💨{int(round(wind))}")
    return " ".join(parts)

def _match_kalshi_spread(ladder, team, target_abs_spread):
    if not ladder:
        return None
    best = None
    best_dist = 999.0
    for item in ladder:
        dist = abs(item['strike'] - target_abs_spread)
        if dist <= 1.5 and dist < best_dist:
            best_dist = dist
            best = item
    if best is None:
        return None
    if best['team'] == team:
        price = best.get('yes_ask')
        label = f"{team} -{best['strike']:.1f}"
    else:
        price = best.get('no_ask')
        label = f"{team} +{best['strike']:.1f}"
    if price is None:
        return None
    return f"K: {label} @{price*100:.0f}¢"

def _match_poly_spread(ladder, team, target_abs_spread):
    if not ladder:
        return None
    best = None
    best_dist = 999.0
    for item in ladder:
        dist = abs(abs(item['line']) - target_abs_spread)
        if dist <= 1.5 and dist < best_dist:
            best_dist = dist
            best = item
    if best is None:
        return None
    if best['team0'] == team:
        price = best['p0']
    elif best['team1'] == team:
        price = best['p1']
    else:
        return None
    return f"P: {price*100:.0f}¢"

def _match_pm_total(pm_entry, is_over, target_total):
    parts = []
    k_ladder = pm_entry.get('kalshi_total_ladder', [])
    if k_ladder:
        best_k = min(k_ladder, key=lambda x: abs(x['strike'] - target_total))
        if abs(best_k['strike'] - target_total) <= 2.0:
            kp = best_k.get('yes_ask') if is_over else best_k.get('no_ask')
            if kp is not None:
                parts.append(f"K:{'O' if is_over else 'U'}{best_k['strike']:.1f}@{kp*100:.0f}¢")

    p_ladder = pm_entry.get('poly_total_ladder', [])
    if p_ladder:
        best_p = min(p_ladder, key=lambda x: abs(x['strike'] - target_total))
        if abs(best_p['strike'] - target_total) <= 2.0:
            pp = best_p.get('over_ask') if is_over else best_p.get('under_ask')
            if pp is not None:
                parts.append(f"P:{'O' if is_over else 'U'}{best_p['strike']:.1f}@{pp*100:.0f}¢")

    return " / ".join(parts) if parts else "—"

def wrap_collapsible_sections(scoring_md):
    lines = scoring_md.splitlines()
    out, in_tier_table, in_graded_table = [], False, False
    for line in lines:
        if line.startswith("## 🏆 Season Scorecard by Signal Tier"):
            out.append("<details>\n<summary><b>🏆 Season Scorecard by Signal Tier (Tap to Expand)</b></summary>\n")
            in_tier_table = True
            continue
        elif line.startswith("### 📅 Performance by Week"):
            if in_tier_table:
                out.append("\n</details>\n")
                in_tier_table = False
            out.append(line)
            continue
        elif line.startswith("### 📋 Recently Graded Games"):
            out.append("\n<details>\n<summary><b>📋 Recently Graded Games (Tap to Expand)</b></summary>\n")
            in_graded_table = True
            continue
        out.append(line)
    if in_tier_table or in_graded_table:
        out.append("\n</details>\n")
    return "\n".join(out)

def generate_master_signals():
    print("Generating v5.0 Prediction Market + Sportsbook Master Dashboard...")
    for legacy in ['high_confidence_signals.md', 'spread_signals.md', 'backtest_audit.md']:
        lp = os.path.join(config.REPORTS_DIR, legacy)
        if os.path.exists(lp): os.remove(lp)

    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    qb_ratings_path = os.path.join(config.DATA_DIR, 'current_qb_ratings.csv')
    
    totals_df = pd.read_csv(totals_path)
    spreads_df = pd.read_csv(spreads_path)
    schedules = pd.read_csv(sched_path)
    live_starters = get_live_starters(schedules)

    if len(spreads_df) == 0 or len(totals_df) == 0:
        print("Offseason / no upcoming games. Skipping dashboard build.")
        return

    qb_snaps_map = {}
    if os.path.exists(qb_ratings_path):
        try:
            qbr = pd.read_csv(qb_ratings_path)
            qb_snaps_map = dict(zip(qbr['qb_key'], qbr['career_snaps']))
        except Exception:
            pass

    current_week = int(spreads_df['week'].min())
    spreads_df = spreads_df[spreads_df['week'] == current_week].copy()
    totals_df = totals_df[totals_df['week'] == current_week].copy()

    cols_to_pull = ['game_id', 'total_line', 'projected_fair_total', 'market_diff', 'prob_over_market', 'prob_under_market']
    existing_pull = [c for c in cols_to_pull if c in totals_df.columns]
    overlap = [c for c in existing_pull if c in spreads_df.columns and c != 'game_id']
    master_df = pd.merge(spreads_df.drop(columns=overlap), totals_df[existing_pull], on='game_id', how='inner')

    sched_meta_cols = [c for c in ['game_id', 'gameday', 'weekday', 'gametime', 'location', 'home_qb_name', 'away_qb_name'] if c in schedules.columns]
    if len(sched_meta_cols) > 1:
        sched_meta = schedules[sched_meta_cols].drop_duplicates(subset=['game_id'])
        overlap_meta = [c for c in sched_meta_cols if c in master_df.columns and c != 'game_id']
        if overlap_meta: master_df = master_df.drop(columns=overlap_meta)
        master_df = pd.merge(master_df, sched_meta, on='game_id', how='left')

    day_order = {'thursday': 0, 'friday': 1, 'saturday': 2, 'sunday': 3, 'monday': 4, 'tuesday': 5, 'wednesday': 6}
    master_df['_day_rank'] = master_df['weekday'].astype(str).str.lower().str.strip().map(day_order).fillna(3)
    master_df['_time_rank'] = master_df['gametime'].fillna('13:00').astype(str)
    master_df = master_df.sort_values(by=['_day_rank', '_time_rank', 'game_id'])

    pm_quotes = fetch_prediction_markets(master_df)
    kalshi_matched = sum(1 for v in pm_quotes.values() if v.get('kalshi_home_ask') is not None)
    poly_matched = sum(1 for v in pm_quotes.values() if v.get('poly_home_ask') is not None)

    open_spreads, open_totals = {}, {}
    open_path = os.path.join(config.LOGS_DIR, 'opening_lines.csv')
    if os.path.exists(open_path):
        try:
            op = pd.read_csv(open_path).drop_duplicates(subset=['game_id'], keep='first')
            open_spreads = dict(zip(op['game_id'], op['spread_line']))
            open_totals = dict(zip(op['game_id'], op['total_line']))
        except Exception:
            pass

    total_games = len(master_df)
    spreads_loaded = int(master_df['spread_line'].notnull().sum()) if 'spread_line' in master_df.columns else 0
    totals_loaded = int(master_df['total_line'].notnull().sum()) if 'total_line' in master_df.columns else 0

    cst_now = datetime.now(timezone(timedelta(hours=-6)))
    timestamp_str = cst_now.strftime("%a, %b %d, %Y • %I:%M %p CST")

    pm_value_rows = []
    marquee_edges = []
    spread_table_rows = []
    total_table_rows = []
    winner_table_rows = []
    slate_table_rows = []
    blowout_risk_notes = []
    sharp_alerts = []
    injury_alerts = []
    qb_alerts = []

    for _, row in master_df.iterrows():
        gid, away, home = row['game_id'], row['away_team'], row['home_team']
        pm_key = f"{away}@{home}"
        pm_entry = pm_quotes.get(pm_key, {})

        away_qb = str(row.get('away_qb_display', live_starters.get(away, ''))).replace("(DEBUT)", "(Low Snaps)")
        home_qb = str(row.get('home_qb_display', live_starters.get(home, ''))).replace("(DEBUT)", "(Low Snaps)")
        kickoff_str = format_kickoff_cst(row.get('weekday'), row.get('gametime'))
        is_neutral = str(row.get('location', '')).strip().lower() == 'neutral'
        neutral_badge = " 🌍" if is_neutral else ""
        env_badge = format_weather_badge(row)

        sched_away = config.normalize_qb(clean_str(row.get('away_qb_name')))
        sched_home = config.normalize_qb(clean_str(row.get('home_qb_name')))
        if sched_away and config.normalize_qb(live_starters.get(away, '')) != sched_away:
            qb_alerts.append(f"- **{away}:** Live consensus has `{live_starters.get(away)}`, schedule lists `{row.get('away_qb_name')}`")
        if sched_home and config.normalize_qb(live_starters.get(home, '')) != sched_home:
            qb_alerts.append(f"- **{home}:** Live consensus has `{live_starters.get(home)}`, schedule lists `{row.get('home_qb_name')}`")

        away_miss = clean_str(row.get('away_missing_display'))
        home_miss = clean_str(row.get('home_missing_display'))
        if away_miss: injury_alerts.append(f"- 🏥 **{away}** *(at {home})*: `{away_miss}`")
        if home_miss: injury_alerts.append(f"- 🏥 **{home}** *(vs {away})*: `{home_miss}`")

        score = f"{away} {row['proj_away_score']:.1f} - {row['proj_home_score']:.1f} {home}"

        h_prob = float(row['home_win_prob'])
        a_prob = float(row['away_win_prob'])
        for side_team, m_prob, k_key, p_key in [
            (home, h_prob, 'kalshi_home_ask', 'poly_home_ask'),
            (away, a_prob, 'kalshi_away_ask', 'poly_away_ask')
        ]:
            k_ask = pm_entry.get(k_key)
            p_ask = pm_entry.get(p_key)
            edges = []
            if k_ask is not None:
                edges.append((m_prob - k_ask, 'Kalshi', k_ask))
            if p_ask is not None:
                edges.append((m_prob - p_ask, 'Poly', p_ask))
            if not edges:
                continue
            best_edge, best_venue, best_price = max(edges, key=lambda x: x[0])
            if best_edge >= PM_EV_MIN:
                icon = "💎" if best_edge >= 0.07 else ("🔥" if best_edge >= 0.045 else "👉")
                dog_badge = " 🐶" if best_price < 0.50 else ""
                k_disp = f"`{k_ask*100:.0f}¢` ({(m_prob-k_ask)*100:+.1f}%)" if k_ask is not None else "—"
                p_disp = f"`{p_ask*100:.0f}¢` ({(m_prob-p_ask)*100:+.1f}%)" if p_ask is not None else "—"
                pm_value_rows.append({
                    'time': f"`{kickoff_str}`",
                    'matchup': f"**{away} @ {home}**",
                    'contract': f"{icon} **{side_team} YES**{dog_badge}",
                    'model': f"**{m_prob*100:.1f}%**",
                    'kalshi': k_disp,
                    'poly': p_disp,
                    'best': f"**{best_edge*100:+.1f}%** ({best_venue})",
                    'sort': best_edge
                })
                if best_edge >= 0.05:
                    marquee_edges.append({
                        'market': 'ML (PM)', 'matchup': f"**{away} @ {home}**",
                        'pick': f"**{side_team} YES**{dog_badge}",
                        'book': f"`{best_price*100:.0f}¢` ({best_venue})",
                        'model': f"`{m_prob*100:.1f}%`",
                        'edge': f"**{best_edge*100:+.1f}% EV**",
                        'prob': f"{m_prob*100:.1f}% Win",
                        'sort': best_edge * 100.0
                    })

        proj_win, win_prob, mkt_margin = row['projected_winner'], row['win_probability'], row.get('spread_line')
        win_edge = row.get('win_edge')
        edge_w_str = f"+{win_edge * 100:.1f}%" if (pd.notnull(win_edge) and win_edge >= 0.01) else "—"
        is_dog_flip = pd.notnull(mkt_margin) and mkt_margin != 0 and (proj_win != (home if mkt_margin > 0 else away))

        if is_dog_flip:
            winner_disp = f"🐶 **{proj_win}** ({win_prob * 100:.0f}%)"
            winner_table_rows.append({
                'tier': '🐶 **DOG FLIP**', 'pick': f"**{proj_win}**", 'opp': away if proj_win == home else home,
                'prob': f"**{win_prob * 100:.0f}%**", 'edge': f"**{edge_w_str}**", 'time': f"`{kickoff_str}`", 'sort': win_prob + 1.0
            })
        elif win_prob >= 0.70:
            winner_disp = f"💎 **{proj_win}** ({win_prob * 100:.0f}%)"
            winner_table_rows.append({
                'tier': '💎 **HEAVY FAV**', 'pick': f"**{proj_win}**", 'opp': away if proj_win == home else home,
                'prob': f"**{win_prob * 100:.0f}%**", 'edge': edge_w_str, 'time': f"`{kickoff_str}`", 'sort': win_prob
            })
        elif win_prob >= 0.62:
            winner_disp = f"👑 **{proj_win}** ({win_prob * 100:.0f}%)"
        else:
            winner_disp = f"👉 **{proj_win}** ({win_prob * 100:.0f}%)"

        spread_call, is_blowout_risk, is_sharp_sp = "⚪ PASS", False, False
        open_s = open_spreads.get(gid)
        if pd.notnull(mkt_margin) and pd.notnull(row.get('spread_diff')):
            diff = row['spread_diff']
            cov_prob = row.get('spread_cover_prob', 0.5)
            pick_team = home if diff >= 0 else away
            pick_str = format_spread_team(pick_team, home, mkt_margin)
            mkt_home = format_spread_team(home, home, mkt_margin)

            implied_fair_margin = float(mkt_margin) + float(diff)
            model_fair_line = format_spread_team(pick_team, home, implied_fair_margin)

            sp_move_str = ""
            if pd.notnull(open_s) and abs(mkt_margin - open_s) >= 0.5:
                open_str = format_spread_team(pick_team, home, open_s).replace(f"{pick_team} ", "")
                sp_move_str = f" *(was {open_str})*"
                if abs(mkt_margin - open_s) >= 2.5:
                    is_sharp_sp = True
                    sharp_alerts.append(f"- 🚨 **{away} @ {home}:** Spread swung `{abs(mkt_margin - open_s):.1f} pts` (currently `{mkt_home}`)")

            abs_diff = abs(diff)
            is_dog_pick = (diff < 0 and mkt_margin > 0) or (diff > 0 and mkt_margin < 0)

            if is_dog_pick and abs(mkt_margin) >= 7.0:
                dog_qb = away_qb if pick_team == away else home_qb
                stored_snaps = row.get('away_qb_snaps') if pick_team == away else row.get('home_qb_snaps')
                snaps = int(stored_snaps) if pd.notnull(stored_snaps) else qb_snaps_map.get(config.normalize_qb(dog_qb), 0)
                if "(Low Snaps)" in dog_qb or snaps < 150:
                    is_blowout_risk = True
                    spread_call = "⚠️ PASS (Blowout Risk)"
                    blowout_risk_notes.append(f"**{pick_str}** (+{abs_diff:.1f} pts){sp_move_str} vs. {home if pick_team == away else away} (*{dog_qb} tail-risk*)")

            if not is_blowout_risk:
                if abs_diff >= SPREAD_ACTION_MIN:
                    icon = "💎" if abs_diff >= 5.0 else "🔥"
                    spread_call = f"{icon} **{pick_str}**"
                    k_sp = _match_kalshi_spread(pm_entry.get('kalshi_spread_ladder', []), pick_team, abs(mkt_margin))
                    p_sp = _match_poly_spread(pm_entry.get('poly_spread_ladder', []), pick_team, abs(mkt_margin))
                    pm_sp_str = " / ".join([x for x in (k_sp, p_sp) if x]) or "—"

                    spread_table_rows.append({
                        'time': f"`{kickoff_str}`",
                        'matchup': f"**{away} @ {home}**",
                        'pick': f"**{pick_str}**",
                        'book': f"`{pick_str}`",
                        'model': f"`{model_fair_line}`",
                        'edge': f"**+{abs_diff:.1f} pts**",
                        'cov': f"{cov_prob * 100:.1f}%",
                        'pm': pm_sp_str,
                        'sort': abs_diff
                    })

                    if abs_diff >= 4.5:
                        marquee_edges.append({
                            'market': 'SPREAD', 'matchup': f"**{away} @ {home}**", 'pick': f"**{pick_str}**",
                            'book': f"`{pick_str}`", 'model': f"`{model_fair_line}`", 'edge': f"**+{abs_diff:.1f} pts**",
                            'prob': f"{cov_prob * 100:.1f}% Cal. Cov", 'sort': abs_diff
                        })
                else:
                    spread_call = "⚪ PASS"

        total_call = "⚪ PASS"
        open_t = open_totals.get(gid)
        if pd.notnull(row.get('total_line')) and pd.notnull(row.get('prob_over_market')):
            t_line = float(row['total_line'])
            m_diff = float(row.get('market_diff', 0.0))
            implied_fair_tot = t_line + m_diff
            p_over, p_under = float(row['prob_over_market']), float(row['prob_under_market'])
            
            tot_move_str = ""
            if pd.notnull(open_t) and abs(t_line - open_t) >= 0.5:
                tot_move_str = f" *(was {open_t:.1f} {'📈' if t_line > open_t else '📉'})*"
                if abs(t_line - open_t) >= 3.0:
                    sharp_alerts.append(f"- 🚨 **{away} @ {home}:** Total swung `{abs(t_line - open_t):.1f} pts` ({open_t:.1f} -> {t_line:.1f})")

            if p_over >= TOTAL_PROB_MIN or p_under >= TOTAL_PROB_MIN:
                is_over = p_over >= p_under
                prob = p_over if is_over else p_under
                total_dir = "OVER" if is_over else "UNDER"
                icon = "💎" if prob >= 0.58 else ("🔥" if prob >= 0.55 else "👉")
                total_call = f"{icon} **{total_dir} {t_line:.1f}**"
                diff_pts = abs(m_diff)
                pm_tot_str = _match_pm_total(pm_entry, is_over, t_line)
                w_notes = f"{env_badge} {tot_move_str}".strip()

                total_table_rows.append({
                    'time': f"`{kickoff_str}`",
                    'matchup': f"**{away} @ {home}**",
                    'pick': f"**{total_dir} {t_line:.1f}**",
                    'book': f"`{t_line:.1f}`",
                    'model': f"`{implied_fair_tot:.1f}`",
                    'edge': f"**+{diff_pts:.1f} pts**",
                    'prob': f"{prob * 100:.1f}%",
                    'pm': f"{pm_tot_str} {w_notes}".strip(),
                    'sort': prob * 100.0 + diff_pts
                })

                if prob >= 0.55 or diff_pts >= 4.5:
                    marquee_edges.append({
                        'market': 'TOTAL', 'matchup': f"**{away} @ {home}**", 'pick': f"**{total_dir} {t_line:.1f}**",
                        'book': f"`{t_line:.1f}`", 'model': f"`{implied_fair_tot:.1f}`", 'edge': f"**+{diff_pts:.1f} pts**",
                        'prob': f"{prob * 100:.1f}% Cal. Prob", 'sort': diff_pts
                    })

        sharp_badge = " 🚨" if (is_sharp_sp or (pd.notnull(open_t) and abs(row.get('total_line', 0) - open_t) >= 3.0)) else ""
        slate_table_rows.append({
            'kickoff': f"`{kickoff_str}` {env_badge}{neutral_badge}{sharp_badge}".strip(),
            'matchup': f"{away} ({away_qb}) @ {home} ({home_qb})",
            'score': score,
            'winner': winner_disp,
            'spread': spread_call,
            'total': total_call
        })

    pm_value_rows.sort(key=lambda x: x['sort'], reverse=True)
    spread_table_rows.sort(key=lambda x: x['sort'], reverse=True)
    total_table_rows.sort(key=lambda x: x['sort'], reverse=True)
    winner_table_rows.sort(key=lambda x: x['sort'], reverse=True)
    marquee_edges.sort(key=lambda x: x['sort'], reverse=True)

    dashboard = f"# 🏈 NFL Quant Dashboard (v5.0 + Kalshi & Polymarket) — Week {current_week}\n\n"
    dashboard += f"**Updated:** `{timestamp_str}` • **ESPN:** `{spreads_loaded}/{total_games} Lines` • **Kalshi:** `{kalshi_matched}/{total_games}` • **Polymarket:** `{poly_matched}/{total_games}`\n\n"
    dashboard += "---\n\n"

    dashboard += "### 🏦 Prediction Market Value Board (Kalshi & Polymarket — Moneyline +EV)\n"
    dashboard += "*Highest-performing signal (`71.4%` Live SU). Comparing calibrated Win Prob vs. live YES share prices.*\n\n"
    if pm_value_rows:
        dashboard += "| Kickoff | Matchup | Contract | Model % | Kalshi ¢ | Polymarket ¢ | Best Edge |\n"
        dashboard += "|:-------:|---------|:--------:|:-------:|:--------:|:------------:|:---------:|\n"
        for p in pm_value_rows:
            dashboard += f"| {p['time']} | {p['matchup']} | {p['contract']} | {p['model']} | {p['kalshi']} | {p['poly']} | {p['best']} |\n"
        dashboard += "\n"
    else:
        dashboard += "*No Moneyline contracts currently exceed `+3.0%` EV against live Kalshi/Polymarket asks.*\n\n"

    if marquee_edges:
        dashboard += "### 💎 Top Overall Discrepancies This Week\n"
        dashboard += "| Market | Matchup | Pick | Market Price | Model Fair | Edge | Confidence |\n"
        dashboard += "|:------:|---------|:----:|:------------:|:----------:|:----:|:----------:|\n"
        for m in marquee_edges[:8]:
            dashboard += f"| {m['market']} | {m['matchup']} | {m['pick']} | {m['book']} | {m['model']} | {m['edge']} | {m['prob']} |\n"
        dashboard += "\n"

    dashboard += "---\n\n"

    dashboard += "## 🎯 Calibrated Spread & Total Boards\n\n"
    dashboard += f"### 📐 Actionable Spread Edges ($\\ge {SPREAD_ACTION_MIN}$ pts • Low-Edge `2.0–3.4` Filtered Out)\n"
    if spread_table_rows:
        dashboard += "| Kickoff | Matchup | Pick | Book | Model Fair | Edge | Cal. Cov % | Kalshi / Poly |\n"
        dashboard += "|:-------:|---------|:----:|:----:|:----------:|:----:|:----------:|:-------------:|\n"
        for s in spread_table_rows:
            dashboard += f"| {s['time']} | {s['matchup']} | {s['pick']} | {s['book']} | {s['model']} | {s['edge']} | {s['cov']} | {s['pm']} |\n"
        dashboard += "\n"
    else:
        dashboard += f"*No spread edges meeting the $\\ge {SPREAD_ACTION_MIN}$ pt threshold active this week.*\n\n"

    if blowout_risk_notes:
        dashboard += "*⚠️ Blowout Pass Filter:* " + " • ".join(blowout_risk_notes) + "\n\n"

    dashboard += f"### 🔢 Actionable Totals ($\\ge {TOTAL_PROB_MIN*100:.0f}\\%$ Empirical OOF Calibrated)\n"
    if total_table_rows:
        dashboard += "| Kickoff | Matchup | Pick | Book | Model Fair | Edge | Cal. Prob | PM / Weather |\n"
        dashboard += "|:-------:|---------|:----:|:----:|:----------:|:----:|:---------:|:------------:|\n"
        for t in total_table_rows:
            dashboard += f"| {t['time']} | {t['matchup']} | {t['pick']} | {t['book']} | {t['model']} | {t['edge']} | {t['prob']} | {t['pm']} |\n"
        dashboard += "\n"
    else:
        dashboard += "*No totals currently clear the 53%+ empirical closing-line calibration bar (protecting against market noise).*\n\n"

    dashboard += "---\n\n"

    dashboard += "## 🏆 Outright Winners & Underdog Flips\n"
    if winner_table_rows:
        dashboard += "| Tier | Pick | Opponent | Win Prob | Edge | Kickoff |\n"
        dashboard += "|:----:|:----:|:--------:|:--------:|:----:|:-------:|\n"
        for w in winner_table_rows:
            dashboard += f"| {w['tier']} | {w['pick']} | {w['opp']} | {w['prob']} | {w['edge']} | {w['time']} |\n"
        dashboard += "\n"
    else:
        dashboard += "*No 70%+ outright winners or underdog flips active.*\n\n"

    dashboard += "---\n\n"

    dashboard += f"## 📊 Week {current_week} Full Chronological Slate\n\n"
    dashboard += "| Kickoff & Weather | Matchup (QBs) | Projected Score | Winner | Spread | Total |\n"
    dashboard += "|:------------------|:--------------|:---------------:|:------:|:------:|:-----:|\n"
    for r in slate_table_rows:
        dashboard += f"| {r['kickoff']} | {r['matchup']} | {r['score']} | {r['winner']} | {r['spread']} | {r['total']} |\n"
    dashboard += "\n---\n\n"

    if sharp_alerts or qb_alerts:
        dashboard += "<details>\n<summary><b>🚨 Sharp Market Moves & QB Mismatches (Tap to Expand)</b></summary>\n\n"
        if sharp_alerts:
            dashboard += "### 🚨 Sharp Market Moves\n" + "\n".join(sharp_alerts) + "\n\n"
        if qb_alerts:
            dashboard += "### ⚠️ QB Consensus vs. Schedule Alerts\n" + "\n".join(qb_alerts) + "\n\n"
        dashboard += "</details>\n\n"

    if injury_alerts:
        dashboard += "<details>\n<summary><b>🏥 Non-QB Core Starters Inactive Report (Tap to Expand)</b></summary>\n\n"
        dashboard += "\n".join(injury_alerts) + "\n\n"
        dashboard += "</details>\n\n"

    with open(os.path.join(config.REPORTS_DIR, 'master_signals.md'), 'w') as f:
        f.write(dashboard)

    readme_content = dashboard + "---\n\n"
    scoring_path = os.path.join(config.REPORTS_DIR, 'forward_scoring.md')
    if os.path.exists(scoring_path):
        with open(scoring_path, 'r') as f:
            readme_content += wrap_collapsible_sections(f.read()) + "\n---\n\n"

    bt_sum_path = os.path.join(config.DATA_DIR, 'backtest_summary.json')
    if os.path.exists(bt_sum_path):
        try:
            with open(bt_sum_path, 'r') as f:
                bt = json.load(f)
            readme_content += (
                f"### 🔬 Walk-Forward Backtest Calibration ({bt.get('years', '2022–2026')} • {bt.get('games', 0)} Games)\n"
                f"- **Moneyline Calibration:** `{bt.get('ml_acc_pct', 0)}%` Win Rate • `ECE: {bt.get('ml_ece_pct', 0)}%` • `Brier: {bt.get('ml_brier', 0)}` • **PM +4% EV ROI:** `{bt.get('pm_4pct_roi', 0):+.2f}%`\n"
                f"- **Spreads (`>= 3.5 pts`):** `{bt.get('sp_35_pct', 0)}%` ATS • **Totals Closing-Line Alpha:** `r = {bt.get('tot_r', 0):+.4f}` (`p = {bt.get('tot_p', 1.0):.4f}`) *(Full audit in `reports/backtest_calibration.md`)*\n\n---\n\n"
            )
        except Exception:
            pass

    pr_csv = os.path.join(config.DATA_DIR, 'latest_power_rankings.csv')
    if os.path.exists(pr_csv):
        pr_df = pd.read_csv(pr_csv)
        top5 = " • ".join([f"**#{int(r['rank'])} {r['team']}** ({r['net_epa']:+.3f})" for _, r in pr_df.head(5).iterrows()])
        bot5 = " • ".join([f"**#{int(r['rank'])} {r['team']}** ({r['net_epa']:+.3f})" for _, r in pr_df.tail(5).iterrows()])
        readme_content += "### ⚡ Live 2026 Opponent-Adjusted Power Index *(Full 1–32 in `reports/power_rankings.md`)*\n"
        readme_content += f"- **Top 5:** {top5}\n- **Bottom 5:** {bot5}\n\n---\n\n"

    readme_content += (
        "### ⚙️ v5.0 Quantitative Prediction Market Architecture\n"
        "- **Live Odds & Prediction Markets:** ESPN Public API + **Kalshi** (`KXNFLGAME`, `KXNFLSPREAD`, `KXNFLTOTAL`) + **Polymarket** Gamma API.\n"
        "- **Calibration & Walk-Forward Audit:** Empirical OOF Logistic Calibrators (`win_prob`, `spread_cover`, `total_prob`) + `>= 3.5 pt` Spread Noise Filter.\n"
        "- **Automation:** Daily `4:00 AM CST` • Thu/Mon `5:30 PM CST` • Sun `10:30 AM CST`.\n"
    )
    with open("README.md", 'w') as f:
        f.write(readme_content)
    print("v5.0 Prediction Market + Calibration README.md updated successfully!")

if __name__ == "__main__":
    generate_master_signals()
