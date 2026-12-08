import pandas as pd
import numpy as np
import os
from datetime import datetime, timezone, timedelta
import config
from live_rosters import get_live_starters

BREAKEVEN_PROB = 0.5238  # Standard -110 market line break-even probability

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
    print("Generating Streamlined Mobile-First Dashboard...")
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

    sched_meta_cols = [c for c in ['game_id', 'weekday', 'gametime', 'location', 'home_qb_name', 'away_qb_name'] if c in schedules.columns]
    if len(sched_meta_cols) > 1:
        sched_meta = schedules[sched_meta_cols].drop_duplicates(subset=['game_id'])
        overlap_meta = [c for c in sched_meta_cols if c in master_df.columns and c != 'game_id']
        if overlap_meta: master_df = master_df.drop(columns=overlap_meta)
        master_df = pd.merge(master_df, sched_meta, on='game_id', how='left')

    day_order = {'thursday': 0, 'friday': 1, 'saturday': 2, 'sunday': 3, 'monday': 4, 'tuesday': 5, 'wednesday': 6}
    master_df['_day_rank'] = master_df['weekday'].astype(str).str.lower().str.strip().map(day_order).fillna(3)
    master_df['_time_rank'] = master_df['gametime'].fillna('13:00').astype(str)
    master_df = master_df.sort_values(by=['_day_rank', '_time_rank', 'game_id'])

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

        # 1. OUTRIGHT WINNER CLASSIFICATION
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

        # 2. SPREAD LOGIC
        spread_call, is_blowout_risk, is_sharp_sp = "⚪ PASS", False, False
        open_s = open_spreads.get(gid)
        if pd.notnull(mkt_margin) and pd.notnull(row.get('spread_diff')):
            diff = row['spread_diff']
            cov_prob = row.get('spread_cover_prob', 0.5)
            cov_edge_pct = (cov_prob - BREAKEVEN_PROB) * 100.0 if pd.notnull(cov_prob) else 0.0
            pick_team = home if diff >= 0 else away
            pick_str = format_spread_team(pick_team, home, mkt_margin)
            mkt_home = format_spread_team(home, home, mkt_margin)
            proj_m = row['proj_margin']
            model_fair_line = format_spread_team(pick_team, home, proj_m)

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
                    blowout_risk_notes.append(f"- ⚠️ **{pick_str}** (+{abs_diff:.1f} pts • {cov_edge_pct:+.1f}% Edge){sp_move_str} vs. {home if pick_team == away else away} — *Rookie/backup QB {dog_qb} tail-risk.*")

            if not is_blowout_risk:
                if abs_diff >= 2.0 and cov_prob > BREAKEVEN_PROB:
                    icon = "💎" if abs_diff >= 5.0 else ("🔥" if abs_diff >= 3.5 else "👉")
                    spread_call = f"{icon} **{pick_str}**"
                    notes = f"🐶 Dog Flip ({win_prob * 100:.0f}%)" if is_dog_flip else ("TNF Opener" if "Thu" in kickoff_str else ("MNF Finale" if "Mon" in kickoff_str else "—"))
                    
                    spread_table_rows.append({
                        'time': f"`{kickoff_str}`",
                        'matchup': f"**{away} @ {home}**",
                        'pick': f"**{pick_str}**",
                        'book': f"`{pick_str}`",
                        'model': f"`{model_fair_line}`",
                        'edge': f"**+{abs_diff:.1f} pts**",
                        'cov': f"{cov_prob * 100:.1f}%",
                        'notes': notes,
                        'sort': abs_diff
                    })

                    if abs_diff >= 4.5:
                        marquee_edges.append({
                            'market': 'SPREAD', 'matchup': f"**{away} @ {home}**", 'pick': f"**{pick_str}**",
                            'book': f"`{pick_str}`", 'model': f"`{model_fair_line}`", 'edge': f"**+{abs_diff:.1f} pts**",
                            'prob': f"{cov_prob * 100:.1f}% ({cov_edge_pct:+.1f}%)", 'sort': abs_diff
                        })
                else:
                    spread_call = "⚪ PASS"

        # 3. TOTAL LOGIC
        total_call = "⚪ PASS"
        open_t = open_totals.get(gid)
        if pd.notnull(row.get('total_line')) and pd.notnull(row.get('prob_over_market')):
            t_line = row['total_line']
            fair_tot = row.get('projected_fair_total', t_line)
            p_over, p_under = row['prob_over_market'], row['prob_under_market']
            
            tot_move_str = ""
            if pd.notnull(open_t) and abs(t_line - open_t) >= 0.5:
                tot_move_str = f" *(was {open_t:.1f} {'📈' if t_line > open_t else '📉'})*"
                if abs(t_line - open_t) >= 3.0:
                    sharp_alerts.append(f"- 🚨 **{away} @ {home}:** Total swung `{abs(t_line - open_t):.1f} pts` ({open_t:.1f} -> {t_line:.1f})")

            if p_over >= 0.53 or p_under >= 0.53:
                is_over = p_over >= p_under
                prob = p_over if is_over else p_under
                tot_edge_pct = (prob - BREAKEVEN_PROB) * 100.0
                total_dir = "OVER" if is_over else "UNDER"
                icon = "💎" if prob >= 0.60 else ("🔥" if prob >= 0.56 else "👉")
                total_call = f"{icon} **{total_dir} {t_line:.1f}**"
                diff_pts = abs(fair_tot - t_line)

                w_notes = f"{env_badge} {tot_move_str}".strip()

                total_table_rows.append({
                    'time': f"`{kickoff_str}`",
                    'matchup': f"**{away} @ {home}**",
                    'pick': f"**{total_dir} {t_line:.1f}**",
                    'book': f"`{t_line:.1f}`",
                    'model': f"`{fair_tot:.1f}`",
                    'edge': f"**+{diff_pts:.1f} pts**",
                    'prob': f"{prob * 100:.1f}%",
                    'notes': w_notes if w_notes else "—",
                    'sort': diff_pts
                })

                if diff_pts >= 4.5:
                    marquee_edges.append({
                        'market': 'TOTAL', 'matchup': f"**{away} @ {home}**", 'pick': f"**{total_dir} {t_line:.1f}**",
                        'book': f"`{t_line:.1f}`", 'model': f"`{fair_tot:.1f}`", 'edge': f"**+{diff_pts:.1f} pts**",
                        'prob': f"{prob * 100:.1f}% ({tot_edge_pct:+.1f}%)", 'sort': diff_pts
                    })

        sharp_badge = " 🚨" if (is_sharp_sp or (pd.notnull(open_t) and abs(row.get('total_line', 0) - open_t) >= 3.0)) else ""
        matchup_full = f"{away} @ {home}"
        slate_table_rows.append({
            'kickoff': f"`{kickoff_str}` {env_badge}{neutral_badge}{sharp_badge}".strip(),
            'matchup': matchup_full,
            'score': score,
            'winner': winner_disp,
            'spread': spread_call,
            'total': total_call
        })

    spread_table_rows.sort(key=lambda x: x['sort'], reverse=True)
    total_table_rows.sort(key=lambda x: x['sort'], reverse=True)
    winner_table_rows.sort(key=lambda x: x['sort'], reverse=True)
    marquee_edges.sort(key=lambda x: x['sort'], reverse=True)

    # ---------------- BUILD REVAMPED MOBILE DASHBOARD ----------------
    dashboard = f"# 🏈 NFL Master Dashboard (v4.3 + Live ESPN Odds) — Week {current_week}\n\n"
    dashboard += f"**Updated:** `{timestamp_str}` • **ESPN Live Lines:** `{spreads_loaded}/{total_games} Spreads` / `{totals_loaded}/{total_games} Totals`\n\n"
    dashboard += "---\n\n"

    # 1. MARQUEE EDGES TABLE (Top Discrepancies)
    dashboard += "### 💎 Marquee Discrepancies of the Week (Top Priority Edges)\n"
    if marquee_edges:
        dashboard += "| Market | Matchup | Pick | Book Line | Model Fair Line | Edge (Pts) | Cover Prob (Edge %) |\n"
        dashboard += "|:------:|---------|:----:|:---------:|:---------------:|:----------:|:-------------------:|\n"
        for m in marquee_edges:
            dashboard += f"| {m['market']} | {m['matchup']} | {m['pick']} | {m['book']} | {m['model']} | {m['edge']} | {m['prob']} |\n"
        dashboard += "\n"
    else:
        dashboard += "*Lines are tightly priced; no extreme discrepancies ($\ge 4.5$ pts) detected.*\n\n"

    dashboard += "---\n\n"

    # 2. ACTIONABLE SPREAD EDGES
    dashboard += "## 🎯 Model vs. Book Line Action Boards\n\n"
    dashboard += "### 📐 Actionable Spread Edges (Ranked by Point Discrepancy)\n"
    if spread_table_rows:
        dashboard += "| Kickoff | Matchup | Pick | Book | Model Fair | Edge | Cov % | Notes |\n"
        dashboard += "|:-------:|---------|:----:|:----:|:----------:|:----:|:-----:|:-----:|\n"
        for s in spread_table_rows:
            dashboard += f"| {s['time']} | {s['matchup']} | {s['pick']} | {s['book']} | {s['model']} | {s['edge']} | {s['cov']} | {s['notes']} |\n"
        dashboard += "\n"
    else:
        dashboard += "*No spread edges meeting the $\ge 2.0$ pt edge threshold active this week.*\n\n"

    if blowout_risk_notes:
        dashboard += "*⚠️ Pass Filter:* " + " • ".join([n.replace("- ⚠️ ", "") for n in blowout_risk_notes]) + "\n\n"

    # 3. ACTIONABLE TOTAL EDGES
    dashboard += "### 🔢 Actionable Over / Under Totals (Ranked by Point Discrepancy)\n"
    if total_table_rows:
        dashboard += "| Kickoff | Matchup | Pick | Book | Model Fair | Edge | Prob | Weather / Intel |\n"
        dashboard += "|:-------:|---------|:----:|:----:|:----------:|:----:|:----:|:---------------:|\n"
        for t in total_table_rows:
            dashboard += f"| {t['time']} | {t['matchup']} | {t['pick']} | {t['book']} | {t['model']} | {t['edge']} | {t['prob']} | {t['notes']} |\n"
        dashboard += "\n"
    else:
        dashboard += "*No totals meeting the $\ge 53\%$ probability threshold active this week.*\n\n"

    dashboard += "---\n\n"

    # 4. OUTRIGHT WINNERS & DOG FLIPS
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

    # 5. WEEK 14 FULL CHRONOLOGICAL SLATE
    dashboard += f"## 📊 Week {current_week} Full Chronological Slate\n\n"
    dashboard += "| Kickoff & Weather | Matchup | Projected Score | Outright Winner | Spread Call | Total Call |\n"
    dashboard += "|:------------------|:-------:|:---------------:|:---------------:|:-----------:|:----------:|\n"
    for r in slate_table_rows:
        dashboard += f"| {r['kickoff']} | {r['matchup']} | {r['score']} | {r['winner']} | {r['spread']} | {r['total']} |\n"
    dashboard += "\n---\n\n"

    # 6. COLLAPSIBLE INTEL (Sharp Moves, QB Mismatches, Core Inactives)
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

    pr_csv = os.path.join(config.DATA_DIR, 'latest_power_rankings.csv')
    if os.path.exists(pr_csv):
        pr_df = pd.read_csv(pr_csv)
        top5 = " • ".join([f"**#{int(r['rank'])} {r['team']}** ({r['net_epa']:+.3f})" for _, r in pr_df.head(5).iterrows()])
        bot5 = " • ".join([f"**#{int(r['rank'])} {r['team']}** ({r['net_epa']:+.3f})" for _, r in pr_df.tail(5).iterrows()])
        readme_content += "### ⚡ Live 2026 Opponent-Adjusted Power Index *(Full 1–32 in `reports/power_rankings.md`)*\n"
        readme_content += f"- **Top 5:** {top5}\n- **Bottom 5:** {bot5}\n\n---\n\n"

    readme_content += (
        "### ⚙️ v4.3 Quantitative Market Comparison Architecture\n"
        "- **Live Odds & Ingest:** ESPN Live Public Scoreboard API (`site.api.espn.com`) + Sleeper Live Inactive Sync.\n"
        "- **Signals & Physics:** Model vs. Book Line Discrepancies • Pass/Rush Splits • Non-QB Starter Injuries • Situation-Neutral Tempo & PROE • Open-Meteo Weather.\n"
        "- **Automation:** Daily `4:00 AM CST` • Thu/Mon `5:30 PM CST` • Sun `10:30 AM CST`.\n"
    )
    with open("README.md", 'w') as f:
        f.write(readme_content)
    print("Streamlined mobile-first README.md and signals updated successfully!")

if __name__ == "__main__":
    generate_master_signals()
