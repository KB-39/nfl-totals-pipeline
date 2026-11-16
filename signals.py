import pandas as pd
import numpy as np
import os
from datetime import datetime, timezone, timedelta
import config

def format_qb_short(name):
    if pd.isna(name) or not str(name).strip():
        return None
    suffixes = {'jr.', 'jr', 'sr.', 'sr', 'ii', 'iii', 'iv', 'v'}
    parts = [p for p in str(name).strip().split() if p.lower() not in suffixes]
    if len(parts) >= 2:
        return f"{parts[0][0]}.{parts[-1]}"
    return parts[0] if parts else None

def format_kickoff_cst(weekday, gametime):
    day_map = {
        'sunday': 'Sun', 'monday': 'Mon', 'tuesday': 'Tue',
        'wednesday': 'Wed', 'thursday': 'Thu', 'friday': 'Fri', 'saturday': 'Sat'
    }
    day_str = day_map.get(str(weekday).strip().lower(), '') if pd.notnull(weekday) else ''
    if pd.isna(gametime) or ':' not in str(gametime):
        return day_str
    try:
        hh, mm = map(int, str(gametime).strip().split(':')[:2])
        cst_hh = (hh - 1) % 24  # Convert Eastern schedule time to CST
        ampm = 'a' if cst_hh < 12 else 'p'
        disp_hh = cst_hh % 12
        if disp_hh == 0:
            disp_hh = 12
        time_str = f"{disp_hh}:{mm:02d}{ampm}"
        return f"{day_str} {time_str}".strip()
    except Exception:
        return day_str

def generate_master_signals():
    print("Generating Final Mobile Dashboard with Kickoff Times, Line Moves & Power Snapshot...")
    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    
    totals_df = pd.read_csv(totals_path)
    spreads_df = pd.read_csv(spreads_path)
    schedules = pd.read_csv(sched_path)

    current_week = int(spreads_df['week'].min())
    spreads_df = spreads_df[spreads_df['week'] == current_week].copy()
    totals_df = totals_df[totals_df['week'] == current_week].copy()

    cols_to_pull = [
        'game_id', 'total_line', 'projected_fair_total', 
        'market_diff', 'prob_over_market', 'prob_under_market'
    ]
    existing_pull = [c for c in cols_to_pull if c in totals_df.columns]
    overlap = [c for c in existing_pull if c in spreads_df.columns and c != 'game_id']
    spreads_clean = spreads_df.drop(columns=overlap)
    
    master_df = pd.merge(spreads_clean, totals_df[existing_pull], on='game_id', how='inner')

    # Merge Schedule Metadata (Kickoff Time, Location, Schedule QBs)
    sched_meta_cols = [c for c in ['game_id', 'weekday', 'gametime', 'location', 'home_qb_name', 'away_qb_name'] if c in schedules.columns]
    if len(sched_meta_cols) > 1:
        sched_meta = schedules[sched_meta_cols].drop_duplicates(subset=['game_id'])
        overlap_meta = [c for c in sched_meta_cols if c in master_df.columns and c != 'game_id']
        if overlap_meta:
            master_df = master_df.drop(columns=overlap_meta)
        master_df = pd.merge(master_df, sched_meta, on='game_id', how='left')

    # Load Opening Lines from Historical Logs for Line Movement Tracking
    open_spreads, open_totals = {}, {}
    hist_sp_path = os.path.join(config.LOGS_DIR, 'historical_spreads_log.csv')
    hist_tot_path = os.path.join(config.LOGS_DIR, 'historical_totals_log.csv')
    if os.path.exists(hist_sp_path):
        try:
            hsp = pd.read_csv(hist_sp_path).drop_duplicates(subset=['game_id'], keep='first')
            open_spreads = dict(zip(hsp['game_id'], hsp['spread_line']))
        except Exception:
            pass
    if os.path.exists(hist_tot_path):
        try:
            htot = pd.read_csv(hist_tot_path).drop_duplicates(subset=['game_id'], keep='first')
            open_totals = dict(zip(htot['game_id'], htot['total_line']))
        except Exception:
            pass

    master_df = master_df.sort_values(by=['win_probability'], ascending=False)

    total_games = len(master_df)
    spreads_loaded = int(master_df['spread_line'].notnull().sum()) if 'spread_line' in master_df.columns else 0
    totals_loaded = int(master_df['total_line'].notnull().sum()) if 'total_line' in master_df.columns else 0

    cst_now = datetime.now(timezone(timedelta(hours=-6)))
    timestamp_str = cst_now.strftime("%a, %b %d, %Y • %I:%M %p CST")

    extreme_actions, strong_actions, dog_flips, lean_actions, qb_alerts, table_rows = [], [], [], [], [], []

    for _, row in master_df.iterrows():
        gid = row['game_id']
        away, home = row['away_team'], row['home_team']
        away_qb = row.get('away_qb_display', config.OFFICIAL_STARTERS.get(away, ''))
        home_qb = row.get('home_qb_display', config.OFFICIAL_STARTERS.get(home, ''))

        # Kickoff & Neutral Site Badges
        kickoff_str = format_kickoff_cst(row.get('weekday'), row.get('gametime'))
        is_neutral = str(row.get('location', '')).strip().lower() == 'neutral'
        neutral_badge = " 🌍 Neutral" if is_neutral else ""

        # Automated QB Mismatch Check
        sched_away_qb = format_qb_short(row.get('away_qb_name'))
        sched_home_qb = format_qb_short(row.get('home_qb_name'))
        
        away_flag = ""
        if sched_away_qb and config.OFFICIAL_STARTERS.get(away) and sched_away_qb.lower() != config.OFFICIAL_STARTERS[away].lower():
            away_flag = " ⚠️"
            qb_alerts.append(f"- **{away}:** `config.py` has `{config.OFFICIAL_STARTERS[away]}`, schedule lists `{row.get('away_qb_name')}`")

        home_flag = ""
        if sched_home_qb and config.OFFICIAL_STARTERS.get(home) and sched_home_qb.lower() != config.OFFICIAL_STARTERS[home].lower():
            home_flag = " ⚠️"
            qb_alerts.append(f"- **{home}:** `config.py` has `{config.OFFICIAL_STARTERS[home]}`, schedule lists `{row.get('home_qb_name')}`")

        # Environment Badge
        is_dome = row.get('is_dome') == 1
        is_windy = pd.notnull(row.get('wind')) and row.get('wind') >= 12
        if is_dome:
            env_badge = "🏟️ Dome"
        elif is_windy:
            env_badge = f"💨 {int(round(row['wind']))}mph"
        else:
            env_badge = "🌤️"

        time_tag = f"`{kickoff_str}` " if kickoff_str else ""
        matchup = f"{time_tag}{away} ({away_qb}{away_flag}) @ {home} ({home_qb}{home_flag}) {env_badge}{neutral_badge}"
        score = f"{away} {row['proj_away_score']:.1f} - {row['proj_home_score']:.1f} {home}"

        # 1. WINNER CLASSIFICATION
        proj_win, win_prob, mkt_margin = row['projected_winner'], row['win_probability'], row.get('spread_line')
        is_dog_flip = False
        if pd.notnull(mkt_margin) and mkt_margin != 0:
            mkt_fav = home if mkt_margin > 0 else away
            if proj_win != mkt_fav:
                is_dog_flip = True

        if is_dog_flip:
            win_icon = "🐶"
            winner = f"🐶 **{proj_win}** ({win_prob * 100:.0f}% UPSET)"
            dog_flips.append(f"- 🐶 **{away} @ {home}** ({time_tag.strip()}): Model flips underdog **{proj_win}** to win outright ({win_prob * 100:.0f}%)")
        elif win_prob >= 0.70:
            win_icon = "💎"
            winner = f"💎 **{proj_win}** ({win_prob * 100:.0f}%)"
        elif win_prob >= 0.62:
            win_icon = "👑"
            winner = f"👑 **{proj_win}** ({win_prob * 100:.0f}%)"
        else:
            win_icon = "👉"
            winner = f"👉 **{proj_win}** ({win_prob * 100:.0f}%)"

        # 2. SPREAD DECISION + LINE MOVEMENT
        spread_call, spread_tier, spread_note, fav_blowout_script = "⚪ PASS", None, None, False

        if pd.notnull(mkt_margin) and pd.notnull(row.get('spread_diff')):
            diff = row['spread_diff']
            if mkt_margin > 0:
                mkt_home, mkt_away = f"{home} -{abs(mkt_margin):.1f}", f"{away} +{abs(mkt_margin):.1f}"
            elif mkt_margin < 0:
                mkt_home, mkt_away = f"{home} +{abs(mkt_margin):.1f}", f"{away} -{abs(mkt_margin):.1f}"
            else:
                mkt_home, mkt_away = f"{home} PK", f"{away} PK"

            # Check Spread Line Movement
            sp_move = ""
            open_s = open_spreads.get(gid)
            if pd.notnull(open_s) and abs(mkt_margin - open_s) >= 0.5:
                if diff >= 2.0:
                    open_str = f"-{abs(open_s):.1f}" if open_s > 0 else f"+{abs(open_s):.1f}"
                else:
                    open_str = f"+{abs(open_s):.1f}" if open_s > 0 else f"-{abs(open_s):.1f}"
                sp_move = f" *(was {open_str})*"

            abs_diff = abs(diff)
            if abs_diff >= 2.0:
                pick_str = mkt_home if diff >= 2.0 else mkt_away
                pick_team = home if diff >= 2.0 else away
                icon, spread_tier = ("💎", "EXTREME") if abs_diff >= 6.0 else (("🔥", "STRONG") if abs_diff >= 4.0 else ("👉", "LEAN"))

                if not is_dog_flip and win_prob >= 0.68 and abs_diff >= 3.0 and pick_team == proj_win:
                    fav_blowout_script = True

                spread_call = f"{icon} **{pick_str}** (+{abs_diff:.1f}){sp_move}"
                spread_note = f"{icon} Spread: **{pick_str}** (+{abs_diff:.1f}){sp_move}"
            else:
                spread_call = f"⚪ PASS ({mkt_home})"
        else:
            spread_call = "⚪ PASS (No Line)"

        # 3. TOTAL DECISION + LINE MOVEMENT
        total_call, total_tier, total_note, total_dir = "⚪ PASS", None, None, None

        if pd.notnull(row.get('total_line')) and pd.notnull(row.get('prob_over_market')):
            t_line = row['total_line']
            p_over, p_under = row['prob_over_market'], row['prob_under_market']

            tot_move = ""
            open_t = open_totals.get(gid)
            if pd.notnull(open_t) and abs(t_line - open_t) >= 0.5:
                arrow = "📈" if t_line > open_t else "📉"
                tot_move = f" *(was {open_t:.1f} {arrow})*"

            if p_over >= 0.53 or p_under >= 0.53:
                is_over = p_over >= p_under
                prob = p_over if is_over else p_under
                total_dir = "OVER" if is_over else "UNDER"
                icon, total_tier = ("💎", "EXTREME") if prob >= 0.70 else (("🔥", "STRONG") if prob >= 0.62 else ("👉", "LEAN"))

                total_call = f"{icon} **{total_dir} {t_line:.1f}** ({prob * 100:.1f}%){tot_move}"
                total_note = f"{icon} Total: **{total_dir} {t_line:.1f}** ({prob * 100:.1f}%){tot_move}"
            else:
                total_call = f"⚪ PASS ({t_line:.1f}{tot_move})"
        else:
            total_call = "⚪ PASS (No Line)"

        scripts = []
        if fav_blowout_script:
            scripts.append("⚡ Blowout Script")
        if is_windy and total_dir == "UNDER":
            scripts.append("💨 Wind Grind")
        if is_dome and total_dir == "OVER":
            scripts.append("🏟️ Dome Shootout")
        if is_neutral:
            scripts.append("🌍 International")
        script_str = f" *[{' • '.join(scripts)}]*" if scripts else ""

        if spread_note or total_note or win_icon == "💎":
            notes = []
            if win_icon == "💎":
                notes.append(f"💎 Winner: **{proj_win}** ({win_prob * 100:.0f}%)")
            if spread_note:
                notes.append(spread_note)
            if total_note:
                notes.append(total_note)

            bullet = f"- **{away} @ {home}** ({time_tag}{env_badge}){script_str}: {' | '.join(notes)}"
            if "EXTREME" in (spread_tier, total_tier) or win_icon == "💎":
                extreme_actions.append(bullet)
            elif "STRONG" in (spread_tier, total_tier):
                strong_actions.append(bullet)
            else:
                lean_actions.append(bullet)

        table_rows.append({
            'Matchup': matchup,
            'Projected Score': score,
            'Projected Winner': winner,
            'Spread Decision': spread_call,
            'Total Decision': total_call
        })

    # Build Master Dashboard
    dashboard = f"# 🏈 NFL Master Dashboard — Week {current_week}\n\n"
    dashboard += f"**Last Updated:** `{timestamp_str}`  \n"
    dashboard += f"**Market Lines Loaded:** `{spreads_loaded}/{total_games} Spreads` • `{totals_loaded}/{total_games} Totals`  \n"
    dashboard += "> **Key:** `💎` 70%+ / 6+ Edge • `🔥` 62–69% / 4–5.9 Edge • `👑` 62–69% Fav • `🐶` Underdog Flip • `👉` Moderate Lean\n\n"
    
    if qb_alerts:
        dashboard += "### ⚠️ QB Mismatch Alert (Schedule Differs from `config.py`)\n"
        dashboard += "\n".join(qb_alerts) + "\n\n"

    if extreme_actions:
        dashboard += "## 💎 Extreme Outliers (70%+ / 6.0+ Edge)\n"
        dashboard += "\n".join(extreme_actions) + "\n\n"

    dashboard += "## 🔥 Strong Signals (62–69% / 4.0–5.9 Edge)\n"
    dashboard += ("\n".join(strong_actions) + "\n\n") if strong_actions else "*No strong tier signals active.*\n\n"

    if dog_flips:
        dashboard += "## 🐶 Model Underdog Flips (Projected to Win Outright)\n"
        dashboard += "\n".join(dog_flips) + "\n\n"

    dashboard += "## 👉 Moderate Leans (53–61% / 2.0–3.9 Edge)\n"
    dashboard += ("\n".join(lean_actions) + "\n\n") if lean_actions else "*No moderate leans active.*\n\n"

    dashboard += f"## 📊 Week {current_week} Full Slate\n\n"
    dashboard += "| Kickoff, Matchup & Weather | Projected Score | Winner | Spread Decision | Total Decision |\n"
    dashboard += "|----------------------------|:---------------:|:------:|:---------------:|:--------------:|\n"
    for r in table_rows:
        dashboard += f"| {r['Matchup']} | {r['Projected Score']} | {r['Projected Winner']} | {r['Spread Decision']} | {r['Total Decision']} |\n"

    report_path = os.path.join(config.REPORTS_DIR, 'master_signals.md')
    with open(report_path, 'w') as f:
        f.write(dashboard)
    print(f"Master Dashboard written: {report_path}")

    # Mirror Dashboard + Scorecard + Power Snapshot onto README.md
    readme_content = dashboard + "\n---\n\n"
    scoring_path = os.path.join(config.REPORTS_DIR, 'forward_scoring.md')
    if os.path.exists(scoring_path):
        with open(scoring_path, 'r') as f:
            readme_content += f.read() + "\n---\n\n"

    pr_csv = os.path.join(config.DATA_DIR, 'latest_power_rankings.csv')
    if os.path.exists(pr_csv):
        pr_df = pd.read_csv(pr_csv)
        top5 = " • ".join([f"**#{int(r['rank'])} {r['team']}** ({r['net_epa']:+.3f})" for _, r in pr_df.head(5).iterrows()])
        bot5 = " • ".join([f"**#{int(r['rank'])} {r['team']}** ({r['net_epa']:+.3f})" for _, r in pr_df.tail(5).iterrows()])
        readme_content += "### ⚡ Live Model Power Index *(Full 1–32 in `reports/power_rankings.md`)*\n"
        readme_content += f"- **Top 5:** {top5}\n"
        readme_content += f"- **Bottom 5:** {bot5}\n\n---\n\n"

    readme_content += (
        "### ⚙️ Pipeline Rules & Architecture\n"
        "- **Pure Mathematics:** Zero sportsbook scraping, zero betting advice. All features strictly trailing (`shift(1)`) with zero look-ahead bias.\n"
        "- **Automation:** Runs daily at 4:00 AM CST, Thu/Mon at 5:30 PM CST, & Sun at 10:30 AM CST via GitHub Actions.\n"
    )

    with open("README.md", 'w') as f:
        f.write(readme_content)
    print("Front-page README.md updated successfully!")

if __name__ == "__main__":
    generate_master_signals()
