import pandas as pd
import numpy as np
import os
from datetime import datetime, timezone, timedelta
import config

def format_kickoff_cst(weekday, gametime):
    day_map = {'sunday': 'Sun', 'monday': 'Mon', 'tuesday': 'Tue', 'wednesday': 'Wed', 'thursday': 'Thu', 'friday': 'Fri', 'saturday': 'Sat'}
    day_str = day_map.get(str(weekday).strip().lower(), '') if pd.notnull(weekday) else ''
    if pd.isna(gametime) or ':' not in str(gametime):
        return day_str
    try:
        hh, mm = map(int, str(gametime).strip().split(':')[:2])
        cst_hh = (hh - 1) % 24
        ampm = 'a' if cst_hh < 12 else 'p'
        disp_hh = 12 if (cst_hh % 12 == 0) else (cst_hh % 12)
        return f"{day_str} {disp_hh}:{mm:02d}{ampm}".strip()
    except Exception:
        return day_str

def generate_master_signals():
    print("Generating Chronological v2.0 Master Dashboard & Updating README.md...")
    totals_path = os.path.join(config.DATA_DIR, 'latest_projections.csv')
    spreads_path = os.path.join(config.DATA_DIR, 'latest_spread_projections.csv')
    sched_path = os.path.join(config.DATA_DIR, 'schedules.csv')
    
    totals_df = pd.read_csv(totals_path)
    spreads_df = pd.read_csv(spreads_path)
    schedules = pd.read_csv(sched_path)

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

    # Strictly Chronological Sort (Thu -> Fri -> Sat -> Sun -> Mon)
    day_order = {'thursday': 0, 'friday': 1, 'saturday': 2, 'sunday': 3, 'monday': 4, 'tuesday': 5, 'wednesday': 6}
    master_df['_day_rank'] = master_df['weekday'].astype(str).str.lower().str.strip().map(day_order).fillna(3)
    master_df['_time_rank'] = master_df['gametime'].fillna('13:00').astype(str)
    master_df = master_df.sort_values(by=['_day_rank', '_time_rank', 'game_id'])

    # Load Opening Lines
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
    today_weekday = cst_now.strftime("%A").lower()

    today_spotlight, extreme_actions, strong_actions, dog_flips, lean_actions, qb_alerts, table_rows = [], [], [], [], [], [], []

    for _, row in master_df.iterrows():
        gid, away, home = row['game_id'], row['away_team'], row['home_team']
        away_qb = row.get('away_qb_display', config.OFFICIAL_STARTERS.get(away, ''))
        home_qb = row.get('home_qb_display', config.OFFICIAL_STARTERS.get(home, ''))

        kickoff_str = format_kickoff_cst(row.get('weekday'), row.get('gametime'))
        is_neutral = str(row.get('location', '')).strip().lower() == 'neutral'
        neutral_badge = " 🌍 Neutral" if is_neutral else ""

        # Automated QB Mismatch Check
        sched_away = config.normalize_qb(str(row.get('away_qb_name', '')))
        sched_home = config.normalize_qb(str(row.get('home_qb_name', '')))
        away_flag, home_flag = "", ""
        if sched_away and config.normalize_qb(config.OFFICIAL_STARTERS.get(away, '')) != sched_away:
            away_flag = " ⚠️"
            qb_alerts.append(f"- **{away}:** `config.py` has `{config.OFFICIAL_STARTERS.get(away)}`, schedule lists `{row.get('away_qb_name')}`")
        if sched_home and config.normalize_qb(config.OFFICIAL_STARTERS.get(home, '')) != sched_home:
            home_flag = " ⚠️"
            qb_alerts.append(f"- **{home}:** `config.py` has `{config.OFFICIAL_STARTERS.get(home)}`, schedule lists `{row.get('home_qb_name')}`")

        is_dome = row.get('is_dome') == 1
        is_windy = pd.notnull(row.get('wind')) and row.get('wind') >= 12
        env_badge = "🏟️ Dome" if is_dome else (f"💨 {int(round(row['wind']))}mph" if is_windy else "🌤️")
        time_tag = f"`{kickoff_str}` " if kickoff_str else ""
        matchup = f"{time_tag}{away} ({away_qb}{away_flag}) @ {home} ({home_qb}{home_flag}) {env_badge}{neutral_badge}"
        score = f"{away} {row['proj_away_score']:.1f} - {row['proj_home_score']:.1f} {home}"

        # Winner Tier
        proj_win, win_prob, mkt_margin = row['projected_winner'], row['win_probability'], row.get('spread_line')
        is_dog_flip = pd.notnull(mkt_margin) and mkt_margin != 0 and (proj_win != (home if mkt_margin > 0 else away))
        if is_dog_flip:
            win_icon, winner = "🐶", f"🐶 **{proj_win}** ({win_prob * 100:.0f}% UPSET)"
            dog_flips.append(f"- 🐶 **{away} @ {home}** ({time_tag.strip()}): Model flips underdog **{proj_win}** outright ({win_prob * 100:.0f}%)")
        elif win_prob >= 0.70:
            win_icon, winner = "💎", f"💎 **{proj_win}** ({win_prob * 100:.0f}%)"
        elif win_prob >= 0.62:
            win_icon, winner = "👑", f"👑 **{proj_win}** ({win_prob * 100:.0f}%)"
        else:
            win_icon, winner = "👉", f"👉 **{proj_win}** ({win_prob * 100:.0f}%)"

        # Spread Decision (Calibrated Tiers)
        spread_call, spread_tier, spread_note, fav_blowout_script = "⚪ PASS", None, None, False
        if pd.notnull(mkt_margin) and pd.notnull(row.get('spread_diff')):
            diff = row['spread_diff']
            mkt_home = f"{home} -{abs(mkt_margin):.1f}" if mkt_margin > 0 else (f"{home} +{abs(mkt_margin):.1f}" if mkt_margin < 0 else f"{home} PK")
            mkt_away = f"{away} +{abs(mkt_margin):.1f}" if mkt_margin > 0 else (f"{away} -{abs(mkt_margin):.1f}" if mkt_margin < 0 else f"{away} PK")

            sp_move, open_s = "", open_spreads.get(gid)
            if pd.notnull(open_s) and abs(mkt_margin - open_s) >= 0.5:
                open_str = (f"-{abs(open_s):.1f}" if open_s > 0 else f"+{abs(open_s):.1f}") if diff >= 2.0 else (f"+{abs(open_s):.1f}" if open_s > 0 else f"-{abs(open_s):.1f}")
                sp_move = f" *(was {open_str})*"

            abs_diff = abs(diff)
            if abs_diff >= 2.0:
                pick_str = mkt_home if diff >= 2.0 else mkt_away
                pick_team = home if diff >= 2.0 else away
                icon, spread_tier = ("💎", "EXTREME") if abs_diff >= 5.0 else (("🔥", "STRONG") if abs_diff >= 3.5 else ("👉", "LEAN"))
                if not is_dog_flip and win_prob >= 0.68 and abs_diff >= 3.0 and pick_team == proj_win:
                    fav_blowout_script = True
                spread_call = f"{icon} **{pick_str}** (+{abs_diff:.1f}){sp_move}"
                spread_note = f"{icon} Spread: **{pick_str}** (+{abs_diff:.1f}){sp_move}"
            else:
                spread_call = f"⚪ PASS ({mkt_home})"
        else:
            spread_call = "⚪ PASS (No Line)"

        # Total Decision (Calibrated Tiers: 60%+, 56-59%, 53-55%)
        total_call, total_tier, total_note, total_dir = "⚪ PASS", None, None, None
        if pd.notnull(row.get('total_line')) and pd.notnull(row.get('prob_over_market')):
            t_line = row['total_line']
            p_over, p_under = row['prob_over_market'], row['prob_under_market']
            tot_move, open_t = "", open_totals.get(gid)
            if pd.notnull(open_t) and abs(t_line - open_t) >= 0.5:
                tot_move = f" *(was {open_t:.1f} {'📈' if t_line > open_t else '📉'})*"

            if p_over >= 0.53 or p_under >= 0.53:
                is_over = p_over >= p_under
                prob = p_over if is_over else p_under
                total_dir = "OVER" if is_over else "UNDER"
                icon, total_tier = ("💎", "EXTREME") if prob >= 0.60 else (("🔥", "STRONG") if prob >= 0.56 else ("👉", "LEAN"))
                total_call = f"{icon} **{total_dir} {t_line:.1f}** ({prob * 100:.1f}%){tot_move}"
                total_note = f"{icon} Total: **{total_dir} {t_line:.1f}** ({prob * 100:.1f}%){tot_move}"
            else:
                total_call = f"⚪ PASS ({t_line:.1f}{tot_move})"
        else:
            total_call = "⚪ PASS (No Line)"

        scripts = []
        if fav_blowout_script: scripts.append("⚡ Blowout Script")
        if is_windy and total_dir == "UNDER": scripts.append("💨 Wind Grind")
        if is_dome and total_dir == "OVER": scripts.append("🏟️ Dome Shootout")
        if is_neutral: scripts.append("🌍 International")
        script_str = f" *[{' • '.join(scripts)}]*" if scripts else ""

        # Spotlight if playing TODAY
        if str(row.get('weekday', '')).strip().lower() == today_weekday:
            today_spotlight.append(f"- {time_tag}**{away} @ {home}** (`{score}`) | Winner: {winner} | {spread_call} | {total_call}")

        if spread_note or total_note or win_icon == "💎":
            notes = ([f"💎 Winner: **{proj_win}** ({win_prob * 100:.0f}%)"] if win_icon == "💎" else []) + [n for n in [spread_note, total_note] if n]
            bullet = f"- **{away} @ {home}** ({time_tag}{env_badge}){script_str}: {' | '.join(notes)}"
            if "EXTREME" in (spread_tier, total_tier) or win_icon == "💎":
                extreme_actions.append(bullet)
            elif "STRONG" in (spread_tier, total_tier):
                strong_actions.append(bullet)
            else:
                lean_actions.append(bullet)

        table_rows.append({'Matchup': matchup, 'Projected Score': score, 'Projected Winner': winner, 'Spread Decision': spread_call, 'Total Decision': total_call})

    # Assemble Dashboard
    dashboard = f"# 🏈 NFL Master Dashboard (v2.0) — Week {current_week}\n\n"
    dashboard += f"**Last Updated:** `{timestamp_str}`  \n"
    dashboard += f"**Market Lines Loaded:** `{spreads_loaded}/{total_games} Spreads` • `{totals_loaded}/{total_games} Totals`  \n"
    dashboard += "> **Key:** `💎` 60%+ Total / 5+ Edge / 70%+ Fav • `🔥` 56–59% / 3.5–4.9 Edge • `👑` 62–69% Fav • `🐶` Underdog Flip • `👉` Lean\n\n"

    if qb_alerts:
        dashboard += "### ⚠️ QB Mismatch Alert (Schedule Differs from `config.py`)\n" + "\n".join(qb_alerts) + "\n\n"
    if today_spotlight:
        dashboard += f"## 🚨 Today's Games Spotlight ({cst_now.strftime('%A')})\n" + "\n".join(today_spotlight) + "\n\n"
    if extreme_actions:
        dashboard += "## 💎 Extreme Outliers\n" + "\n".join(extreme_actions) + "\n\n"

    dashboard += "## 🔥 Strong Signals\n" + (("\n".join(strong_actions) + "\n\n") if strong_actions else "*No strong tier signals active.*\n\n")
    if dog_flips:
        dashboard += "## 🐶 Model Underdog Flips\n" + "\n".join(dog_flips) + "\n\n"
    dashboard += "## 👉 Moderate Leans\n" + (("\n".join(lean_actions) + "\n\n") if lean_actions else "*No moderate leans active.*\n\n")

    dashboard += f"## 📊 Week {current_week} Chronological Slate\n\n"
    dashboard += "| Kickoff, Matchup & Weather | Projected Score | Winner | Spread Decision | Total Decision |\n"
    dashboard += "|----------------------------|:---------------:|:------:|:---------------:|:--------------:|\n"
    for r in table_rows:
        dashboard += f"| {r['Matchup']} | {r['Projected Score']} | {r['Projected Winner']} | {r['Spread Decision']} | {r['Total Decision']} |\n"

    with open(os.path.join(config.REPORTS_DIR, 'master_signals.md'), 'w') as f:
        f.write(dashboard)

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
        readme_content += f"- **Top 5:** {top5}\n- **Bottom 5:** {bot5}\n\n---\n\n"

    readme_content += (
        "### ⚙️ v2.0 Pipeline Architecture\n"
        "- **Direct Margin & RidgeCV Engine:** Trained on 2019–2025 with empirical probability calibration, season-damped EWMA, rest days, and normalized QB efficiency.\n"
        "- **Automation:** Runs daily at 4:00 AM CST, Thu/Mon at 5:30 PM CST, & Sun at 10:30 AM CST via GitHub Actions.\n"
    )
    with open("README.md", 'w') as f:
        f.write(readme_content)
    print("v2.0 Front-page README.md updated successfully!")

if __name__ == "__main__":
    generate_master_signals()
