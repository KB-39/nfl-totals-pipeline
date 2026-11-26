import urllib.request
import json
import os
import pandas as pd
import config

TEAM_ALIAS = {'LAR': 'LA', 'WSH': 'WAS', 'JAC': 'JAX'}
UNAVAILABLE_INJURY = {'out', 'doubtful', 'ir', 'pup', 'sus', 'cov', 'nfi'}
UNAVAILABLE_STATUS = {'injured reserve', 'physically unable to perform', 'suspended', 'inactive', 'non-football injury'}

def format_qb_display(full_name):
    if not isinstance(full_name, str) or not full_name.strip():
        return None
    suffixes = {'jr.', 'jr', 'sr.', 'sr', 'ii', 'iii', 'iv', 'v'}
    parts = [p for p in full_name.strip().split() if p.lower() not in suffixes]
    if len(parts) >= 2:
        first_char = parts[0].replace('.', '')[0]
        return f"{first_char}.{parts[-1]}"
    return parts[0] if parts else None

def get_live_starters(schedules_df=None):
    """
    Resolves current QB1 for all 32 teams:
    1. Free live Sleeper NFL API (skips Out/Doubtful/IR QBs & promotes QB2 automatically)
    2. Fallback to schedules.csv if needed
    3. Fallback to config.OFFICIAL_STARTERS
    """
    cache_path = os.path.join(config.DATA_DIR, 'live_starters.json')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r') as f:
                cached = json.load(f)
            if len(cached) >= 28:
                return cached
        except Exception:
            pass

    starters = dict(config.OFFICIAL_STARTERS)

    # Layer 1: Live Sleeper API (free, keyless, read-only)
    try:
        print("Syncing live QB depth charts & injury statuses from Sleeper NFL API...")
        req = urllib.request.Request(
            "https://api.sleeper.app/v1/players/nfl",
            headers={"User-Agent": "NFL-Quant-Pipeline/3.0"}
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            players = json.loads(resp.read().decode('utf-8'))

        team_qbs = {}
        for _, p in players.items():
            if p.get('position') != 'QB':
                continue
            raw_team = p.get('team')
            if not raw_team:
                continue
            team = TEAM_ALIAS.get(raw_team, raw_team)

            inj = str(p.get('injury_status') or '').strip().lower()
            stat = str(p.get('status') or '').strip().lower()
            if inj in UNAVAILABLE_INJURY or stat in UNAVAILABLE_STATUS:
                continue
            if p.get('active') is False:
                continue

            order = p.get('depth_chart_order')
            order_rank = int(order) if isinstance(order, (int, float)) or (isinstance(order, str) and order.isdigit()) else 99
            name = p.get('full_name') or f"{p.get('first_name', '')} {p.get('last_name', '')}".strip()
            short_name = format_qb_display(name)
            if short_name:
                team_qbs.setdefault(team, []).append((order_rank, short_name))

        updated_count = 0
        for team, candidates in team_qbs.items():
            candidates.sort(key=lambda x: x[0])
            best_qb = candidates[0][1]
            if starters.get(team) != best_qb:
                print(f" -> 🔄 LIVE ROSTER UPDATE ({team}): {starters.get(team)} -> {best_qb}")
            starters[team] = best_qb
            updated_count += 1
        print(f"Live API synced {updated_count} teams cleanly.")

    except Exception as e:
        print(f"Sleeper API unavailable ({e}). Falling back to schedules/config.")
        if schedules_df is not None:
            unplayed = schedules_df[schedules_df['home_score'].isna()]
            for _, row in unplayed.iterrows():
                hq = format_qb_display(row.get('home_qb_name'))
                aq = format_qb_display(row.get('away_qb_name'))
                if hq: starters[row['home_team']] = hq
                if aq: starters[row['away_team']] = aq

    if 'LA' in starters:
        starters['LAR'] = starters['LA']

    try:
        with open(cache_path, 'w') as f:
            json.dump(starters, f)
    except Exception:
        pass

    return starters
