import urllib.request
import json
import os
import pandas as pd
import config

TEAM_ALIAS = {'LAR': 'LA', 'WSH': 'WAS', 'JAC': 'JAX'}
ESPN_ALIAS = {'WSH': 'WAS', 'JAC': 'JAX', 'LAR': 'LA'}
UNAVAILABLE_INJURY = {'out', 'doubtful', 'ir', 'pup', 'sus', 'cov', 'nfi', 'injured reserve'}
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

def fetch_espn_qb_injuries():
    """Pulls live QB injury statuses directly from ESPN's free public injury endpoint."""
    flagged = {}  # qb_norm_key -> status ('out', 'questionable', 'doubtful', 'ir')
    try:
        url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
        req = urllib.request.Request(url, headers={"User-Agent": "NFL-Quant-Pipeline/4.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        for team_block in data.get('injuries', []):
            for inj in team_block.get('injuries', []):
                athlete = inj.get('athlete', {})
                pos = athlete.get('position', {}).get('abbreviation', '')
                if pos == 'QB':
                    name = athlete.get('displayName', '')
                    status = str(inj.get('status', '')).strip().lower()
                    qk = config.normalize_qb(name)
                    if qk and status:
                        flagged[qk] = status
    except Exception as e:
        print(f"ESPN injury cross-check unavailable ({e}).")
    return flagged

def get_live_starters(schedules_df=None):
    """
    3-Layer Consensus QB Resolver:
    1. Sleeper NFL API + ESPN Injury API (excludes Out/IR/Doubtful QBs)
    2. Schedule override check: if Sleeper QB1 has ANY injury flag (e.g. Questionable)
       and schedules.csv names a different healthy starter (e.g. DJ Uiagalelei), promote schedule starter!
    3. Fallback to schedules / config.OFFICIAL_STARTERS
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
    espn_inj = fetch_espn_qb_injuries()
    sleeper_flagged = {}  # team -> injury_status of selected QB

    try:
        print("Syncing live QB depth charts + ESPN injury cross-check...")
        req = urllib.request.Request(
            "https://api.sleeper.app/v1/players/nfl",
            headers={"User-Agent": "NFL-Quant-Pipeline/4.0"}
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

            name = p.get('full_name') or f"{p.get('first_name', '')} {p.get('last_name', '')}".strip()
            short_name = format_qb_display(name)
            qkey = config.normalize_qb(name)

            inj = str(p.get('injury_status') or '').strip().lower()
            stat = str(p.get('status') or '').strip().lower()
            espn_stat = espn_inj.get(qkey, '')

            if inj in UNAVAILABLE_INJURY or stat in UNAVAILABLE_STATUS or espn_stat in UNAVAILABLE_INJURY:
                continue
            if p.get('active') is False:
                continue

            order = p.get('depth_chart_order')
            order_rank = int(order) if isinstance(order, (int, float)) or (isinstance(order, str) and order.isdigit()) else 99
            any_inj = inj or espn_stat
            if short_name:
                team_qbs.setdefault(team, []).append((order_rank, short_name, any_inj))

        for team, candidates in team_qbs.items():
            candidates.sort(key=lambda x: x[0])
            starters[team] = candidates[0][1]
            sleeper_flagged[team] = candidates[0][2]

    except Exception as e:
        print(f"Sleeper API unavailable ({e}). Using schedule/config fallback.")

    # Cross-check against schedules.csv for unplayed games (catches LAC Herbert -> DJ Uiagalelei)
    if schedules_df is not None:
        unplayed = schedules_df[schedules_df['home_score'].isna()]
        for _, row in unplayed.iterrows():
            for t_col, q_col in [('home_team', 'home_qb_name'), ('away_team', 'away_qb_name')]:
                t = row[t_col]
                sched_qb = format_qb_display(row.get(q_col))
                if not sched_qb:
                    continue
                curr_qb = starters.get(t, '')
                curr_key = config.normalize_qb(curr_qb)
                sched_key = config.normalize_qb(sched_qb)
                if curr_key != sched_key:
                    # If Sleeper QB1 has ANY injury flag (Questionable, etc.) or schedule QB is healthy while Sleeper QB is flagged
                    curr_inj = sleeper_flagged.get(t, '') or espn_inj.get(curr_key, '')
                    sched_inj = espn_inj.get(sched_key, '')
                    if curr_inj and sched_inj not in UNAVAILABLE_INJURY:
                        print(f" -> 🔄 CROSS-CHECK QB PROMOTION ({t}): {curr_qb} ({curr_inj}) -> {sched_qb}")
                        starters[t] = sched_qb

    if 'LA' in starters:
        starters['LAR'] = starters['LA']

    try:
        with open(cache_path, 'w') as f:
            json.dump(starters, f)
    except Exception:
        pass
    return starters
