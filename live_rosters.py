import urllib.request
import json
import os
import pandas as pd
import config

TEAM_ALIAS = {'LAR': 'LA', 'WSH': 'WAS', 'JAC': 'JAX', 'OAK': 'LV', 'SD': 'LAC'}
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

def _fetch_espn_and_sleeper_raw():
    """Fetches ESPN Injuries + Sleeper NFL Players once and caches clean player availability."""
    cache_path = os.path.join(config.DATA_DIR, 'live_injuries_cache.json')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r') as f:
                return json.load(f)
        except Exception:
            pass

    espn_flagged = {}  # (team, norm_key) or norm_key -> status
    espn_pos_flagged = {}
    try:
        url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
        req = urllib.request.Request(url, headers={"User-Agent": "NFL-Quant-Pipeline/4.1"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        for team_block in data.get('injuries', []):
            for inj in team_block.get('injuries', []):
                athlete = inj.get('athlete', {})
                pos = athlete.get('position', {}).get('abbreviation', '')
                name = athlete.get('displayName', '')
                status = str(inj.get('status', '')).strip().lower()
                pk = config.normalize_qb(name)
                if pk and status:
                    espn_flagged[pk] = status
                    espn_pos_flagged[pk] = pos
    except Exception as e:
        print(f"ESPN injury sync unavailable ({e}).")

    sleeper_qbs = {}
    sleeper_unavailable = set()
    try:
        req = urllib.request.Request(
            "https://api.sleeper.app/v1/players/nfl",
            headers={"User-Agent": "NFL-Quant-Pipeline/4.1"}
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            players = json.loads(resp.read().decode('utf-8'))

        for _, p in players.items():
            raw_team = p.get('team')
            if not raw_team:
                continue
            team = TEAM_ALIAS.get(raw_team, raw_team)
            pos = p.get('position', '')
            name = p.get('full_name') or f"{p.get('first_name', '')} {p.get('last_name', '')}".strip()
            pk = config.normalize_qb(name)
            if not pk:
                continue

            inj = str(p.get('injury_status') or '').strip().lower()
            stat = str(p.get('status') or '').strip().lower()
            espn_stat = espn_flagged.get(pk, '')
            is_out = (inj in UNAVAILABLE_INJURY) or (stat in UNAVAILABLE_STATUS) or (espn_stat in UNAVAILABLE_INJURY) or (p.get('active') is False)

            if is_out:
                sleeper_unavailable.add(f"{team}|{pk}")

            if pos == 'QB' and not is_out:
                order = p.get('depth_chart_order')
                order_rank = int(order) if isinstance(order, (int, float)) or (isinstance(order, str) and order.isdigit()) else 99
                short_name = format_qb_display(name)
                if short_name:
                    sleeper_qbs.setdefault(team, []).append((order_rank, short_name, inj or espn_stat))
    except Exception as e:
        print(f"Sleeper API unavailable ({e}).")

    # Add ESPN-flagged Out/IR players even if missing from Sleeper
    for pk, st in espn_flagged.items():
        if st in UNAVAILABLE_INJURY:
            sleeper_unavailable.add(f"ANY|{pk}")

    payload = {
        'espn_flagged': espn_flagged,
        'sleeper_qbs': sleeper_qbs,
        'unavailable': list(sleeper_unavailable)
    }
    try:
        with open(cache_path, 'w') as f:
            json.dump(payload, f)
    except Exception:
        pass
    return payload

def get_live_unavailable_players():
    """Returns set of 'TEAM|player_key' and 'ANY|player_key' for all Out/IR/Doubtful NFL players."""
    raw = _fetch_espn_and_sleeper_raw()
    return set(raw.get('unavailable', []))

def get_live_starters(schedules_df=None):
    cache_path = os.path.join(config.DATA_DIR, 'live_starters.json')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r') as f:
                cached = json.load(f)
            if len(cached) >= 28:
                return cached
        except Exception:
            pass

    raw = _fetch_espn_and_sleeper_raw()
    espn_flagged = raw.get('espn_flagged', {})
    sleeper_qbs = raw.get('sleeper_qbs', {})

    starters = dict(config.OFFICIAL_STARTERS)
    sleeper_inj_map = {}

    for team, candidates in sleeper_qbs.items():
        candidates.sort(key=lambda x: x[0])
        starters[team] = candidates[0][1]
        sleeper_inj_map[team] = candidates[0][2]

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
                    curr_inj = sleeper_inj_map.get(t, '') or espn_flagged.get(curr_key, '')
                    sched_inj = espn_flagged.get(sched_key, '')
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
