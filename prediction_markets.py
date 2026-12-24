import urllib.request
import urllib.parse
import json
import os
import re
import config

TEAM_ALIAS = {
    'LAR': 'LA', 'JAC': 'JAX', 'WSH': 'WAS', 'OAK': 'LV', 'SD': 'LAC',
    'GNB': 'GB', 'KAN': 'KC', 'NWE': 'NE', 'NOR': 'NO', 'SFO': 'SF',
    'TAM': 'TB', 'BLT': 'BAL', 'CLV': 'CLE', 'HST': 'HOU', 'ARZ': 'ARI'
}

TEAM_NAME_MAP = {
    'arizona cardinals': 'ARI', 'cardinals': 'ARI', 'arizona': 'ARI',
    'atlanta falcons': 'ATL', 'falcons': 'ATL', 'atlanta': 'ATL',
    'baltimore ravens': 'BAL', 'ravens': 'BAL', 'baltimore': 'BAL',
    'buffalo bills': 'BUF', 'bills': 'BUF', 'buffalo': 'BUF',
    'carolina panthers': 'CAR', 'panthers': 'CAR', 'carolina': 'CAR',
    'chicago bears': 'CHI', 'bears': 'CHI', 'chicago': 'CHI',
    'cincinnati bengals': 'CIN', 'bengals': 'CIN', 'cincinnati': 'CIN',
    'cleveland browns': 'CLE', 'browns': 'CLE', 'cleveland': 'CLE',
    'dallas cowboys': 'DAL', 'cowboys': 'DAL', 'dallas': 'DAL',
    'denver broncos': 'DEN', 'broncos': 'DEN', 'denver': 'DEN',
    'detroit lions': 'DET', 'lions': 'DET', 'detroit': 'DET',
    'green bay packers': 'GB', 'packers': 'GB', 'green bay': 'GB',
    'houston texans': 'HOU', 'texans': 'HOU', 'houston': 'HOU',
    'indianapolis colts': 'IND', 'colts': 'IND', 'indianapolis': 'IND',
    'jacksonville jaguars': 'JAX', 'jaguars': 'JAX', 'jacksonville': 'JAX',
    'kansas city chiefs': 'KC', 'chiefs': 'KC', 'kansas city': 'KC',
    'las vegas raiders': 'LV', 'raiders': 'LV', 'las vegas': 'LV',
    'los angeles chargers': 'LAC', 'la chargers': 'LAC', 'chargers': 'LAC',
    'los angeles rams': 'LA', 'la rams': 'LA', 'rams': 'LA',
    'miami dolphins': 'MIA', 'dolphins': 'MIA', 'miami': 'MIA',
    'minnesota vikings': 'MIN', 'vikings': 'MIN', 'minnesota': 'MIN',
    'new england patriots': 'NE', 'patriots': 'NE', 'new england': 'NE',
    'new orleans saints': 'NO', 'saints': 'NO', 'new orleans': 'NO',
    'new york giants': 'NYG', 'ny giants': 'NYG', 'giants': 'NYG',
    'new york jets': 'NYJ', 'ny jets': 'NYJ', 'jets': 'NYJ',
    'philadelphia eagles': 'PHI', 'eagles': 'PHI', 'philadelphia': 'PHI',
    'pittsburgh steelers': 'PIT', 'steelers': 'PIT', 'pittsburgh': 'PIT',
    'san francisco 49ers': 'SF', '49ers': 'SF', 'san francisco': 'SF',
    'seattle seahawks': 'SEA', 'seahawks': 'SEA', 'seattle': 'SEA',
    'tampa bay buccaneers': 'TB', 'buccaneers': 'TB', 'bucs': 'TB', 'tampa bay': 'TB',
    'tennessee titans': 'TEN', 'titans': 'TEN', 'tennessee': 'TEN',
    'washington commanders': 'WAS', 'commanders': 'WAS', 'washington': 'WAS'
}

VALID_TEAMS = set(TEAM_NAME_MAP.values())
SORTED_TEAM_KEYS = sorted(TEAM_NAME_MAP.items(), key=lambda x: len(x[0]), reverse=True)

KALSHI_BASES = [
    "https://api.elections.kalshi.com/trade-api/v2",
    "https://external-api-read.kalshi.com/trade-api/v2"
]
GAMMA_BASE = "https://gamma-api.polymarket.com"

def norm_team(raw):
    if not raw:
        return ""
    s = str(raw).strip()
    up = s.upper()
    if up in TEAM_ALIAS:
        return TEAM_ALIAS[up]
    if len(up) in (2, 3) and up in VALID_TEAMS:
        return up
    low = s.lower()
    if low in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[low]
    for k, v in SORTED_TEAM_KEYS:
        if k in low:
            return v
    return up

def _http_get_json(url, timeout=12):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "NFL-Quant-Pipeline/5.0", "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))

def _kalshi_price(market, field_base):
    d_val = market.get(f"{field_base}_dollars")
    if d_val is not None and str(d_val).strip() != "":
        try:
            v = float(d_val)
            if 0.0 <= v <= 1.0:
                return v
        except Exception:
            pass
    c_val = market.get(field_base)
    if c_val is not None and str(c_val).strip() != "":
        try:
            v = float(c_val)
            return v / 100.0 if v > 1.0 else v
        except Exception:
            pass
    return None

def _kalshi_vol(market):
    for key in ('volume_fp', 'volume_24h_fp', 'volume', 'volume_24h'):
        val = market.get(key)
        if val is not None and str(val).strip() != "":
            try:
                return float(val)
            except Exception:
                pass
    return 0.0

def _fetch_kalshi_series(series_ticker):
    for base in KALSHI_BASES:
        events = []
        cursor = None
        try:
            for _ in range(3):
                url = f"{base}/events?series_ticker={series_ticker}&status=open&with_nested_markets=true&limit=100"
                if cursor:
                    url += f"&cursor={urllib.parse.quote(str(cursor))}"
                data = _http_get_json(url, timeout=12)
                batch = data.get('events', [])
                if not batch:
                    break
                events.extend(batch)
                cursor = data.get('cursor')
                if not cursor:
                    break
            return events
        except Exception:
            continue
    return []

def fetch_kalshi_nfl(upcoming_games):
    matchups = {}
    for _, r in upcoming_games.iterrows():
        pair = frozenset([r['away_team'], r['home_team']])
        matchups[pair] = (r['away_team'], r['home_team'])

    out = {}

    # 1. Moneyline (KXNFLGAME)
    for ev in _fetch_kalshi_series("KXNFLGAME"):
        if ev.get('mve_collection_ticker'):
            continue
        mkts = [m for m in ev.get('markets', []) if not m.get('mve_collection_ticker')]
        if len(mkts) < 2:
            continue
        team_quotes = {}
        total_vol = 0.0
        for m in mkts:
            t_raw = str(m.get('ticker', '')).split('-')[-1]
            t_code = norm_team(t_raw) or norm_team(m.get('yes_sub_title', ''))
            if not t_code:
                continue
            y_ask = _kalshi_price(m, 'yes_ask')
            y_bid = _kalshi_price(m, 'yes_bid')
            n_bid = _kalshi_price(m, 'no_bid')
            last_p = _kalshi_price(m, 'last_price')
            if y_ask is None and n_bid is not None:
                y_ask = round(1.0 - n_bid, 4)
            if y_ask is None:
                y_ask = last_p
            if y_bid is None and y_ask is not None:
                y_bid = y_ask
            vol = _kalshi_vol(m)
            total_vol += vol
            if y_ask is not None and 0.0 < y_ask < 1.0:
                team_quotes[t_code] = {'ask': y_ask, 'bid': y_bid, 'vol': vol}

        pair = frozenset(team_quotes.keys())
        if pair in matchups:
            away, home = matchups[pair]
            key = f"{away}@{home}"
            entry = out.setdefault(key, {'spread_ladder': [], 'total_ladder': []})
            entry['kalshi_away_ask'] = team_quotes[away]['ask']
            entry['kalshi_away_bid'] = team_quotes[away]['bid']
            entry['kalshi_home_ask'] = team_quotes[home]['ask']
            entry['kalshi_home_bid'] = team_quotes[home]['bid']
            entry['kalshi_ml_vol'] = total_vol

    # 2. Spreads (KXNFLSPREAD)
    for ev in _fetch_kalshi_series("KXNFLSPREAD"):
        if ev.get('mve_collection_ticker'):
            continue
        mkts = [m for m in ev.get('markets', []) if not m.get('mve_collection_ticker')]
        ev_teams = set()
        ladder = []
        for m in mkts:
            suffix = str(m.get('ticker', '')).split('-')[-1]
            match = re.match(r'^([A-Za-z]+)(\d+)$', suffix)
            t_code = norm_team(match.group(1)) if match else norm_team(str(m.get('yes_sub_title', '')).split(' wins')[0])
            strike = m.get('floor_strike')
            if not t_code or strike is None:
                continue
            ev_teams.add(t_code)
            y_ask = _kalshi_price(m, 'yes_ask')
            y_bid = _kalshi_price(m, 'yes_bid')
            n_ask = _kalshi_price(m, 'no_ask')
            if n_ask is None and y_bid is not None:
                n_ask = round(1.0 - y_bid, 4)
            if y_ask is not None and 0.0 < y_ask < 1.0:
                ladder.append({
                    'team': t_code, 'strike': float(strike),
                    'yes_ask': y_ask, 'no_ask': n_ask, 'vol': _kalshi_vol(m)
                })
        pair = frozenset(ev_teams)
        if pair in matchups and ladder:
            away, home = matchups[pair]
            out.setdefault(f"{away}@{home}", {'spread_ladder': [], 'total_ladder': []})['spread_ladder'] = ladder

    # 3. Totals (KXNFLTOTAL)
    for ev in _fetch_kalshi_series("KXNFLTOTAL"):
        if ev.get('mve_collection_ticker'):
            continue
        ev_title = str(ev.get('title', '') or '')
        raw_suffix = str(ev.get('ticker', '')).split('-')[-1]
        team_blob = re.sub(r'^\d{2}[A-Z]{3}\d{2}', '', raw_suffix.upper())
        matched_key = None

        for _, (away, home) in matchups.items():
            a_k = 'JAC' if away == 'JAX' else ('LAR' if away == 'LA' else away)
            h_k = 'JAC' if home == 'JAX' else ('LAR' if home == 'LA' else home)
            if team_blob in (f"{a_k}{h_k}", f"{away}{home}", f"{h_k}{a_k}", f"{home}{away}"):
                matched_key = f"{away}@{home}"
                break

        if not matched_key:
            parts = [norm_team(p) for p in re.split(r'\s+vs\.?\s+|\s+at\s+|\s+@\s+', ev_title, flags=re.I)]
            if len(parts) == 2 and frozenset(parts) in matchups:
                a, h = matchups[frozenset(parts)]
                matched_key = f"{a}@{h}"
        if not matched_key:
            continue

        ladder = []
        for m in ev.get('markets', []):
            if m.get('mve_collection_ticker'):
                continue
            strike = m.get('floor_strike')
            if strike is None:
                continue
            y_ask = _kalshi_price(m, 'yes_ask')
            y_bid = _kalshi_price(m, 'yes_bid')
            n_ask = _kalshi_price(m, 'no_ask')
            if n_ask is None and y_bid is not None:
                n_ask = round(1.0 - y_bid, 4)
            if y_ask is not None and 0.0 < y_ask < 1.0:
                ladder.append({
                    'strike': float(strike), 'yes_ask': y_ask,
                    'no_ask': n_ask, 'vol': _kalshi_vol(m)
                })
        if ladder:
            out.setdefault(matched_key, {'spread_ladder': [], 'total_ladder': []})['total_ladder'] = ladder

    return out

def _safe_json_list(val):
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []

def fetch_polymarket_nfl(upcoming_games):
    matchups = {}
    for _, r in upcoming_games.iterrows():
        pair = frozenset([r['away_team'], r['home_team']])
        matchups[pair] = (r['away_team'], r['home_team'], str(r.get('gameday', '')).strip())

    events = []
    try:
        sports = _http_get_json(f"{GAMMA_BASE}/sports", timeout=10)
        nfl_series = None
        if isinstance(sports, list):
            for s in sports:
                if str(s.get('sport', '')).lower() == 'nfl':
                    nfl_series = s.get('series')
                    break
        if nfl_series:
            resp = _http_get_json(f"{GAMMA_BASE}/events/keyset?series_id={nfl_series}&closed=false&limit=60", timeout=12)
            events = resp.get('events', []) if isinstance(resp, dict) else (resp if isinstance(resp, list) else [])
    except Exception:
        pass

    if not events:
        try:
            resp = _http_get_json(f"{GAMMA_BASE}/events?tag_slug=nfl&closed=false&active=true&limit=80", timeout=12)
            events = resp if isinstance(resp, list) else resp.get('events', [])
        except Exception:
            events = []

    seen_slugs = {str(e.get('slug', '')).lower() for e in events}
    for _, (away, home, gday) in matchups.items():
        if not gday:
            continue
        slug_guess = f"nfl-{away.lower()}-{home.lower()}-{gday}"
        if slug_guess not in seen_slugs:
            try:
                res = _http_get_json(f"{GAMMA_BASE}/events?slug={slug_guess}", timeout=8)
                if isinstance(res, list) and res:
                    events.extend(res)
            except Exception:
                pass

    out = {}
    for ev in events:
        slug = str(ev.get('slug', '')).lower()
        mkts = ev.get('markets', [])
        if not mkts:
            continue

        matched_pair = None
        slug_parts = slug.split('-')
        if len(slug_parts) >= 3 and slug_parts[0] == 'nfl':
            t1, t2 = norm_team(slug_parts[1]), norm_team(slug_parts[2])
            if frozenset([t1, t2]) in matchups:
                matched_pair = frozenset([t1, t2])

        ml_mkt = next((m for m in mkts if str(m.get('sportsMarketType', '')).lower() == 'moneyline'), None)
        if ml_mkt is None:
            for m in mkts:
                outs = _safe_json_list(m.get('outcomes'))
                if len(outs) == 2 and all(norm_team(o) in VALID_TEAMS for o in outs):
                    ml_mkt = m
                    break

        if matched_pair is None and ml_mkt is not None:
            outs = _safe_json_list(ml_mkt.get('outcomes'))
            if len(outs) == 2:
                pair_guess = frozenset([norm_team(outs[0]), norm_team(outs[1])])
                if pair_guess in matchups:
                    matched_pair = pair_guess

        if matched_pair is None:
            continue

        away, home, _ = matchups[matched_pair]
        key = f"{away}@{home}"
        entry = out.setdefault(key, {'spread_ladder': [], 'total_ladder': []})

        if ml_mkt is not None:
            outs = _safe_json_list(ml_mkt.get('outcomes'))
            prices = _safe_json_list(ml_mkt.get('outcomePrices'))
            if len(outs) == 2 and len(prices) == 2:
                try:
                    t0, t1 = norm_team(outs[0]), norm_team(outs[1])
                    p0, p1 = float(prices[0]), float(prices[1])
                    best_ask = ml_mkt.get('bestAsk')
                    best_bid = ml_mkt.get('bestBid')
                    if best_ask is not None and best_bid is not None:
                        ba, bb = float(best_ask), float(best_bid)
                        if 0.0 < ba < 1.0 and 0.0 < bb < 1.0 and (ba - bb) <= 0.12:
                            p0 = ba
                            p1 = round(1.0 - bb, 4)
                    if t0 == home:
                        entry['poly_home_ask'], entry['poly_away_ask'] = p0, p1
                    elif t0 == away:
                        entry['poly_away_ask'], entry['poly_home_ask'] = p0, p1
                    entry['poly_ml_vol'] = float(ml_mkt.get('volumeNum') or ml_mkt.get('volume') or 0.0)
                except Exception:
                    pass

        for m in mkts:
            mtype = str(m.get('sportsMarketType', '')).lower()
            outs = _safe_json_list(m.get('outcomes'))
            prices = _safe_json_list(m.get('outcomePrices'))
            line = m.get('line')
            if len(outs) != 2 or len(prices) != 2 or line is None:
                continue
            try:
                line_val = float(line)
                p0, p1 = float(prices[0]), float(prices[1])
                vol = float(m.get('volumeNum') or m.get('volume') or 0.0)
                if mtype == 'totals':
                    o0 = str(outs[0]).strip().lower()
                    over_p = p0 if 'over' in o0 else p1
                    under_p = p1 if 'over' in o0 else p0
                    entry['total_ladder'].append({'strike': abs(line_val), 'over_ask': over_p, 'under_ask': under_p, 'vol': vol})
                elif mtype == 'spreads':
                    t0 = norm_team(outs[0])
                    t1 = norm_team(outs[1])
                    entry['spread_ladder'].append({'team0': t0, 'team1': t1, 'line': line_val, 'p0': p0, 'p1': p1, 'vol': vol})
            except Exception:
                continue

    return out

def fetch_prediction_markets(upcoming_games):
    if upcoming_games is None or len(upcoming_games) == 0:
        return {}

    cache_path = os.path.join(config.DATA_DIR, 'live_prediction_markets.json')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r') as f:
                cached = json.load(f)
            if isinstance(cached, dict) and len(cached) > 0:
                return cached
        except Exception:
            pass

    print("Fetching live NFL odds from Kalshi & Polymarket public APIs...")
    kalshi_data = {}
    poly_data = {}
    try:
        kalshi_data = fetch_kalshi_nfl(upcoming_games)
        print(f" -> Kalshi: matched {len(kalshi_data)}/{len(upcoming_games)} games")
    except Exception as e:
        print(f" -> Kalshi sync skipped ({e})")

    try:
        poly_data = fetch_polymarket_nfl(upcoming_games)
        print(f" -> Polymarket: matched {len(poly_data)}/{len(upcoming_games)} games")
    except Exception as e:
        print(f" -> Polymarket sync skipped ({e})")

    combined = {}
    for _, r in upcoming_games.iterrows():
        key = f"{r['away_team']}@{r['home_team']}"
        k = kalshi_data.get(key, {})
        p = poly_data.get(key, {})
        combined[key] = {
            'kalshi_away_ask': k.get('kalshi_away_ask'),
            'kalshi_away_bid': k.get('kalshi_away_bid'),
            'kalshi_home_ask': k.get('kalshi_home_ask'),
            'kalshi_home_bid': k.get('kalshi_home_bid'),
            'kalshi_ml_vol': k.get('kalshi_ml_vol', 0.0),
            'kalshi_spread_ladder': k.get('spread_ladder', []),
            'kalshi_total_ladder': k.get('total_ladder', []),
            'poly_away_ask': p.get('poly_away_ask'),
            'poly_home_ask': p.get('poly_home_ask'),
            'poly_ml_vol': p.get('poly_ml_vol', 0.0),
            'poly_spread_ladder': p.get('spread_ladder', []),
            'poly_total_ladder': p.get('total_ladder', [])
        }

    try:
        with open(cache_path, 'w') as f:
            json.dump(combined, f)
    except Exception:
        pass
    return combined
