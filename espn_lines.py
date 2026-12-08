import urllib.request
import json
import os
import pandas as pd
import config

TEAM_MAP = {
    'WSH': 'WAS', 'LAR': 'LA', 'JAC': 'JAX', 'OAK': 'LV', 'SD': 'LAC'
}

def fetch_espn_lines():
    """
    Fetches real-time market spreads and totals from ESPN's public scoreboard API.
    Returns DataFrame: ['home_team', 'away_team', 'espn_spread', 'espn_total', 'espn_details']
    """
    cache_path = os.path.join(config.DATA_DIR, 'live_espn_lines.json')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r') as f:
                cached = json.load(f)
            if len(cached) > 0:
                return pd.DataFrame(cached)
        except Exception:
            pass

    url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
    req = urllib.request.Request(url, headers={"User-Agent": "NFL-Quant-Pipeline/4.3"})
    records = []
    
    try:
        print("Pulling live market lines from ESPN Scoreboard API...")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            
        for event in data.get('events', []):
            comps = event.get('competitions', [])
            if not comps:
                continue
            comp = comps[0]
            home_team, away_team = None, None
            for c in comp.get('competitors', []):
                raw_abbr = c.get('team', {}).get('abbreviation', '')
                clean_abbr = TEAM_MAP.get(raw_abbr, raw_abbr)
                if c.get('homeAway') == 'home':
                    home_team = clean_abbr
                else:
                    away_team = clean_abbr
                    
            odds_list = comp.get('odds', [])
            if not odds_list or not home_team or not away_team:
                continue
            
            odd = odds_list[0]
            over_under = odd.get('overUnder')
            spread = odd.get('spread')
            details = str(odd.get('details', '')).strip()
            
            espn_spread_line = None
            if spread is not None:
                spread_val = abs(float(spread))
                home_fav = odd.get('homeTeamOdds', {}).get('favorite', False)
                away_fav = odd.get('awayTeamOdds', {}).get('favorite', False)
                
                # In nflfastR convention: Positive = Home Favored, Negative = Away Favored
                if home_fav:
                    espn_spread_line = spread_val
                elif away_fav:
                    espn_spread_line = -spread_val
                elif details.upper() == 'EVEN' or spread_val == 0:
                    espn_spread_line = 0.0
                else:
                    if details.startswith(home_team):
                        espn_spread_line = spread_val
                    elif details.startswith(away_team):
                        espn_spread_line = -spread_val
                    else:
                        espn_spread_line = -float(spread)
                        
            records.append({
                'home_team': home_team,
                'away_team': away_team,
                'espn_spread': espn_spread_line,
                'espn_total': float(over_under) if over_under is not None else None,
                'espn_details': details
            })
            print(f" -> ESPN Line ({away_team} @ {home_team}): Spread={espn_spread_line}, Total={over_under}")
            
    except Exception as e:
        print(f"Warning: Could not fetch ESPN live lines ({e}).")

    if records:
        try:
            with open(cache_path, 'w') as f:
                json.dump(records, f)
        except Exception:
            pass

    return pd.DataFrame(records)
