import urllib.request
import json
import os
import pandas as pd
import config

# Exact coordinates & stadium roof types for all 32 NFL venues
STADIUM_COORDS = {
    'ARI': (33.5276, -112.2626, True),   # State Farm Stadium (Retractable)
    'ATL': (33.7554, -84.4009, True),    # Mercedes-Benz Stadium (Retractable)
    'BAL': (39.2780, -76.6227, False),
    'BUF': (42.7738, -78.7870, False),
    'CAR': (35.2258, -80.8528, False),
    'CHI': (41.8623, -87.6167, False),
    'CIN': (39.0954, -84.5160, False),
    'CLE': (41.5061, -81.6995, False),
    'DAL': (32.7473, -97.0945, True),    # AT&T Stadium (Retractable)
    'DEN': (39.7439, -105.0201, False),
    'DET': (42.3400, -83.0456, True),    # Ford Field (Dome)
    'GB':  (44.5013, -88.0622, False),
    'HOU': (29.6847, -95.4107, True),    # NRG Stadium (Retractable)
    'IND': (39.7601, -86.1639, True),    # Lucas Oil Stadium (Retractable)
    'JAX': (30.3239, -81.6373, False),
    'KC':  (39.0489, -94.4839, False),
    'LV':  (36.0909, -115.1833, True),   # Allegiant Stadium (Dome)
    'LAC': (33.9535, -118.3390, True),   # SoFi Stadium (Fixed Canopy)
    'LA':  (33.9535, -118.3390, True),
    'LAR': (33.9535, -118.3390, True),
    'MIA': (25.9580, -80.2389, False),
    'MIN': (44.9736, -93.2575, True),    # U.S. Bank Stadium (Dome)
    'NE':  (42.0909, -71.2643, False),
    'NO':  (29.9511, -90.0812, True),    # Caesars Superdome (Dome)
    'NYG': (40.8135, -74.0745, False),
    'NYJ': (40.8135, -74.0745, False),
    'PHI': (39.9008, -75.1675, False),
    'PIT': (40.4468, -80.0158, False),
    'SF':  (37.4033, -121.9694, False),
    'SEA': (47.5952, -122.3316, False),
    'TB':  (27.9759, -82.5033, False),
    'TEN': (36.1665, -86.7713, False),
    'WAS': (38.9076, -76.8645, False),
}

def fetch_live_weather(upcoming_df, default_temp=60.0, default_wind=6.0):
    """Fetches real kickoff-hour weather via Open-Meteo for all outdoor upcoming games."""
    cache_path = os.path.join(config.DATA_DIR, 'live_weather.json')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r') as f:
                cached = json.load(f)
            if len(cached) >= len(upcoming_df):
                return cached
        except Exception:
            pass

    weather_map = {}
    print("Fetching real kickoff-hour NFL stadium forecasts from Open-Meteo...")
    for _, row in upcoming_df.iterrows():
        gid = row['game_id']
        home = row['home_team']
        roof_str = str(row.get('roof', '')).strip().lower()
        lat, lon, default_dome = STADIUM_COORDS.get(home, (39.0, -94.0, False))

        is_dome = 1 if (roof_str in ('dome', 'closed') or (roof_str == '' and default_dome)) else 0
        if is_dome == 1:
            weather_map[gid] = {'is_dome': 1, 'temp': 70.0, 'wind': 0.0, 'precip': 0.0}
            continue

        gd = str(row.get('gameday', '')).strip()
        gt = str(row.get('gametime', '13:00')).strip()
        try:
            hh, mm = map(int, gt.split(':')[:2])
            if mm >= 30:
                hh = (hh + 1) % 24
            target_iso = f"{gd}T{hh:02d}:00"
            url = (
                f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                f"&hourly=temperature_2m,wind_speed_10m,precipitation"
                f"&temperature_unit=fahrenheit&wind_speed_unit=mph&precipitation_unit=inch"
                f"&timezone=America%2FNew_York&forecast_days=14"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "NFL-Quant-Pipeline/4.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode('utf-8'))

            times = data.get('hourly', {}).get('time', [])
            if target_iso in times:
                idx = times.index(target_iso)
                t_val = float(data['hourly']['temperature_2m'][idx])
                w_val = float(data['hourly']['wind_speed_10m'][idx])
                p_val = float(data['hourly']['precipitation'][idx])
                weather_map[gid] = {'is_dome': 0, 'temp': t_val, 'wind': w_val, 'precip': p_val}
                print(f" -> {gid} ({home}): {t_val:.0f}°F, {w_val:.1f} mph wind, {p_val:.2f}\" precip")
                continue
        except Exception as e:
            print(f" -> Weather fallback for {gid}: {e}")

        # Fallback if game >14 days out or API hiccup
        w_fb = pd.to_numeric(row.get('wind'), errors='coerce')
        t_fb = pd.to_numeric(row.get('temp'), errors='coerce')
        weather_map[gid] = {
            'is_dome': 0,
            'temp': float(t_fb) if pd.notnull(t_fb) else default_temp,
            'wind': float(w_fb) if pd.notnull(w_fb) else default_wind,
            'precip': 0.0
        }

    try:
        with open(cache_path, 'w') as f:
            json.dump(weather_map, f)
    except Exception:
        pass
    return weather_map
