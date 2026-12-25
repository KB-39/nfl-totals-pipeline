import numpy as np
import pandas as pd

SIM_GAMES = 10000
LEAGUE_RZ_TD_PER_PLAY = 0.19  # Matches dataset.py rz_plays['touchdown'].mean()

def _safe_float(val, default=0.0):
    try:
        if pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default

def estimate_game_possessions(home_sec, away_sec, home_pass_oe, away_pass_oe, home_pass_rate, away_pass_rate, wind, is_dome):
    """
    Calibrated so league-average tempo (28.5 sec/play, 58% pass rate) yields ~10.7 realized
    drives per team after clipping [8, 15].
    """
    h_sec = float(np.clip(_safe_float(home_sec, 28.5), 24.0, 33.0))
    a_sec = float(np.clip(_safe_float(away_sec, 28.5), 24.0, 33.0))
    avg_sec = (h_sec + a_sec) / 2.0

    avg_pass_oe = (_safe_float(home_pass_oe, 0.0) + _safe_float(away_pass_oe, 0.0)) / 2.0
    avg_pass_rate = (_safe_float(home_pass_rate, 0.58) + _safe_float(away_pass_rate, 0.58)) / 2.0

    pace_delta = (28.5 - avg_sec) * 0.14
    pass_delta = (avg_pass_rate - 0.58) * 1.5 + (avg_pass_oe / 15.0) * 0.5

    wind_mph = 0.0 if is_dome else max(0.0, _safe_float(wind, 0.0))
    wind_penalty = max(0.0, (wind_mph - 12.0) * 0.04)

    net_poss = 10.6 + pace_delta + pass_delta - wind_penalty
    return float(np.clip(net_poss, 9.2, 12.2))

def calculate_drive_probabilities(off_epa, def_epa_conceded, off_rz_rate, def_rz_allowed, qb_delta, st_epa, wind_eff_pen=0.0):
    """
    Empirically centered so league-average offense vs. league-average defense yields:
    - p_td = 0.225 (6.95 pts) + p_fg = 0.155 (2.98 pts) = 2.026 PPD
    - 10.74 drives * 2.026 PPD * 2 = 43.52 offensive pts
    - + ~1.39 non-offensive TD pts + ~0.25 OT pts = ~45.16 total pts/game
    """
    net_eff = (
        _safe_float(off_epa, 0.0)
        + _safe_float(def_epa_conceded, 0.0)
        + (_safe_float(qb_delta, 0.0) * 0.5)
        - wind_eff_pen
    )
    net_eff = float(np.clip(net_eff, -0.35, 0.35))

    off_rz = _safe_float(off_rz_rate, LEAGUE_RZ_TD_PER_PLAY)
    def_rz = _safe_float(def_rz_allowed, LEAGUE_RZ_TD_PER_PLAY)
    rz_boost = ((off_rz - LEAGUE_RZ_TD_PER_PLAY) + (def_rz - LEAGUE_RZ_TD_PER_PLAY)) * 0.12

    st_boost = float(np.clip(_safe_float(st_epa, 0.0), -3.0, 3.0)) * 0.005

    p_td = 0.225 + (net_eff * 0.22) + rz_boost
    p_td = float(np.clip(p_td, 0.14, 0.34))

    p_fg = 0.155 + (net_eff * 0.06) + st_boost
    p_fg = float(np.clip(p_fg, 0.11, 0.21))

    p_zero = 1.0 - p_td - p_fg
    return p_td, p_fg, p_zero

def simulate_game_drives(home_poss, away_poss, home_probs, away_probs, n_sims=SIM_GAMES):
    rng = np.random.default_rng(42)

    base_poss = rng.poisson(home_poss, size=n_sims)
    poss_diff = rng.choice([-1, 0, 1], size=n_sims, p=[0.20, 0.60, 0.20])

    h_drives = np.clip(base_poss, 8, 15)
    a_drives = np.clip(base_poss + poss_diff, 8, 15)

    h_outcomes = rng.multinomial(h_drives, home_probs)
    a_outcomes = rng.multinomial(a_drives, away_probs)

    h_td, h_fg = h_outcomes[:, 0], h_outcomes[:, 1]
    a_td, a_fg = a_outcomes[:, 0], a_outcomes[:, 1]

    # Non-offensive TDs (pick-6, fumble return, ST return): ~0.10 per team/game (~1.4 pts/game)
    h_non_off_td = rng.poisson(0.10, size=n_sims)
    a_non_off_td = rng.poisson(0.10, size=n_sims)

    # TD = 6.95 pts (accounts for XP / 2-pt conversion mix), FG = 2.98 pts
    h_scores = np.round(h_td * 6.95 + h_fg * 2.98 + h_non_off_td * 6.95)
    a_scores = np.round(a_td * 6.95 + a_fg * 2.98 + a_non_off_td * 6.95)

    # Overtime simulation for games tied at the end of regulation
    tied = (h_scores == a_scores)
    n_tied = int(tied.sum())
    if n_tied > 0:
        ot_pts = rng.choice([0.0, 3.0, 6.0], size=n_tied, p=[0.10, 0.48, 0.42])
        h_strength = home_probs[0] / max(home_probs[0] + away_probs[0], 1e-6)
        h_wins_ot = rng.random(n_tied) < h_strength
        h_scores[tied] += np.where(h_wins_ot, ot_pts, 0.0)
        a_scores[tied] += np.where(~h_wins_ot, ot_pts, 0.0)

    totals = h_scores + a_scores
    margins = h_scores - a_scores

    return h_scores, a_scores, totals, margins

def _get_team_epa(row, prefix):
    comp_off = row.get(f"{prefix}_rolling_adj_off_epa")
    if comp_off is not None and pd.notna(comp_off):
        off_epa = float(comp_off)
    else:
        p_off = _safe_float(row.get(f"{prefix}_rolling_adj_pass_off_epa"), 0.0)
        r_off = _safe_float(row.get(f"{prefix}_rolling_adj_rush_off_epa"), 0.0)
        off_epa = 0.65 * p_off + 0.35 * r_off

    comp_def = row.get(f"{prefix}_rolling_adj_def_epa")
    if comp_def is not None and pd.notna(comp_def):
        def_epa = float(comp_def)
    else:
        p_def = _safe_float(row.get(f"{prefix}_rolling_adj_pass_def_epa"), 0.0)
        r_def = _safe_float(row.get(f"{prefix}_rolling_adj_rush_def_epa"), 0.0)
        def_epa = 0.65 * p_def + 0.35 * r_def

    return off_epa, def_epa

def simulate_matchup(row):
    home_sec = row.get('home_rolling_off_sec_per_play')
    away_sec = row.get('away_rolling_off_sec_per_play')
    home_poe = row.get('home_rolling_off_pass_oe')
    away_poe = row.get('away_rolling_off_pass_oe')
    home_pr = row.get('home_rolling_off_pass_rate')
    away_pr = row.get('away_rolling_off_pass_rate')
    wind = _safe_float(row.get('wind'), 0.0)
    is_dome = int(_safe_float(row.get('is_dome'), 0))

    home_poss = estimate_game_possessions(home_sec, away_sec, home_poe, away_poe, home_pr, away_pr, wind, is_dome)
    away_poss = estimate_game_possessions(away_sec, home_sec, away_poe, home_poe, away_pr, home_pr, wind, is_dome)

    # High-wind scoring efficiency drag (>14 mph outdoor only)
    eff_wind = 0.0 if is_dome else max(0.0, wind)
    wind_eff_pen = max(0.0, (eff_wind - 14.0) * 0.0025)

    h_off_epa, h_def_epa = _get_team_epa(row, 'home')
    a_off_epa, a_def_epa = _get_team_epa(row, 'away')

    # Home offense vs. Away defense conceded
    h_rz = row.get('home_rolling_off_redzone_td_rate')
    a_def_rz = row.get('away_rolling_def_redzone_td_rate')
    h_qb_delta = row.get('home_rolling_qb_delta')
    h_st = row.get('home_rolling_st_epa')
    home_probs = calculate_drive_probabilities(h_off_epa, a_def_epa, h_rz, a_def_rz, h_qb_delta, h_st, wind_eff_pen)

    # Away offense vs. Home defense conceded
    a_rz = row.get('away_rolling_off_redzone_td_rate')
    h_def_rz = row.get('home_rolling_def_redzone_td_rate')
    a_qb_delta = row.get('away_rolling_qb_delta')
    a_st = row.get('away_rolling_st_epa')
    away_probs = calculate_drive_probabilities(a_off_epa, h_def_epa, a_rz, h_def_rz, a_qb_delta, a_st, wind_eff_pen)

    h_scores, a_scores, totals, margins = simulate_game_drives(home_poss, away_poss, home_probs, away_probs)

    return {
        'sim_total_mean': float(np.mean(totals)),
        'sim_total_median': float(np.median(totals)),
        'sim_total_std': float(np.std(totals)),
        'sim_home_score': float(np.mean(h_scores)),
        'sim_away_score': float(np.mean(a_scores)),
        'sim_margin_mean': float(np.mean(margins)),
        'sim_home_win_prob': float(np.mean(margins > 0) + 0.5 * np.mean(margins == 0)),
        'sim_totals_array': totals,
        'sim_margins_array': margins
    }
