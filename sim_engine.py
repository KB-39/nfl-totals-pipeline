import numpy as np
import pandas as pd

SIM_GAMES = 10000

def estimate_game_possessions(home_sec, away_sec, home_pass_oe, away_pass_oe, home_pass_rate, away_pass_rate, wind, is_dome):
    """
    NFL average is 10.8 possessions per team per game.
    Fast pace / pass-heavy teams expand drives to ~11.6 - 12.2.
    Slow pace / run-heavy teams in wind contract drives to ~9.4 - 10.0.
    """
    h_sec = float(np.clip(home_sec, 24.0, 33.0)) if pd.notnull(home_sec) else 28.5
    a_sec = float(np.clip(away_sec, 24.0, 33.0)) if pd.notnull(away_sec) else 28.5
    avg_sec = (h_sec + a_sec) / 2.0

    avg_pass_oe = (float(home_pass_oe or 0.0) + float(away_pass_oe or 0.0)) / 2.0
    avg_pass_rate = (float(home_pass_rate or 0.58) + float(away_pass_rate or 0.58)) / 2.0

    # Tempo deviation from league average (28.5 sec/play)
    pace_delta = (28.5 - avg_sec) * 0.12
    pass_delta = (avg_pass_rate - 0.58) * 1.5 + (avg_pass_oe / 15.0) * 0.5

    wind_mph = float(wind or 0.0) if not is_dome else 0.0
    wind_penalty = max(0.0, (wind_mph - 12.0) * 0.04)

    net_poss = 10.8 + pace_delta + pass_delta - wind_penalty
    return float(np.clip(net_poss, 9.4, 12.2))

def calculate_drive_probabilities(off_epa, def_epa_conceded, rz_rate, qb_delta, st_epa):
    """
    Empirically calibrated to NFL drive distributions (2020-2026):
    - def_epa_conceded > 0 means generous/bad defense (increases offensive scoring)
    - def_epa_conceded < 0 means stingy/elite defense (decreases offensive scoring)
    - P(Touchdown): baseline 23.5%, range [16.0%, 32.0%]
    - P(Field Goal): baseline 15.5%, range [12.0%, 19.5%]
    - P(Zero Points): baseline 61.0%, range [50.0%, 72.0%]
    """
    # ADDITIVE MATCHUP: offense advantage + defense generosity + QB replacement delta
    net_eff = float(off_epa or 0.0) + float(def_epa_conceded or 0.0) + (float(qb_delta or 0.0) * 0.5)
    net_eff = float(np.clip(net_eff, -0.35, 0.35))

    rz_boost = (float(rz_rate or 0.55) - 0.55) * 0.08
    st_boost = float(np.clip(st_epa or 0.0, -3.0, 3.0)) * 0.005

    # Grounded scaling: +0.10 EPA adds ~2.2% to TD probability
    p_td = 0.235 + (net_eff * 0.22) + rz_boost
    p_td = float(np.clip(p_td, 0.16, 0.33))

    p_fg = 0.155 + (net_eff * 0.06) + st_boost
    p_fg = float(np.clip(p_fg, 0.12, 0.20))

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

    # TD = 6.95 pts (accounts for 94% XP, 4% 2-pt conv, 2% missed XP)
    # FG = 2.98 pts
    h_scores = np.round(h_td * 6.95 + h_fg * 2.98)
    a_scores = np.round(a_td * 6.95 + a_fg * 2.98)

    totals = h_scores + a_scores
    margins = h_scores - a_scores

    return h_scores, a_scores, totals, margins

def _get_team_epa(row, prefix):
    comp_off = row.get(f"{prefix}_rolling_adj_off_epa")
    if pd.notnull(comp_off):
        off_epa = float(comp_off)
    else:
        p_off = float(row.get(f"{prefix}_rolling_adj_pass_off_epa", 0.0) or 0.0)
        r_off = float(row.get(f"{prefix}_rolling_adj_rush_off_epa", 0.0) or 0.0)
        off_epa = 0.65 * p_off + 0.35 * r_off

    comp_def = row.get(f"{prefix}_rolling_adj_def_epa")
    if pd.notnull(comp_def):
        def_epa = float(comp_def)
    else:
        p_def = float(row.get(f"{prefix}_rolling_adj_pass_def_epa", 0.0) or 0.0)
        r_def = float(row.get(f"{prefix}_rolling_adj_rush_def_epa", 0.0) or 0.0)
        def_epa = 0.65 * p_def + 0.35 * r_def

    return off_epa, def_epa

def simulate_matchup(row):
    home_sec = row.get('home_rolling_off_sec_per_play')
    away_sec = row.get('away_rolling_off_sec_per_play')
    home_poe = row.get('home_rolling_off_pass_oe')
    away_poe = row.get('away_rolling_off_pass_oe')
    home_pr = row.get('home_rolling_off_pass_rate')
    away_pr = row.get('away_rolling_off_pass_rate')
    wind = row.get('wind', 0.0)
    is_dome = int(row.get('is_dome', 0))

    home_poss = estimate_game_possessions(home_sec, away_sec, home_poe, away_poe, home_pr, away_pr, wind, is_dome)
    away_poss = estimate_game_possessions(away_sec, home_sec, away_poe, home_poe, away_pr, home_pr, wind, is_dome)

    h_off_epa, h_def_epa = _get_team_epa(row, 'home')
    a_off_epa, a_def_epa = _get_team_epa(row, 'away')

    # Home offense vs Away defense conceded
    h_rz = row.get('home_rolling_off_redzone_td_rate')
    h_qb_delta = row.get('home_rolling_qb_delta')
    h_st = row.get('home_rolling_st_epa')
    home_probs = calculate_drive_probabilities(h_off_epa, a_def_epa, h_rz, h_qb_delta, h_st)

    # Away offense vs Home defense conceded
    a_rz = row.get('away_rolling_off_redzone_td_rate')
    a_qb_delta = row.get('away_rolling_qb_delta')
    a_st = row.get('away_rolling_st_epa')
    away_probs = calculate_drive_probabilities(a_off_epa, h_def_epa, a_rz, a_qb_delta, a_st)

    h_scores, a_scores, totals, margins = simulate_game_drives(home_poss, away_poss, home_probs, away_probs)

    sim_mean_tot = float(np.mean(totals))
    sim_med_tot = float(np.median(totals))
    sim_std_tot = float(np.std(totals))
    sim_h_mean = float(np.mean(h_scores))
    sim_a_mean = float(np.mean(a_scores))
    sim_mean_margin = float(np.mean(margins))
    home_win_prob = float(np.mean(margins > 0) + 0.5 * np.mean(margins == 0))

    return {
        'sim_total_mean': sim_mean_tot,
        'sim_total_median': sim_med_tot,
        'sim_total_std': sim_std_tot,
        'sim_home_score': sim_h_mean,
        'sim_away_score': sim_a_mean,
        'sim_margin_mean': sim_mean_margin,
        'sim_home_win_prob': home_win_prob,
        'sim_totals_array': totals,
        'sim_margins_array': margins
    }
