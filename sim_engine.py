import numpy as np
import pandas as pd

SIM_GAMES = 10000

def estimate_game_possessions(home_sec, away_sec, home_pass_oe, away_pass_oe, home_pass_rate, away_pass_rate, wind, is_dome):
    """
    Estimates expected possessions per team from tempo, PROE, and weather.
    NFL regulation = 3,600 clock seconds.
    Fast pace + pass-heavy = more clock stoppages = 12-13 possessions.
    Slow pace + run-heavy + wind = continuous running clock = 9-10 possessions.
    """
    h_sec = float(np.clip(home_sec, 24.0, 34.0)) if pd.notnull(home_sec) else 28.5
    a_sec = float(np.clip(away_sec, 24.0, 34.0)) if pd.notnull(away_sec) else 28.5
    avg_sec = (h_sec + a_sec) / 2.0

    avg_pass_oe = (float(home_pass_oe or 0.0) + float(away_pass_oe or 0.0)) / 2.0
    avg_pass_rate = (float(home_pass_rate or 0.58) + float(away_pass_rate or 0.58)) / 2.0

    # Pass incompletions stop the game clock, allowing more total plays
    pass_tempo_bonus = (avg_pass_rate - 0.58) * 6.0 + (avg_pass_oe / 10.0) * 2.0

    # Wind >= 14 mph forces shorter passes and more runs, burning clock
    wind_mph = float(wind or 0.0) if not is_dome else 0.0
    wind_clock_drain = max(0.0, (wind_mph - 12.0) * 0.15)

    base_sec_per_play = avg_sec - pass_tempo_bonus + wind_clock_drain
    base_sec_per_play = np.clip(base_sec_per_play, 24.5, 33.0)

    # In modern NFL: ~1,550 to 1,750 live-action play clock seconds per game
    # Average drive length is ~5.85 plays
    est_total_plays = (1650.0 / base_sec_per_play) * 2.45
    est_possessions_per_team = est_total_plays / (2.0 * 5.85)

    return float(np.clip(est_possessions_per_team, 9.2, 13.2))

def calculate_drive_probabilities(off_epa, def_epa, rz_rate, qb_delta, st_epa):
    """
    Calculates mutually exclusive drive outcome probabilities:
    P(Touchdown), P(Field Goal), P(Zero Points).
    NFL averages (2022-2026): P(TD) ~ 23.5%, P(FG) ~ 15.5%, P(Zero) ~ 61.0%.
    """
    net_efficiency = float(off_epa or 0.0) - float(def_epa or 0.0) + float(qb_delta or 0.0)
    rz_boost = (float(rz_rate or 0.55) - 0.55) * 0.20
    st_boost = float(st_epa or 0.0) * 0.015

    # Touchdown probability: sensitive to net efficiency and red zone conversion
    p_td = 0.235 + (net_efficiency * 0.45) + rz_boost
    p_td = float(np.clip(p_td, 0.09, 0.46))

    # Field goal probability: boosted by strong field position / special teams
    p_fg = 0.155 + (net_efficiency * 0.12) + st_boost
    p_fg = float(np.clip(p_fg, 0.07, 0.24))

    # Guard against impossible probabilities
    if (p_td + p_fg) > 0.88:
        scale = 0.88 / (p_td + p_fg)
        p_td *= scale
        p_fg *= scale

    p_zero = max(0.05, 1.0 - p_td - p_fg)

    # Normalize to strictly sum to 1.0
    total_p = p_td + p_fg + p_zero
    return p_td / total_p, p_fg / total_p, p_zero / total_p

def simulate_game_drives(home_poss, away_poss, home_probs, away_probs, n_sims=SIM_GAMES):
    """
    Runs N vectorized Monte Carlo simulated NFL games drive-by-drive.
    Returns: (home_scores, away_scores, total_scores, margins) as NumPy arrays.
    """
    rng = np.random.default_rng(42)

    # Correlated possession counts: teams within 1 possession of each other
    base_poss = rng.poisson(home_poss, size=n_sims)
    poss_diff = rng.choice([-1, 0, 1], size=n_sims, p=[0.22, 0.56, 0.22])

    h_drives = np.clip(base_poss, 8, 16)
    a_drives = np.clip(base_poss + poss_diff, 8, 16)

    # Multinomial drive outcome simulation
    h_outcomes = rng.multinomial(h_drives, home_probs)
    a_outcomes = rng.multinomial(a_drives, away_probs)

    h_td, h_fg = h_outcomes[:, 0], h_outcomes[:, 1]
    a_td, a_fg = a_outcomes[:, 0], a_outcomes[:, 1]

    # NFL average scoring values:
    # TD ~ 6.95 pts (accounts for 94% PAT, 4% 2-pt conv, 2% missed PAT)
    # FG ~ 2.98 pts (accounts for rare defensive blocks/returns)
    h_scores = np.round(h_td * 6.95 + h_fg * 2.98)
    a_scores = np.round(a_td * 6.95 + a_fg * 2.98)

    totals = h_scores + a_scores
    margins = h_scores - a_scores

    return h_scores, a_scores, totals, margins

def simulate_matchup(row):
    """
    Takes an inference row with team stats and kickoff weather,
    runs 10,000 drive-level simulations, and extracts full distribution metrics.
    """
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

    # Home offense vs Away defense
    h_off_epa = row.get('home_rolling_adj_off_epa')
    a_def_epa = row.get('away_rolling_adj_def_epa')
    h_rz = row.get('home_rolling_off_redzone_td_rate')
    h_qb_delta = row.get('home_rolling_qb_delta')
    h_st = row.get('home_rolling_st_epa')
    home_probs = calculate_drive_probabilities(h_off_epa, a_def_epa, h_rz, h_qb_delta, h_st)

    # Away offense vs Home defense
    a_off_epa = row.get('away_rolling_adj_off_epa')
    h_def_epa = row.get('home_rolling_adj_def_epa')
    a_rz = row.get('away_rolling_off_redzone_td_rate')
    a_qb_delta = row.get('away_rolling_qb_delta')
    a_st = row.get('away_rolling_st_epa')
    away_probs = calculate_drive_probabilities(a_off_epa, h_def_epa, a_rz, a_qb_delta, a_st)

    h_scores, a_scores, totals, margins = simulate_game_drives(home_poss, away_poss, home_probs, away_probs)

    sim_mean_tot = float(np.mean(totals))
    sim_med_tot = float(np.median(totals))
    sim_std_tot = float(np.std(totals))

    sim_mean_margin = float(np.mean(margins))
    sim_h_mean = float(np.mean(h_scores))
    sim_a_mean = float(np.mean(a_scores))

    home_win_prob = float(np.mean(margins > 0) + 0.5 * np.mean(margins == 0))

    return {
        'sim_total_mean': sim_mean_tot,
        'sim_total_median': sim_med_tot,
        'sim_total_std': sim_std_tot,
        'sim_margin_mean': sim_mean_margin,
        'sim_home_score': sim_h_mean,
        'sim_away_score': a_scores.mean(),
        'sim_home_win_prob': home_win_prob,
        'sim_totals_array': totals,
        'sim_margins_array': margins
    }
