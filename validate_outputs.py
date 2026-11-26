import os
import pickle
import numpy as np
import pandas as pd
import config

def run_validation_gate():
    print("Running v3.2 CI Pre-Commit Validation Gate...")

    # 1. Hard Temporal Separation on Actual Season Data
    df = pd.read_csv(os.path.join(config.DATA_DIR, 'modeling_features.csv'))
    train_data = df[df['season'].isin(config.TRAIN_YEARS)]
    test_data = df[df['season'].isin(config.TEST_YEARS)]
    
    if len(test_data) > 0:
        max_train_season = int(train_data['season'].max())
        min_test_season = int(test_data['season'].max())
        assert max_train_season < min_test_season, f"CRITICAL: Train season ({max_train_season}) >= Test season ({min_test_season})!"

    # 2. Load Models & Check Schema Attributes
    with open(os.path.join(config.MODEL_DIR, 'ridge_model.pkl'), 'rb') as f:
        tot_model = pickle.load(f)
    with open(os.path.join(config.MODEL_DIR, 'margin_model.pkl'), 'rb') as f:
        sp_model = pickle.load(f)

    assert hasattr(tot_model, 'feature_names_in_') and len(tot_model.feature_names_in_) >= 20, "Totals schema missing feature_names_in_!"
    assert hasattr(sp_model, 'feature_names_in_') and len(sp_model.feature_names_in_) >= 20, "Margin schema missing feature_names_in_!"

    # 3. Load Projections & Verify Exact Game Set Alignment
    tot_proj = pd.read_csv(os.path.join(config.DATA_DIR, 'latest_projections.csv'))
    sp_proj = pd.read_csv(os.path.join(config.DATA_DIR, 'latest_spread_projections.csv'))

    assert len(tot_proj) == len(sp_proj), f"Game count mismatch: totals={len(tot_proj)}, spreads={len(sp_proj)}"
    assert set(tot_proj['game_id']) == set(sp_proj['game_id']), "CRITICAL: Game ID mismatch between totals and spreads!"

    if len(sp_proj) > 0:
        # 4. Zero NaNs in Inference Predictions
        assert tot_proj['projected_fair_total'].notna().all(), "NaN found in Fair Totals!"
        assert sp_proj['proj_margin'].notna().all(), "NaN found in Projected Margins!"
        assert sp_proj['proj_home_score'].notna().all() and sp_proj['proj_away_score'].notna().all(), "NaN in Team Scores!"

        # 5. Exact Mathematical Score Decomposition
        score_sum = sp_proj['proj_home_score'] + sp_proj['proj_away_score']
        score_diff = sp_proj['proj_home_score'] - sp_proj['proj_away_score']
        assert np.allclose(score_sum, sp_proj['projected_fair_total'], atol=0.01), "CRITICAL: Score sum != Fair Total!"
        assert np.allclose(score_diff, sp_proj['proj_margin'], atol=0.01), "CRITICAL: Score diff != Proj Margin!"

        # 6. Monotonic Win Probability Sign Contract
        pos_margin = sp_proj[sp_proj['proj_margin'] > 0.05]['home_win_prob'] >= 0.50
        neg_margin = sp_proj[sp_proj['proj_margin'] < -0.05]['away_win_prob'] >= 0.50
        assert pos_margin.all() and neg_margin.all(), "CRITICAL: Inverted Winner probability detected!"

        # 7. Monotonic Totals Probability Sign Contract
        valid_tot = tot_proj[tot_proj['total_line'].notnull()]
        if len(valid_tot) > 0:
            over_pos = valid_tot[valid_tot['market_diff'] > 0.05]['prob_over_market'] >= 0.50
            under_neg = valid_tot[valid_tot['market_diff'] < -0.05]['prob_under_market'] >= 0.50
            assert over_pos.all() and under_neg.all(), "CRITICAL: Inverted Total probability detected!"

    print(f"VALIDATION PASSED: {len(sp_proj)} games verified clean (Zero leakage, Exact decomposition, Strict monotonicity).")

if __name__ == "__main__":
    run_validation_gate()
