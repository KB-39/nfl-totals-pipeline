import os
import pickle
import numpy as np
import pandas as pd
import config

def run_validation_gate():
    print("Running CI Pre-Commit Validation Gate...")

    # 1. Temporal Split Assertion (Hard Leakage Guard)
    assert max(config.TRAIN_YEARS) < min(config.TEST_YEARS), "CRITICAL: Train/Test season overlap!"

    df = pd.read_csv(os.path.join(config.DATA_DIR, 'modeling_features.csv'))
    train_seasons = set(df[df['season'].isin(config.TRAIN_YEARS)]['season'].unique())
    test_seasons = set(df[df['season'].isin(config.TEST_YEARS)]['season'].unique())
    assert train_seasons.isdisjoint(test_seasons), "CRITICAL: Season leakage between train and test!"

    # 2. Load Models & Projections
    with open(os.path.join(config.MODEL_DIR, 'ridge_model.pkl'), 'rb') as f:
        tot_model = pickle.load(f)
    with open(os.path.join(config.MODEL_DIR, 'margin_model.pkl'), 'rb') as f:
        sp_model = pickle.load(f)

    tot_proj = pd.read_csv(os.path.join(config.DATA_DIR, 'latest_projections.csv'))
    sp_proj = pd.read_csv(os.path.join(config.DATA_DIR, 'latest_spread_projections.csv'))

    assert len(tot_proj) > 0 and len(sp_proj) > 0, "CRITICAL: Empty projection outputs!"
    assert tot_proj['projected_fair_total'].notna().all(), "CRITICAL: NaN found in Fair Totals!"
    assert sp_proj['proj_margin'].notna().all(), "CRITICAL: NaN found in Projected Margins!"
    assert sp_proj['proj_home_score'].notna().all() and sp_proj['proj_away_score'].notna().all(), "CRITICAL: NaN in Team Scores!"

    # 3. Verify Model Feature Schemas Exist
    assert hasattr(tot_model, 'feature_names_in_') and len(tot_model.feature_names_in_) >= 20, "Totals schema mismatch!"
    assert hasattr(sp_model, 'feature_names_in_') and len(sp_model.feature_names_in_) >= 20, "Margin schema mismatch!"

    # 4. Verify Score Decomposition & Sign Consistency
    score_sum = sp_proj['proj_home_score'] + sp_proj['proj_away_score']
    score_diff = sp_proj['proj_home_score'] - sp_proj['proj_away_score']
    assert np.allclose(score_sum, sp_proj['projected_fair_total'], atol=0.05), "CRITICAL: Score sum != Fair Total!"
    assert np.allclose(score_diff, sp_proj['proj_margin'], atol=0.05), "CRITICAL: Score diff != Proj Margin!"

    # 5. Verify Monotonic Probabilities (Zero Inverted Sign Bugs)
    valid_tot = tot_proj[tot_proj['total_line'].notnull()]
    if len(valid_tot) > 0:
        over_pos = valid_tot[valid_tot['market_diff'] > 0.05]['prob_over_market'] > 0.50
        under_neg = valid_tot[valid_tot['market_diff'] < -0.05]['prob_under_market'] > 0.50
        assert over_pos.all() and under_neg.all(), "CRITICAL: Inverted Total probability sign detected!"

    pos_margin = sp_proj[sp_proj['proj_margin'] > 0.05]['home_win_prob'] >= 0.50
    neg_margin = sp_proj[sp_proj['proj_margin'] < -0.05]['away_win_prob'] >= 0.50
    assert pos_margin.all() and neg_margin.all(), "CRITICAL: Inverted Winner probability detected!"

    print(f"VALIDATION PASSED: {len(sp_proj)} games verified clean (Zero leakage, Zero NaNs, Exact signs).")

if __name__ == "__main__":
    run_validation_gate()
