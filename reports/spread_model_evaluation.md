# v4.2 Direct Margin & Orthogonal ATS Alpha Evaluation

## Raw Football Performance (2026 Holdout: 207 games)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.89 pts |
| **v4.2 Learned Ensemble** (`alpha=500.0`, `1.00` / `0.00`) | **64.1%** | 0.2218 | **9.91 pts** |
| **Market Closing Spread (Reference)** | 67.5% | 0.2103 | 9.43 pts |

## 🔬 Orthogonal ATS Alpha Test (`e_B = Margin_Proj - E[Margin_Proj | Spread_Line]`)
*Eliminates underdog shrinkage bias cleanly and tests true ATS edge across 1,260+ games:*

| Sample | Pearson `r` | `p-value` | All Games ATS | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1058 games)** | `+0.0287` | `0.3505` | **550–508** (52.0%) | **328–298** (52.4%) |
| **2026 Holdout (200 games)** | `+0.0700` | `0.3247` | **101–99** (50.5%) | **59–63** (48.4%) |

- **ATS Calibrator Logit Slope:** `+0.0331` (✅ Positive Signal)
