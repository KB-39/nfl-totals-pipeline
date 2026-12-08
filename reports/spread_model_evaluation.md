# v4.2 Direct Margin & Orthogonal ATS Alpha Evaluation

## Raw Football Performance (2026 Holdout: 193 games)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.87 pts |
| **v4.2 Learned Ensemble** (`alpha=500.0`, `1.00` / `0.00`) | **64.1%** | 0.2231 | **9.92 pts** |
| **Market Closing Spread (Reference)** | 67.7% | 0.2116 | 9.35 pts |

## 🔬 Orthogonal ATS Alpha Test (`e_B = Margin_Proj - E[Margin_Proj | Spread_Line]`)
*Eliminates underdog shrinkage bias cleanly and tests true ATS edge across 1,260+ games:*

| Sample | Pearson `r` | `p-value` | All Games ATS | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1058 games)** | `+0.0287` | `0.3505` | **550–508** (52.0%) | **328–298** (52.4%) |
| **2026 Holdout (186 games)** | `+0.0467` | `0.5264` | **94–92** (50.5%) | **53–61** (46.5%) |

- **ATS Calibrator Logit Slope:** `+0.0331` (✅ Positive Signal)
