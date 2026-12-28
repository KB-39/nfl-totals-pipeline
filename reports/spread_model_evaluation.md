# v5.0 Direct Margin & Orthogonal ATS Alpha Evaluation

## Raw Football Performance (2026 Holdout: 239 games)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.78 pts |
| **v5.0 Learned Ensemble** (`alpha=500.0`, `1.00` / `0.00`) | **62.4%** | 0.2233 | **9.82 pts** |
| **Market Closing Spread (Reference)** | 68.4% | 0.2098 | 9.32 pts |

## 🔬 Orthogonal ATS Alpha Test (`e_B = Margin_Proj - E[Margin_Proj | Spread_Line]`)
| Sample | Pearson `r` | `p-value` | All Games ATS | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1058 games)** | `+0.0287` | `0.3505` | **550–508** (52.0%) | **328–298** (52.4%) |
| **2026 Holdout (231 games)** | `+0.0417` | `0.5286` | **116–115** (50.2%) | **64–70** (47.8%) |

- **ATS Calibrator Logit Slope:** `+0.0332` (✅ Positive Signal)
