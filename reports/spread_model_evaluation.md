# v5.0 Direct Margin & Orthogonal ATS Alpha Evaluation

## Raw Football Performance (2026 Holdout: 241 games)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.73 pts |
| **v5.0 Learned Ensemble** (`alpha=500.0`, `1.00` / `0.00`) | **62.8%** | 0.2221 | **9.74 pts** |
| **Market Closing Spread (Reference)** | 68.6% | 0.2085 | 9.26 pts |

## 🔬 Orthogonal ATS Alpha Test (`e_B = Margin_Proj - E[Margin_Proj | Spread_Line]`)
| Sample | Pearson `r` | `p-value` | All Games ATS | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1058 games)** | `+0.0287` | `0.3505` | **550–508** (52.0%) | **328–298** (52.4%) |
| **2026 Holdout (232 games)** | `+0.0416` | `0.5279` | **116–116** (50.0%) | **64–70** (47.8%) |

- **ATS Calibrator Logit Slope:** `+0.0332` (✅ Positive Signal)
