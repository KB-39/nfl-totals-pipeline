# v5.0 Direct Margin & Orthogonal ATS Alpha Evaluation

## Raw Football Performance (2026 Holdout: 225 games)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.77 pts |
| **v5.0 Learned Ensemble** (`alpha=500.0`, `1.00` / `0.00`) | **62.8%** | 0.2231 | **9.81 pts** |
| **Market Closing Spread (Reference)** | 67.3% | 0.2117 | 9.37 pts |

## 🔬 Orthogonal ATS Alpha Test (`e_B = Margin_Proj - E[Margin_Proj | Spread_Line]`)
| Sample | Pearson `r` | `p-value` | All Games ATS | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1058 games)** | `+0.0287` | `0.3505` | **550–508** (52.0%) | **328–298** (52.4%) |
| **2026 Holdout (218 games)** | `+0.0522` | `0.4432` | **109–109** (50.0%) | **62–67** (48.1%) |

- **ATS Calibrator Logit Slope:** `+0.0332` (✅ Positive Signal)
