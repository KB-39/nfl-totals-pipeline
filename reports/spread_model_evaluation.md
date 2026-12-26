# v5.0 Direct Margin & Orthogonal ATS Alpha Evaluation

## Raw Football Performance (2026 Holdout: 228 games)
| Benchmark | Winner Accuracy | Win Prob Brier | Margin MAE |
|-----------|:---------------:|:--------------:|:----------:|
| **Naive Mean Baseline** | — | — | 10.68 pts |
| **v5.0 Learned Ensemble** (`alpha=500.0`, `1.00` / `0.00`) | **63.3%** | 0.2219 | **9.70 pts** |
| **Market Closing Spread (Reference)** | 67.7% | 0.2109 | 9.27 pts |

## 🔬 Orthogonal ATS Alpha Test (`e_B = Margin_Proj - E[Margin_Proj | Spread_Line]`)
| Sample | Pearson `r` | `p-value` | All Games ATS | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1058 games)** | `+0.0287` | `0.3505` | **550–508** (52.0%) | **328–298** (52.4%) |
| **2026 Holdout (221 games)** | `+0.0525` | `0.4371` | **112–109** (50.7%) | **63–67** (48.5%) |

- **ATS Calibrator Logit Slope:** `+0.0332` (✅ Positive Signal)
